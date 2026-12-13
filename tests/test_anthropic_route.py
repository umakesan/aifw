"""The Anthropic route builds its SDK client and sends only through the guard."""

import asyncio
import json
import unittest
from importlib.util import find_spec
from typing import Self
from unittest.mock import Mock, patch

import httpx
from pydantic import BaseModel, SecretStr

from aifw.core.models import ModelRoute, ModelRouter, Selection
from aifw.core.usage import LimitReached, Price, UsageMeter, reconcile
from aifw.policy import PolicyDenied
from examples.replay import replay_installation

REPLY = {
    "id": "msg_synthetic",
    "type": "message",
    "role": "assistant",
    "model": "synthetic",
    "content": [
        {
            "type": "tool_use",
            "id": "toolu_synthetic",
            "name": "Total",
            "input": {"total": "42"},
        }
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 3},
}


def _event(kind: str, data: dict) -> str:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"


STREAM = "".join(
    (
        _event(
            "message_start",
            {
                "message": {
                    **REPLY,
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 12, "output_tokens": 1},
                }
            },
        ),
        _event(
            "content_block_start",
            {"index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        _event(
            "content_block_delta",
            {"index": 0, "delta": {"type": "text_delta", "text": "made-up reply"}},
        ),
        _event("content_block_stop", {"index": 0}),
        _event(
            "message_delta",
            {
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"input_tokens": 12, "output_tokens": 3},
            },
        ),
        _event("message_stop", {}),
    )
)


class Total(BaseModel):
    total: str


def _router(meter: UsageMeter | None = None) -> ModelRouter:
    route = ModelRoute("anthropic", "replay", "synthetic", SecretStr("fixture"))
    return ModelRouter(
        replay_installation().policy,
        {"writer": route},
        {"test": Selection("writer")},
        meter=meter,
    )


class Exchange:
    """A synthetic provider behind both httpx transports; nothing leaves."""

    def __init__(self, body: dict | str):
        self.body = body
        self.requests: list[httpx.Request] = []
        mock = httpx.MockTransport(self.respond)
        self.patches = (
            patch("httpx.HTTPTransport", return_value=mock),
            patch("httpx.AsyncHTTPTransport", return_value=mock),
        )

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if isinstance(self.body, str):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=self.body.encode(),
            )
        return httpx.Response(200, json=self.body)

    def __enter__(self) -> Self:
        for active in self.patches:
            active.start()
        return self

    def __exit__(self, *exc) -> None:
        for active in self.patches:
            active.stop()


@unittest.skipUnless(find_spec("langchain_anthropic"), "Requires the providers extra")
class AnthropicRouteTest(unittest.TestCase):
    def test_the_sdk_client_builds_without_a_send(self):
        with (
            Exchange(REPLY) as exchange,
            _router()._chat("writer", "invoice", "test", "made-up") as (model, _),
        ):
            self.assertEqual(type(model).__name__, "ChatAnthropic")
            self.assertIsNotNone(model._client)
            self.assertIsNotNone(model._async_client)
        self.assertEqual(exchange.requests, [])

    def test_calls_pass_the_policy_route_and_the_spending_cap(self):
        sink = Mock()
        price = Price(1000, 2000, 4000)
        router = _router(UsageMeter("example", sink, 4000, {"replay": price}))
        structured = router.structured("test", "invoice", Total)
        with Exchange(REPLY) as exchange:
            self.assertEqual(structured.invoke("synthetic total 42"), Total(total="42"))
            self.assertEqual(
                asyncio.run(structured.ainvoke("synthetic total 42")), Total(total="42")
            )
            with self.assertRaises(LimitReached):
                structured.invoke("₹" * 4000)
        self.assertEqual(len(exchange.requests), 2)
        for request in exchange.requests:
            self.assertEqual(str(request.url), "http://127.0.0.1:9/replay/v1/messages")
            body = json.loads(request.content)
            self.assertLessEqual(
                price.charge(len(request.content), body["max_tokens"]),
                sink.reserve.call_args.args[-2],
            )
        booked = [call.args[-1] for call in sink.finish.call_args_list]
        self.assertEqual(
            [(usage.input_tokens, usage.output_tokens) for usage in booked[:2]],
            [(12, 3), (12, 3)],
        )

    def test_a_refused_connection_costs_nothing_and_is_retried(self):
        sink = Mock()
        route = ModelRoute("anthropic", "replay", "synthetic", SecretStr("fixture"))
        router = ModelRouter(
            replay_installation().policy,
            {"writer": route},
            {"test": Selection("writer", attempts=2)},
            meter=UsageMeter(
                "example", sink, 4000, {"replay": Price(1000, 2000, 4000)}
            ),
        )
        tries: list[httpx.Request] = []

        def respond(request: httpx.Request) -> httpx.Response:
            tries.append(request)
            if len(tries) == 1:
                raise httpx.ConnectError("made-up refusal")
            return httpx.Response(200, json=REPLY)

        with patch("httpx.HTTPTransport", return_value=httpx.MockTransport(respond)):
            answer = router.structured("test", "invoice", Total).invoke("made-up")
        self.assertEqual(answer, Total(total="42"))
        booked = [reconcile(call.args[-1], 4000) for call in sink.finish.call_args_list]
        self.assertEqual(booked, [(0, "none"), (18, "cost")])

    def test_streamed_replies_pass_through_the_guard(self):
        sink = Mock()
        router = _router(UsageMeter("example", sink, 4000, {"replay": Price(0, 0, 10)}))
        chat = router.chat_model("test", "invoice")

        async def collect():
            return [chunk async for chunk in chat.astream("made-up question")]

        with Exchange(STREAM) as exchange:
            text = "".join(chunk.content for chunk in chat.stream("made-up question"))
            atext = "".join(chunk.content for chunk in asyncio.run(collect()))
        self.assertEqual((text, atext), ("made-up reply", "made-up reply"))
        self.assertEqual(len(exchange.requests), 2)
        booked = [call.args[-1] for call in sink.finish.call_args_list]
        self.assertEqual(
            [(usage.input_tokens, usage.output_tokens) for usage in booked],
            [(12, 3), (12, 3)],
        )

    def test_a_request_off_the_route_is_refused_before_it_leaves(self):
        import httpx2

        from aifw.core.httpx2_bridge import Httpx2Transport
        from aifw.core.models import _ModelTransport
        from aifw.policy import GuardedAsyncTransport, GuardedTransport

        policy = replay_installation().policy
        sent: list[httpx.Request] = []
        inner = httpx.MockTransport(
            lambda request: sent.append(request) or httpx.Response(200)
        )
        guarded = _ModelTransport(
            GuardedTransport(policy, "replay", "invoice", inner),
            GuardedAsyncTransport(policy, "replay", "invoice", inner),
            None,
            provider="anthropic",
        )
        with httpx2.Client(transport=Httpx2Transport(guarded)) as client:
            with self.assertRaises(PolicyDenied):
                client.post("https://elsewhere.invalid/v1/messages", content=b"{}")
            client.post("http://127.0.0.1:9/replay/v1/messages", content=b"{}")
        self.assertEqual(
            [str(request.url) for request in sent],
            ["http://127.0.0.1:9/replay/v1/messages"],
        )


if __name__ == "__main__":
    unittest.main()
