"""The OpenAI route sends through the guard on both of the adapter's APIs."""

import json
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

import httpx
from pydantic import BaseModel, SecretStr

from aifw.core.models import ModelRoute, ModelRouter, Selection
from aifw.core.usage import Price, UsageMeter
from examples.replay import replay_installation

RESPONSE = {
    "id": "resp_synthetic",
    "object": "response",
    "created_at": 0,
    "status": "completed",
    "model": "gpt-5-pro",
    "output": [
        {
            "type": "message",
            "id": "msg_synthetic",
            "status": "completed",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": '{"total":"42"}', "annotations": []}
            ],
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 12,
        "output_tokens": 3,
        "total_tokens": 15,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}


class Total(BaseModel):
    total: str


@unittest.skipUnless(find_spec("langchain_openai"), "Requires the providers extra")
class OpenAIRouteTest(unittest.TestCase):
    def test_a_capped_responses_api_call_carries_its_ceiling_and_is_sent(self):
        sink = Mock()
        price = Price(1000, 2000, 4000)
        route = ModelRoute("openai", "replay", "gpt-5-pro", SecretStr("fixture"))
        router = ModelRouter(
            replay_installation().policy,
            {"writer": route},
            {"test": Selection("writer")},
            meter=UsageMeter("example", sink, 4000, {"replay": price}),
        )
        sent: list[httpx.Request] = []

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(200, json=RESPONSE)

        with patch("httpx.HTTPTransport", return_value=httpx.MockTransport(respond)):
            answer = router.structured("test", "invoice", Total).invoke("made-up")
        self.assertEqual(answer, Total(total="42"))
        (request,) = sent
        self.assertEqual(request.url.path, "/replay/responses")
        body = json.loads(request.content)
        self.assertLessEqual(
            price.charge(len(request.content), body["max_output_tokens"]),
            sink.reserve.call_args.args[-2],
        )
        usage = sink.finish.call_args.args[-1]
        self.assertEqual((usage.input_tokens, usage.output_tokens), (12, 3))


if __name__ == "__main__":
    unittest.main()
