"""Framework model calls keep customer content inside their own boundary."""

import asyncio
import io
import logging
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx
from langchain_core.caches import InMemoryCache
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.globals import set_debug, set_llm_cache
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tracers.context import collect_runs
from pydantic import BaseModel, SecretStr

from examples.replay import replay_router
from quest_framework.core.contracts import Passage
from quest_framework.core.failures import ModelOutputInvalid
from quest_framework.core.models import ModelRoute, ModelRouter, Selection
from quest_framework.documents.extraction import Candidates
from quest_framework.knowledge import Claim, ModelSupportCheck
from quest_framework.policy import PolicyDenied

MARKER = "SYNTHETIC-CUSTOMER-7731"


class Answer(BaseModel):
    answer: str


class Recorder(BaseCallbackHandler):
    def __init__(self) -> None:
        self.seen: list[str] = []

    def on_chain_start(self, serialized, inputs, **kwargs):
        self.seen.append(repr(inputs))

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.seen.append(repr(messages))

    def on_llm_end(self, response, **kwargs):
        self.seen.append(repr(response))


def with_replay(replay) -> ModelRouter:
    base = replay_router({})
    return ModelRouter(base.policy, base.models, base.purposes, replay=replay)


def answer_router():
    return replay_router({"documents.extract": (Answer, {"answer": MARKER})})


class HostIntegrationTest(unittest.TestCase):
    def test_host_callbacks_tracing_debug_and_cache_capture_nothing(self):
        recorder = Recorder()
        cache = InMemoryCache()
        output = io.StringIO()
        set_llm_cache(cache)
        set_debug(True)
        try:
            with collect_runs() as runs, redirect_stdout(output):
                chain = answer_router().structured(
                    "documents.extract", "invoice", Answer
                )
                result = chain.invoke(MARKER, {"callbacks": [recorder]})
        finally:
            set_debug(False)
            set_llm_cache(None)
        self.assertEqual(result, Answer(answer=MARKER))
        self.assertNotIn(MARKER, output.getvalue())
        self.assertEqual([seen for seen in recorder.seen if MARKER in seen], [])
        self.assertEqual(
            [run for run in runs.traced_runs if MARKER in repr(run.inputs)], []
        )
        self.assertEqual(cache._cache, {})

    def test_async_stream_is_sealed_too(self):
        router = with_replay(
            {
                "documents.extract": lambda: GenericFakeChatModel(
                    messages=iter([AIMessage(content=MARKER)])
                )
            }
        )
        recorder = Recorder()

        async def collect():
            chat = router.chat_model("documents.extract", "invoice")
            return [
                chunk async for chunk in chat.astream(MARKER, {"callbacks": [recorder]})
            ]

        with collect_runs() as runs:
            chunks = asyncio.run(collect())
        self.assertEqual("".join(chunk.content for chunk in chunks), MARKER)
        self.assertEqual([seen for seen in recorder.seen if MARKER in seen], [])
        self.assertEqual(
            [run for run in runs.traced_runs if MARKER in repr(run.inputs)], []
        )


class PrepareTest(unittest.TestCase):
    def test_prepare_runs_inside_the_sealed_call(self):
        from langchain_core.runnables import RunnableLambda

        router = with_replay(
            {
                "documents.extract": lambda: GenericFakeChatModel(
                    messages=iter([AIMessage(content="made-up reply")])
                )
            }
        )
        formatter = RunnableLambda(lambda text: [("user", text)])
        chat = router.chat_model(
            "documents.extract", "invoice", prepare=formatter.invoke
        )
        with collect_runs() as runs:
            list(chat.stream(MARKER))
        self.assertEqual(
            [run for run in runs.traced_runs if MARKER in repr(run.inputs)], []
        )

    def test_debug_tracing_and_environment_hooks_see_no_prepared_content(self):
        from contextvars import ContextVar

        from langchain_core.runnables import RunnableLambda
        from langchain_core.tracers.context import (
            _configure_hooks,
            register_configure_hook,
        )
        from langchain_core.tracers.langchain import LangChainTracer
        from langsmith.utils import get_env_var

        seen: list[str] = []

        class HostHook(Recorder):
            def __init__(self):
                super().__init__()
                self.seen = seen

            def on_text(self, text, **kwargs):
                seen.append(text)

        def posted(tracer, run):
            # What the host's LangSmith tracer would send, kept local.
            if not run.extra.get("__disabled"):
                seen.append(repr(run.inputs) + repr(run.outputs))

        # A host library that turns its handler on from the environment.
        register_configure_hook(
            ContextVar("synthetic_host_hook", default=None),
            True,
            HostHook,
            "QUEST_SYNTHETIC_HOST_HOOK",
        )
        self.addCleanup(_configure_hooks.pop)
        output = io.StringIO()
        router = replay_router({"documents.extract": (Answer, {"answer": "made-up"})})
        streams = with_replay(
            {
                "documents.extract": lambda: GenericFakeChatModel(
                    messages=iter([AIMessage(content="made-up reply")])
                )
            }
        )
        formatter = RunnableLambda(lambda text: [("user", text)])
        environment = {
            "QUEST_SYNTHETIC_HOST_HOOK": "true",
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "synthetic-key",
            # A closed local port: no tracer can reach a real service.
            "LANGSMITH_ENDPOINT": "http://127.0.0.1:9",
        }
        # LangSmith caches environment reads; keep this test's values in it.
        get_env_var.cache_clear()
        self.addCleanup(get_env_var.cache_clear)
        set_debug(True)
        try:
            with (
                patch.dict("os.environ", environment),
                patch.object(LangChainTracer, "_persist_run_single", posted),
                patch.object(LangChainTracer, "_update_run_single", posted),
                redirect_stdout(output),
            ):
                chat = streams.chat_model(
                    "documents.extract", "invoice", prepare=formatter.invoke
                )
                list(chat.stream(MARKER))
                router.structured("documents.extract", "invoice", Answer).invoke(MARKER)
        finally:
            set_debug(False)
        self.assertNotIn(MARKER, output.getvalue())
        self.assertEqual([text for text in seen if MARKER in text], [])


class DecodingBoundaryTest(unittest.TestCase):
    def test_malformed_structured_output_is_content_free(self):
        router = replay_router(
            {"documents.extract": (Candidates, {"fields": {"total": MARKER}})}
        )
        records: list[str] = []

        class Capture(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        handler = Capture(level=logging.DEBUG)
        root = logging.getLogger()
        root.addHandler(handler)
        previous = root.level
        root.setLevel(logging.DEBUG)
        try:
            with self.assertRaises(ModelOutputInvalid) as failure:
                router.structured("documents.extract", "invoice", Candidates).invoke(
                    "fixture"
                )
        finally:
            root.removeHandler(handler)
            root.setLevel(previous)
        error = failure.exception
        self.assertNotIn(MARKER, repr(error) + str(error))
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)
        self.assertEqual([record for record in records if MARKER in record], [])

    def test_support_check_refuses_any_malformed_verdict_but_keeps_denials(self):
        class Broken(GenericFakeChatModel):
            def bind_tools(self, tools, **kwargs):
                return self.bind(tools=tools, **kwargs)

            def _generate(self, *args, **kwargs):
                raise ValueError(MARKER)

        router = with_replay({"knowledge.support": lambda: Broken(messages=iter([]))})
        check = ModelSupportCheck(router, data_class="knowledge")
        claim = Claim(sentence="made-up", passage_id="guide:1", quote="made-up")
        excerpt = Passage(source_id="guide", passage_id="guide:1", quote="made-up")
        self.assertFalse(check.supported("question", claim, excerpt))
        denied = ModelSupportCheck(router, data_class="medical_record")
        with self.assertRaises(PolicyDenied):
            denied.supported("question", claim, excerpt)


class StructuredStreamTest(unittest.TestCase):
    def test_structured_streams_yield_only_the_validated_answer(self):
        good = answer_router().structured("documents.extract", "invoice", Answer)
        self.assertEqual(list(good.stream("fixture")), [Answer(answer=MARKER)])

        async def collect(call):
            return [chunk async for chunk in call.astream("fixture")]

        self.assertEqual(asyncio.run(collect(good)), [Answer(answer=MARKER)])
        bad = replay_router(
            {"documents.extract": (Candidates, {"fields": {"total": MARKER}})}
        ).structured("documents.extract", "invoice", Candidates)
        with self.assertRaises(ModelOutputInvalid):
            list(bad.stream("fixture"))


class SecondRoundBoundaryTest(unittest.TestCase):
    def test_sdk_decoding_errors_are_content_free_and_config_errors_are_not_hidden(
        self,
    ):
        class Broken(GenericFakeChatModel):
            def bind_tools(self, tools, **kwargs):
                return self.bind(tools=tools, **kwargs)

            def _generate(self, *args, **kwargs):
                raise ValueError(MARKER)

        router = with_replay({"documents.extract": lambda: Broken(messages=iter([]))})
        with self.assertRaises(ModelOutputInvalid) as failure:
            router.structured("documents.extract", "invoice", Answer).invoke("x")
        self.assertNotIn(MARKER, repr(failure.exception))
        self.assertIsNone(failure.exception.__context__)

        policy = replay_router({}).policy
        route = ModelRoute("cloudflare", "replay", "synthetic", SecretStr("fixture"))
        misconfigured = ModelRouter(
            policy, {"r": route}, {"knowledge.support": Selection("r")}
        )
        check = ModelSupportCheck(misconfigured, data_class="invoice")
        claim = Claim(sentence="made-up", passage_id="guide:1", quote="made-up")
        excerpt = Passage(source_id="guide", passage_id="guide:1", quote="made-up")
        with self.assertRaises(ValueError) as raised:
            check.supported("question", claim, excerpt)
        self.assertNotIsInstance(raised.exception, ModelOutputInvalid)

    def test_a_schema_the_provider_cannot_bind_is_not_reported_as_bad_output(self):
        class Unbindable(GenericFakeChatModel):
            def bind_tools(self, tools, **kwargs):
                raise ValueError("synthetic unsupported tool schema")

        router = with_replay(
            {"documents.extract": lambda: Unbindable(messages=iter([]))}
        )
        call = router.structured("documents.extract", "invoice", Answer)
        with self.assertRaises(ValueError) as raised:
            call.invoke("x")
        self.assertNotIsInstance(raised.exception, ModelOutputInvalid)
        with self.assertRaises(ValueError) as raised:
            asyncio.run(call.ainvoke("x"))
        self.assertNotIsInstance(raised.exception, ModelOutputInvalid)

    def test_model_bound_callbacks_see_nothing(self):
        recorder = Recorder()

        def build():
            model = GenericFakeChatModel(messages=iter([AIMessage(content=MARKER)]))
            model.callbacks = [recorder]
            return model

        router = with_replay({"documents.extract": build})
        list(router.chat_model("documents.extract", "invoice").stream(MARKER))
        self.assertEqual([seen for seen in recorder.seen if MARKER in seen], [])

    def test_only_text_and_inline_media_blocks_are_admitted(self):
        router = replay_router({"documents.extract": (Answer, {"answer": "seen"})})
        for block in (
            {"type": "file", "file_id": "file-synthetic"},
            {"type": "image", "source_type": "id", "id": "file-synthetic"},
            {"type": "input_audio", "input_audio": {"url": "s3://bucket/a"}},
        ):
            with self.subTest(block=block), self.assertRaises(PolicyDenied):
                router.structured("documents.extract", "invoice", Answer).invoke(
                    [("user", [{"type": "text", "text": "Read it"}, block])]
                )


class CanonicalMediaTest(unittest.TestCase):
    PHOTO = "iVBORw0KGgo="
    ELSEWHERE = "https://example.invalid/photo.png"

    def router(self, received: list):
        class SeenChat(GenericFakeChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                received.append(messages)
                return super()._generate(messages, stop, run_manager, **kwargs)

        return with_replay(
            {
                "documents.extract": lambda: SeenChat(
                    messages=iter([AIMessage(content="made-up reply")])
                )
            }
        )

    def test_competing_or_unrecognized_media_forms_are_refused(self):
        photo = {"mime_type": "image/png", "base64": self.PHOTO}
        for message in (
            (
                "user",
                [{"type": "image", "source_type": "base64", "data": "QQ==", **photo}],
            ),
            (
                "user",
                [
                    {
                        "type": "image",
                        **photo,
                        "source": {"type": "url", "url": self.ELSEWHERE},
                    }
                ],
            ),
            (
                "user",
                [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{self.PHOTO}"},
                        "source": {"url": self.ELSEWHERE},
                    }
                ],
            ),
            (
                "user",
                [
                    {
                        "type": "text",
                        "text": "Read it",
                        "source_type": "text",
                        "url": self.ELSEWHERE,
                    }
                ],
            ),
            ("user", [{"type": "image", "base64": self.PHOTO}]),
            AIMessage(
                content="Heard it",
                additional_kwargs={"audio": {"id": "audio-synthetic"}},
            ),
        ):
            received: list = []
            with self.subTest(message=message), self.assertRaises(PolicyDenied):
                list(
                    self.router(received)
                    .chat_model("documents.extract", "invoice")
                    .stream([message])
                )
            self.assertEqual(received, [])

    def test_admitted_media_is_sent_in_one_inline_form(self):
        received: list = []
        chat = self.router(received).chat_model("documents.extract", "invoice")
        inline = {"url": f"data:image/png;base64,{self.PHOTO}"}
        list(
            chat.stream(
                [
                    (
                        "user",
                        [
                            {"type": "text", "text": "Read both"},
                            {
                                "type": "image",
                                "source_type": "base64",
                                "data": self.PHOTO,
                                "mime_type": "image/png",
                            },
                            {
                                "type": "image_url",
                                "image_url": {**inline, "detail": "low"},
                            },
                        ],
                    ),
                    AIMessage(content="Read", additional_kwargs={"refusal": None}),
                ]
            )
        )
        [messages] = received
        self.assertEqual(
            messages[0].content,
            [
                {"type": "text", "text": "Read both"},
                {"type": "image_url", "image_url": inline},
                {"type": "image_url", "image_url": {**inline, "detail": "low"}},
            ],
        )
        self.assertEqual(messages[1].additional_kwargs, {})


class RemoteMediaTest(unittest.TestCase):
    def media(self, url: str):
        return [
            (
                "user",
                [
                    {"type": "text", "text": "Read the photo"},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            )
        ]

    def test_remote_media_reference_is_refused_before_any_send(self):
        policy = replay_router({}).policy
        route = ModelRoute("openai", "replay", "synthetic", SecretStr("fixture"))
        router = ModelRouter(policy, {"a": route}, {"test": Selection("a")})
        sent: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(500)

        transport = httpx.MockTransport(record)
        for url in ("https://example.invalid/photo.png", "gs://bucket/photo.png"):
            with (
                self.subTest(url=url),
                patch("httpx.HTTPTransport", return_value=transport),
            ):
                with self.assertRaises(PolicyDenied) as denial:
                    router.structured("test", "invoice", Answer).invoke(self.media(url))
                self.assertEqual(denial.exception.denial.reason, "external_media")
        self.assertEqual(sent, [])

    def test_inline_media_still_reaches_the_model(self):
        router = replay_router({"documents.extract": (Answer, {"answer": "seen"})})
        answer = router.structured("documents.extract", "invoice", Answer).invoke(
            self.media("data:image/png;base64,iVBORw0KGgo=")
        )
        self.assertEqual(answer, Answer(answer="seen"))


if __name__ == "__main__":
    unittest.main()
