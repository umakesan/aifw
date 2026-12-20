import asyncio
import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
from pydantic import BaseModel, SecretStr

from examples.replay import RecordedChat, recorded, replay_installation
from examples.shop_invoice import invoice_pdf, invoice_reader
from quest_framework.core.models import ModelRoute, ModelRouter, Selection
from quest_framework.core.settings import Installation, load_installation
from quest_framework.core.usage import LimitReached, Price, Usage, UsageMeter, reconcile
from quest_framework.documents.readers import DatalabReader, ReaderError

DSN = os.environ.get("QUEST_TEST_PG_DSN")
ROOT = Path(__file__).resolve().parents[1]
SETTINGS = """
product = "{product}"
month_limit_paise = 100

[rules.invoice]
services = ["replay", "datalab"]
countries = ["local", "IN"]
max_keep_days = 0

[routes.replay]
service = "replay"
endpoint = "http://127.0.0.1:9/replay"
countries = ["local"]
keeps_data_days = 0

[routes.datalab]
service = "datalab"
endpoint = "https://synthetic-datalab.invalid/api/v1"
countries = ["IN"]
keeps_data_days = 0

[models.reader]
provider = "replay"
service = "replay"
model = "recorded"

[purposes."documents.extract"]
primary = "reader"
attempts = 3

[prices.replay]
input_paise_per_thousand = 0
output_paise_per_thousand = 0
upper_paise = 60

[prices.datalab]
input_paise_per_thousand = 0
output_paise_per_thousand = 0
upper_paise = 40
"""


class Total(BaseModel):
    total: str


class TimesOut(RecordedChat):
    def _generate(self, *args, **kwargs):
        raise TimeoutError("made-up provider timeout")


class MeterTest(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("langchain_cloudflare"), "Requires the Cloudflare extra"
    )
    def test_capped_structured_call_fits_input_and_generation_before_sending(self):
        sink = Mock()
        price = Price(1000, 2000, 4000)
        meter = UsageMeter("example", sink, 4000, {"replay": price})
        route = ModelRoute(
            "cloudflare",
            "replay",
            "@cf/openai/gpt-oss-20b",
            SecretStr("fixture"),
            "synthetic",
        )
        router = ModelRouter(
            replay_installation().policy,
            {"reader": route},
            {"test": Selection("reader")},
            meter=meter,
        )
        requests = []

        def respond(request):
            requests.append(request.content)
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "result": {"response": '{"total":"42"}'},
                },
            )

        call = router.structured("test", "invoice", Total)
        with patch("httpx.HTTPTransport", return_value=httpx.MockTransport(respond)):
            self.assertEqual(call.invoke("synthetic invoice 42"), Total(total="42"))
            with self.assertRaises(LimitReached):
                call.invoke("₹" * 4000)
        self.assertEqual(len(requests), 1)
        body = json.loads(requests[0])
        self.assertIn("response_format", body)
        self.assertLessEqual(
            price.charge(len(requests[0]), body["max_tokens"]),
            sink.reserve.call_args.args[-2],
        )

    def test_unbounded_model_input_is_refused_before_dispatch(self):
        sink = Mock()
        build = Mock(side_effect=AssertionError("Unbounded request dispatched"))
        meter = UsageMeter("example", sink, 100, {"replay": Price(1000, 1000, 60)})
        router = ModelRouter(
            replay_installation().policy,
            {"reader": ModelRoute("replay", "replay", "fixture")},
            {"test": Selection("reader")},
            {"reader": build},
            meter,
        )
        structured = router.structured("test", "invoice", Total)
        chat = router.chat_model("test", "invoice")
        with self.assertRaises(LimitReached):
            structured.invoke("made-up")
        with self.assertRaises(LimitReached):
            asyncio.run(structured.ainvoke("made-up"))
        with self.assertRaises(LimitReached):
            list(chat.stream("made-up"))
        with self.assertRaises(LimitReached):
            asyncio.run(chat.ainvoke("made-up"))
        sink.reserve.assert_not_called()
        self.assertEqual(sink.finish.call_count, 4)
        build.assert_not_called()

    @unittest.skipUnless(
        find_spec("langchain_cloudflare"), "Requires the Cloudflare extra"
    )
    def test_provider_receives_affordable_output_limit(self):
        sink = Mock()
        meter = UsageMeter("example", sink, 100, {"replay": Price(0, 3000, 50)})
        model = ModelRoute(
            "cloudflare",
            "replay",
            "@cf/synthetic",
            api_key=SecretStr("made-up"),
            account_id="synthetic",
        )
        router = ModelRouter(
            replay_installation().policy,
            {"reader": model},
            {"test": Selection("reader")},
            meter=meter,
        )
        requests = []

        def stream(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, text='data: {"response":"ok"}\n\ndata: [DONE]\n')

        with patch("httpx.HTTPTransport", return_value=httpx.MockTransport(stream)):
            chunks = list(router.chat_model("test", "invoice").stream("made-up"))
        self.assertEqual("".join(chunk.content for chunk in chunks), "ok")
        self.assertEqual([request["max_tokens"] for request in requests], [16])
        self.assertEqual(sink.reserve.call_args.args[-2:], (50, 100))

    @unittest.skipUnless(
        find_spec("langchain_cloudflare"), "Requires the Cloudflare extra"
    )
    def test_request_without_the_reserved_output_ceiling_is_never_sent(self):
        sink = Mock()
        meter = UsageMeter("example", sink, 100, {"replay": Price(0, 3000, 50)})
        model = ModelRoute(
            "cloudflare",
            "replay",
            "@cf/zai-org/glm-4.7-flash",
            api_key=SecretStr("made-up"),
            account_id="synthetic",
        )
        router = ModelRouter(
            replay_installation().policy,
            {"reader": model},
            {"test": Selection("reader")},
            meter=meter,
        )
        sent = []

        def respond(request):
            sent.append(request)
            return httpx.Response(200, text='data: {"response":"ok"}\n\ndata: [DONE]\n')

        with (
            patch("httpx.HTTPTransport", return_value=httpx.MockTransport(respond)),
            self.assertRaises(LimitReached),
        ):
            list(router.chat_model("test", "invoice").stream("made-up"))
        self.assertEqual(sent, [])
        usage = sink.finish.call_args.args[-1]
        self.assertEqual(reconcile(usage, 50), (0, "none"))

    def test_each_provider_ceiling_is_read_from_its_own_field(self):
        from quest_framework.core.models import _ModelTransport
        from quest_framework.policy import GuardedAsyncTransport, GuardedTransport

        policy = replay_installation().policy
        cases = (
            ("openai", {"max_completion_tokens": 10}, True),
            ("anthropic", {"max_tokens": 10}, True),
            ("google_genai", {"generationConfig": {"maxOutputTokens": 10}}, True),
            ("cloudflare", {"max_tokens": 10}, True),
            ("anthropic", {"max_output_tokens": 10}, False),
            ("google_genai", {"max_tokens": 10}, False),
            ("openai", {"max_tokens": 0}, False),
            ("openai", {"max_output_tokens": 10}, False),
            ("openai", {"max_output_tokens": 10}, True, "/replay/responses"),
            ("vercel", {"max_output_tokens": 10}, True, "/replay/responses"),
            ("openai", {"max_completion_tokens": 10}, False, "/replay/responses"),
        )
        for provider, body, sent, *path in cases:
            with self.subTest(provider=provider, body=body, path=path):
                answered: list[bytes] = []
                inner = httpx.MockTransport(
                    lambda request, answered=answered: (
                        answered.append(request.content) or httpx.Response(200)
                    )
                )
                transport = _ModelTransport(
                    GuardedTransport(policy, "replay", "invoice", inner),
                    GuardedAsyncTransport(policy, "replay", "invoice", inner),
                    None,
                    10,
                    provider=provider,
                )
                request = httpx.Request(
                    "POST",
                    "http://127.0.0.1:9" + (path[0] if path else "/replay"),
                    json={"model": "x", **body},
                )
                if sent:
                    transport.handle_request(request)
                else:
                    with self.assertRaises(LimitReached):
                        transport.handle_request(request)
                self.assertEqual(len(answered), int(sent))

    def test_a_failure_after_the_send_books_the_bound(self):
        price = Price(1000, 1000, 50)
        cases = (
            ("timeout after send", None, (50, "bound")),
            ("server error", 503, (50, "bound")),
            ("request timeout", 408, (50, "bound")),
            ("rejected request", 400, (0, "none")),
            ("rate limited", 429, (0, "none")),
        )
        for label, status, expected in cases:
            with self.subTest(label):
                sink = Mock()
                meter = UsageMeter("example", sink, prices={"model": price})
                with (
                    self.assertRaises(RuntimeError),
                    meter.measure("test", "model") as handler,
                ):
                    handler.reply(status)
                    raise RuntimeError("made-up failure")
                usage = sink.finish.call_args.args[-1]
                self.assertEqual(reconcile(usage, 50), expected)
        sink = Mock()
        meter = UsageMeter("example", sink, prices={"model": price})
        with self.assertRaises(RuntimeError), meter.measure("test", "model"):
            raise RuntimeError("failed before any send")
        self.assertEqual(reconcile(sink.finish.call_args.args[-1], 50), (0, "none"))

    def test_only_framework_denials_and_connect_failures_count_as_unsent(self):
        from quest_framework.core.usage import CallUsage, send_recorded
        from quest_framework.policy import Denied, PolicyDenied

        cases = (
            (httpx.ConnectError("made-up"), False),
            (PolicyDenied(Denied("replay", "service_denied")), False),
            (LimitReached("made-up"), False),
            (PermissionError("wrapped transport refusal"), True),
            (httpx.ReadTimeout("made-up"), True),
        )
        for error, billed in cases:
            with self.subTest(error=type(error).__name__):
                usage = CallUsage()

                def send(error=error):
                    raise error

                with self.assertRaises(type(error)):
                    send_recorded(usage, send)
                self.assertIs(usage.may_be_billed, billed)

    def test_a_total_that_disagrees_with_its_parts_is_unknown_cost(self):
        sink = Mock()
        meter = UsageMeter("example", sink, prices={"model": Price(1000, 1000, 50)})
        with meter.measure("test", "model") as handler:
            handler.usage_metadata["model"] = {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 80,
            }
        usage = sink.finish.call_args.args[-1]
        self.assertIsNone(usage.cost_paise)
        self.assertEqual(reconcile(usage, 50), (50, "bound"))

    def test_retry_after_is_read_from_a_wrapped_cause(self):
        from langchain_core.exceptions import ModelRateLimitError

        from quest_framework.core.models import _retry_delay

        def wrapped(seconds: str) -> Exception:
            cause = httpx.HTTPStatusError(
                "made-up",
                request=httpx.Request("POST", "http://127.0.0.1:9/"),
                response=httpx.Response(429, headers={"Retry-After": seconds}),
            )
            error = ModelRateLimitError("made-up provider error")
            error.__cause__ = cause
            return error

        self.assertEqual(_retry_delay(wrapped("2"), 0), 2)
        self.assertIsNone(_retry_delay(wrapped("600"), 0))

    def test_wrapped_transient_model_errors_are_retried(self):
        from langchain_core.exceptions import (
            ModelAuthenticationError,
            ModelRateLimitError,
        )

        class Fails(RecordedChat):
            error: type[Exception] = ModelRateLimitError

            def _generate(self, *args, **kwargs):
                raise self.error("made-up provider error")

        for error, built in ((ModelRateLimitError, 2), (ModelAuthenticationError, 1)):
            with self.subTest(error=error.__name__):
                tries: list[str] = []

                def build(error=error, tries=tries):
                    tries.append("reader")
                    if len(tries) == 1:
                        return Fails(messages=iter([]), error=error)
                    return recorded(Total, {"total": "840"})()

                router = ModelRouter(
                    replay_installation().policy,
                    {"reader": ModelRoute("replay", "replay", "fixture")},
                    {"test": Selection("reader", attempts=2)},
                    {"reader": build},
                )
                with patch("time.sleep"):
                    if built == 2:
                        answer = router.structured("test", "invoice", Total).invoke(
                            "made-up"
                        )
                        self.assertEqual(answer, Total(total="840"))
                    else:
                        with self.assertRaises(error):
                            router.structured("test", "invoice", Total).invoke(
                                "made-up"
                            )
                self.assertEqual(len(tries), built)

    def test_invalid_counts_and_charges_are_unknown(self):
        sink = Mock()
        meter = UsageMeter("example", sink, prices={"model": Price(1000, 1000, 50)})
        for invalid in (-10, True, 0.5, None):
            with self.subTest(counter=invalid):
                with meter.measure("test", "model") as handler:
                    handler.usage_metadata["bad"] = {
                        "input_tokens": invalid,
                        "output_tokens": 11,
                        "total_tokens": 1,
                    }
                usage = sink.finish.call_args.args[-1]
                self.assertEqual((usage.input_tokens, usage.cost_paise), (None, None))
                self.assertEqual(reconcile(usage, 50), (50, "bound"))
        direct = Usage("example", "test", "model", datetime.now(UTC), 1, 1, -10, "ok")
        self.assertEqual(reconcile(direct, 50), (50, "bound"))

    def test_reported_counts_with_a_part_unreported_settle_at_the_bound(self):
        sink = Mock()
        meter = UsageMeter("example", sink, prices={"model": Price(1000, 1000, 50)})
        with meter.measure("test", "model") as handler:
            handler.add_tokens(12, 3)
            handler.unreported()
        usage = sink.finish.call_args.args[-1]
        self.assertEqual((usage.input_tokens, usage.cost_paise), (None, None))
        self.assertEqual(reconcile(usage, 50), (50, "bound"))

    def test_adapter_limits_must_fit_the_reservation(self):
        sink = Mock()
        meter = UsageMeter("example", sink, 100, {"model": Price(1000, 2000, 50)})
        with (
            self.assertRaises(LimitReached),
            meter.measure("test", "model", max_input_tokens=31, max_output_tokens=10),
        ):
            self.fail("Admission exceeded the reservation")
        sink.reserve.assert_not_called()
        with meter.measure(
            "test", "model", max_input_tokens=30, max_output_tokens=10
        ) as handler:
            handler.add_tokens(20, 5)
        self.assertEqual(sink.finish.call_args.args[-1].cost_paise, 30)

    def test_zero_bound_is_refused_for_positive_rates(self):
        for price in (Price(1000, 0, 0), Price(0, 10, 0)):
            with self.subTest(price=price):
                sink = Mock()
                meter = UsageMeter("example", sink, 100, {"paid": price})
                with self.assertRaises(LimitReached), meter.measure("test", "paid"):
                    self.fail("Zero reservation admitted variable costs")
                sink.reserve.assert_not_called()
                self.assertEqual(
                    sink.finish.call_args.args[-1].outcome, "limit_reached"
                )


@unittest.skipUnless(
    DSN, "Set QUEST_TEST_PG_DSN to the isolated synthetic Postgres database"
)
@unittest.skipUnless(find_spec("psycopg"), "Requires the quest_framework usage extra")
class SpendTest(unittest.TestCase):
    def setUp(self):
        from quest_framework.usage_postgres import PostgresUsageSink

        self.sink = PostgresUsageSink(DSN)
        self.sink.setup()
        self.product = "synthetic-" + uuid4().hex

    def installation(self, replay=None) -> Installation:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "installation.toml"
            path.write_text(SETTINGS.format(product=self.product), encoding="utf-8")
            return load_installation(
                path, secrets={}, sink=self.sink, replay=replay or {}
            )

    def month(self) -> tuple[int, int]:
        from psycopg import connect

        with connect(DSN) as db:
            row = db.execute(
                "SELECT spend_paise, reserved_paise FROM quest_usage_month WHERE product = %s",
                (self.product,),
            ).fetchone()
        return (row[0], row[1]) if row else (0, 0)

    def calls(self) -> list[dict]:
        from psycopg import connect
        from psycopg.rows import dict_row

        with connect(DSN, row_factory=dict_row) as db:
            return db.execute(
                "SELECT * FROM quest_usage_calls WHERE product = %s", (self.product,)
            ).fetchall()

    def test_unbounded_concurrent_calls_never_dispatch(self):
        meter = UsageMeter(self.product, self.sink, 100, {"paid": Price(1000, 0, 50)})
        ready = Barrier(2)
        sent = []

        def attempt():
            try:
                with meter.measure("test", "paid") as handler:
                    sent.append(True)
                    ready.wait(timeout=5)
                    handler.usage_metadata["test"] = {
                        "input_tokens": 60,
                        "output_tokens": 0,
                        "total_tokens": 60,
                    }
            except LimitReached:
                ready.wait(timeout=5)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(attempt) for _ in range(2)]
            for future in futures:
                future.result()
        self.assertEqual((len(sent), self.month()), (0, (0, 0)))
        self.assertEqual(
            [call["outcome"] for call in self.calls()], ["limit_reached"] * 2
        )

    def test_known_overage_is_booked_in_full(self):
        now = datetime.now(UTC)
        month = now.strftime("%Y-%m")
        key = uuid4().hex
        self.assertTrue(self.sink.reserve(key, self.product, month, 50, 100))
        self.sink.finish(
            key, month, Usage(self.product, "test", "paid", now, 60, 0, 60, "ok")
        )
        self.assertEqual(self.month(), (60, 0))

    def test_recovery_books_only_abandoned_reservations_once(self):
        month = datetime.now(UTC).strftime("%Y-%m")
        key = uuid4().hex
        self.assertTrue(self.sink.reserve(key, self.product, month, 60, 100))
        (row,) = self.calls()
        at = row.get("reserved_at")
        self.assertIsInstance(at, datetime)
        self.assertEqual(self.sink.recover(self.product, month, before=at), 0)
        self.assertTrue(self.sink.reserve(uuid4().hex, self.product, month, 20, 100))
        cutoff = at + timedelta(microseconds=1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            workers = [
                pool.submit(self.sink.recover, self.product, month, before=cutoff)
                for _ in range(2)
            ]
            self.assertCountEqual([f.result() for f in workers], [0, 1])
        self.assertEqual(self.month(), (60, 20))
        self.assertFalse(self.sink.reserve(uuid4().hex, self.product, month, 21, 100))
        self.sink.finish(
            key,
            month,
            Usage(self.product, "test", "paid", at, None, None, None, "failed"),
        )
        self.assertEqual(self.month(), (60, 20))
        recovered = next(r for r in self.calls() if r["key"] == key)
        self.assertEqual(
            (recovered["outcome"], recovered["charge_basis"]), ("abandoned", "bound")
        )

    def test_finish_racing_recovery_books_a_larger_cost_once(self):
        now = datetime.now(UTC)
        month = now.strftime("%Y-%m")
        key = uuid4().hex
        self.assertTrue(self.sink.reserve(key, self.product, month, 60, 100))
        cutoff = self.calls()[0]["reserved_at"] + timedelta(microseconds=1)
        done = Usage(self.product, "test", "paid", now, 75, 0, 75, "ok")
        with ThreadPoolExecutor(max_workers=2) as pool:
            recovery = pool.submit(
                self.sink.recover, self.product, month, before=cutoff
            )
            finish = pool.submit(self.sink.finish, key, month, done)
            finish.result()
            recovery.result()
        self.sink.finish(key, month, done)
        self.assertEqual(self.month(), (75, 0))

    def test_postgres_guards_counters_and_charges(self):
        from psycopg import connect, errors

        month = datetime.now(UTC).strftime("%Y-%m")
        key = uuid4().hex
        self.assertTrue(self.sink.reserve(key, self.product, month, 60, 100))
        usage = Usage(self.product, "test", "paid", datetime.now(UTC), -1, 3, 2, "ok")
        self.sink.finish(key, month, usage)
        self.assertEqual(self.month(), (60, 0))
        self.assertIsNone(self.calls()[0]["cost_paise"])
        with connect(DSN) as db:
            with self.assertRaises(errors.CheckViolation), db.transaction():
                db.execute(
                    "UPDATE quest_usage_calls SET cost_paise = -1 WHERE key = %s",
                    (key,),
                )
            with self.assertRaises(errors.CheckViolation), db.transaction():
                db.execute(
                    "UPDATE quest_usage_month SET spend_paise = -1 WHERE product = %s",
                    (self.product,),
                )

    def test_limit_reached_settles_an_open_key(self):
        now = datetime.now(UTC)
        month = now.strftime("%Y-%m")
        key = uuid4().hex
        self.assertTrue(self.sink.reserve(key, self.product, month, 60, 100))
        denied = Usage(
            self.product, "test", "paid", now, None, None, None, "limit_reached"
        )
        self.sink.finish(key, month, denied)
        self.sink.finish(key, month, denied)
        self.assertEqual(self.month(), (0, 0))
        (row,) = self.calls()
        self.assertEqual(
            (row["outcome"], row["charge_basis"]), ("limit_reached", "none")
        )

    def test_datalab_validation_precedes_success(self):
        complete = {"json": {"children": []}}
        for response in (
            {"json": None},
            {"success": False, **complete},
            {"status": "failed", **complete},
            {"success": False, "json": None},
        ):
            with self.subTest(response=response):
                self.product = "synthetic-" + uuid4().hex
                owner = self.installation()
                reader = DatalabReader(
                    owner.policy,
                    meter=owner.meter,
                    transport=httpx.MockTransport(
                        lambda request, body=response: httpx.Response(200, json=body)
                    ),
                )
                with self.assertRaises(ReaderError):
                    reader.read(invoice_pdf())
                # Datalab answered after receiving the file, so it may charge.
                self.assertEqual(self.month(), (40, 0))
                (row,) = self.calls()
                self.assertEqual(
                    (row["outcome"], row["charge_basis"]), ("failed", "bound")
                )

    def test_price_reservations_are_atomic_per_product(self):
        test_price = Price(
            input_paise_per_thousand=100_000,
            output_paise_per_thousand=0,
            upper_paise=100,
        )
        prices = {"synthetic-price": test_price}
        meter = UsageMeter(self.product, self.sink, limit_paise=100, prices=prices)
        second = UsageMeter(uuid4().hex, self.sink, limit_paise=100, prices=prices)
        ready = Barrier(2)

        def recorded_call():
            ready.wait()
            try:
                with meter.measure(
                    "vision", "synthetic-price", max_input_tokens=1
                ) as handler:
                    handler.usage_metadata["modeled"] = {
                        "input_tokens": 1,
                        "output_tokens": 0,
                        "total_tokens": 1,
                    }
            except LimitReached:
                return "limit_reached"
            return "charged"

        with ThreadPoolExecutor(max_workers=2) as workers:
            observed = [workers.submit(recorded_call) for _ in range(2)]
            self.assertCountEqual(
                [future.result() for future in observed], ["charged", "limit_reached"]
            )
        with (
            self.assertRaises(LimitReached),
            meter.measure("vision", "synthetic-price", max_input_tokens=1),
        ):
            self.fail("A call was admitted after the cap")
        with second.measure("vision", "synthetic-price", max_input_tokens=1) as handler:
            handler.usage_metadata["modeled"] = {
                "input_tokens": 1,
                "output_tokens": 0,
                "total_tokens": 1,
            }
        self.assertEqual(self.month(), (100, 0))

    def test_timed_out_tries_release_their_reservations(self):
        tries: list[str] = []

        def timing_out() -> TimesOut:
            tries.append("reader")
            return TimesOut(messages=iter([]))

        models = self.installation({"reader": timing_out}).models
        with self.assertRaises(TimeoutError):
            models.structured("documents.extract", "invoice", Total).invoke(
                "made-up invoice"
            )
        self.assertEqual(tries, ["reader"] * 3)
        self.assertEqual(self.month(), (0, 0))
        self.assertEqual(
            [(call["outcome"], call["charge_basis"]) for call in self.calls()],
            [("failed", "none")] * 3,
        )
        answer = (
            self.installation({"reader": recorded(Total, {"total": "840"})})
            .models.structured("documents.extract", "invoice", Total)
            .invoke("made-up invoice")
        )
        self.assertEqual(answer, Total(total="840"))

    def test_success_without_a_token_report_books_the_bound(self):
        models = self.installation({"reader": recorded(Total, {"total": "840"})}).models
        models.structured("documents.extract", "invoice", Total).invoke(
            "made-up invoice"
        )
        self.assertEqual(self.month(), (60, 0))
        (call,) = self.calls()
        self.assertEqual(
            (call["outcome"], call["cost_paise"], call["charge_basis"]),
            ("ok", None, "bound"),
        )

    def test_a_second_finish_for_the_same_key_changes_nothing(self):
        now = datetime.now(UTC)
        month = now.strftime("%Y-%m")
        key = uuid4().hex
        self.assertTrue(self.sink.reserve(key, self.product, month, 60, 100))
        done = Usage(self.product, "documents.extract", "replay", now, 1, 1, 7, "ok")
        self.sink.finish(key, month, done)
        self.sink.finish(key, month, done)
        self.sink.finish(
            key,
            month,
            Usage(self.product, "documents.extract", "replay", now, 0, 0, 50, "ok"),
        )
        self.assertEqual(self.month(), (7, 0))
        (call,) = self.calls()
        self.assertEqual((call["cost_paise"], call["charge_basis"]), (7, "cost"))

    def test_metered_datalab_replay_writes_one_content_free_row(self):
        reader, sent = invoice_reader(installation=self.installation())
        quotes = [location.quote for location in reader.read(invoice_pdf())]
        self.assertEqual(sent, ["POST", "GET"])
        self.assertEqual(quotes, ["Invoice RS001", "Total 840"])
        (call,) = self.calls()
        self.assertEqual(
            (call["part"], call["service"], call["outcome"], call["charge_basis"]),
            ("documents.read", "datalab", "ok", "bound"),
        )
        self.assertIsNone(call["cost_paise"])
        row = repr(call)
        for text in (*quotes, "RS001"):
            self.assertNotIn(text, row)
        self.assertEqual(self.month(), (40, 0))


@unittest.skipUnless(
    find_spec("psycopg"), "Install quest_framework[usage] for the usage sink"
)
class UsageExtraTest(unittest.TestCase):
    def test_postgres_sink_imports_without_langgraph(self):
        hidden = ("langgraph", "quest_framework_langgraph", "aifw_langgraph")
        code = (
            "import sys\n"
            f"for name in {hidden!r}:\n"
            "    sys.modules[name] = None\n"
            "import quest_framework.usage_postgres\n"
            "loaded = [name for name, module in sys.modules.items()\n"
            f"          if module is not None and name.startswith({hidden!r})]\n"
            "assert not loaded, loaded\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
