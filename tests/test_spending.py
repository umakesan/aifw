import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from uuid import uuid4

from pydantic import BaseModel

from aifw.core.settings import Installation, load_installation
from aifw.core.usage import LimitReached, Price, Usage, UsageMeter
from examples.replay import RecordedChat, recorded
from examples.retailsync_invoice import invoice_pdf, invoice_reader

DSN = os.environ.get("AIFW_TEST_PG_DSN")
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
input_paise_per_thousand = 1000
output_paise_per_thousand = 1000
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


@unittest.skipUnless(
    DSN, "Set AIFW_TEST_PG_DSN to the isolated synthetic Postgres database"
)
class SpendTest(unittest.TestCase):
    def setUp(self):
        from aifw.usage_postgres import PostgresUsageSink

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
                "SELECT spend_paise, reserved_paise FROM aifw_usage_month WHERE product = %s",
                (self.product,),
            ).fetchone()
        return (row[0], row[1]) if row else (0, 0)

    def calls(self) -> list[dict]:
        from psycopg import connect
        from psycopg.rows import dict_row

        with connect(DSN, row_factory=dict_row) as db:
            return db.execute(
                "SELECT * FROM aifw_usage_calls WHERE product = %s", (self.product,)
            ).fetchall()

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
                with meter.measure("vision", "synthetic-price") as handler:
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
            meter.measure("vision", "synthetic-price"),
        ):
            self.fail("A call was admitted after the cap")
        with second.measure("vision", "synthetic-price") as handler:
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


@unittest.skipUnless(find_spec("psycopg"), "Install aifw[usage] for the usage sink")
class UsageExtraTest(unittest.TestCase):
    def test_postgres_sink_imports_without_langgraph(self):
        hidden = ("langgraph", "aifw_langgraph")
        code = (
            "import sys\n"
            f"for name in {hidden!r}:\n"
            "    sys.modules[name] = None\n"
            "import aifw.usage_postgres\n"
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
