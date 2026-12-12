import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

from aifw.core.usage import LimitReached, Price, UsageMeter

DSN = os.environ.get("AIFW_TEST_PG_DSN")


@unittest.skipUnless(
    DSN, "Set AIFW_TEST_PG_DSN to the isolated synthetic Postgres database"
)
class SpendTest(unittest.TestCase):
    def test_price_reservations_are_atomic_per_product(self):
        from aifw_langgraph.usage import PostgresUsageSink

        sink = PostgresUsageSink(DSN)
        sink.setup()
        meter = UsageMeter(uuid4().hex, sink, limit_paise=100)
        second = UsageMeter(uuid4().hex, sink, limit_paise=100)
        test_price = Price(
            input_paise_per_thousand=100_000,
            output_paise_per_thousand=0,
            upper_paise=100,
        )
        ready = Barrier(2)

        def recorded_call():
            ready.wait()
            try:
                with meter.measure("vision", "synthetic-price", test_price) as handler:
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
            meter.measure("vision", "synthetic-price", test_price),
        ):
            self.fail("A call was admitted after the cap")
        with second.measure("vision", "synthetic-price", test_price) as handler:
            handler.usage_metadata["modeled"] = {
                "input_tokens": 1,
                "output_tokens": 0,
                "total_tokens": 1,
            }
