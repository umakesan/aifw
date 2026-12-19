import unittest
from importlib.util import find_spec

import httpx

from examples.replay import replay_installation
from examples.shop_invoice import (
    invoice_models,
    invoice_pdf,
    invoice_photo,
    invoice_reader,
    invoice_type,
)
from quest_framework.core.contracts import ImageRegion, PageQuote, Scope
from quest_framework.documents import extract
from quest_framework.documents.readers import DatalabReader, ReaderError
from quest_framework.policy import PolicyDenied
from quest_framework.vision import ScopedAssets, inspect


class PrintedInvoiceTest(unittest.TestCase):
    def test_datalab_public_reader_replays_pdf_and_verifies_fields(self):
        reader, sent = invoice_reader()
        result = extract(invoice_pdf(), invoice_type(), reader, invoice_models())
        self.assertEqual(result.data.total, 840)
        self.assertEqual(sent, ["POST", "GET"])
        self.assertIsInstance(result.fields["total"].proofs[0], PageQuote)
        self.assertEqual(result.fields["total"].proofs[0].quote, "Total 840")

    @unittest.skipUnless(find_spec("PIL"), "Requires the Documents extra")
    def test_quick_photo_obscured_and_case_scope(self):
        for language, obscured in (("en", False), ("ta", True)):
            with self.subTest(language=language):
                source = invoice_photo(language, obscured=obscured)
                asset = source.reference
                scope = Scope(product_id="retail", case_id="invoice-case")
                assets = ScopedAssets({("retail", "invoice-case", asset): source})
                reader, sent = invoice_reader(language, obscured=obscured)
                models = invoice_models(obscured=obscured)
                result = inspect(asset, scope, assets, invoice_type(), reader, models)
                self.assertIsInstance(
                    result.fields["invoice_number"].proofs[0], ImageRegion
                )
                if obscured:
                    self.assertEqual(result.fields["total"].status, "cannot_read")
                else:
                    self.assertEqual(result.fields["total"].value, 840)
                with self.assertRaises(LookupError):
                    inspect(
                        asset,
                        Scope(product_id="retail", case_id="different"),
                        assets,
                        invoice_type(),
                        reader,
                        models,
                    )
                self.assertEqual(sent, ["POST", "GET"])

    def test_datalab_without_its_route_is_a_clear_denial(self):
        policy = replay_installation().policy
        reader = DatalabReader(
            policy,
            service="not-declared",
            transport=httpx.MockTransport(lambda request: httpx.Response(500)),
        )
        with self.assertRaises(PolicyDenied) as denial:
            reader.read(invoice_pdf())
        self.assertEqual(denial.exception.denial.reason, "unknown_service")

    def test_datalab_failures_say_whether_a_retry_may_succeed(self):
        for status, transient in ((503, True), (429, True), (400, False)):
            with self.subTest(status=status):
                reader = DatalabReader(
                    replay_installation().policy,
                    transport=httpx.MockTransport(
                        lambda request, status=status: httpx.Response(status)
                    ),
                )
                with self.assertRaises(ReaderError) as failure:
                    reader.read(invoice_pdf())
                self.assertIs(failure.exception.transient, transient)

    def test_datalab_retries_status_polls_and_never_resubmits(self):
        complete = {"status": "complete", "json": {"children": []}}

        def reader(answers):
            sent: list[str] = []

            def respond(request: httpx.Request) -> httpx.Response:
                sent.append(request.method)
                if request.method == "POST":
                    return httpx.Response(
                        200, json={"request_check_url": "convert/synthetic"}
                    )
                answer = next(answers)
                if isinstance(answer, Exception):
                    raise answer
                return answer

            built = DatalabReader(
                replay_installation().policy,
                transport=httpx.MockTransport(respond),
                poll_seconds=0,
                timeout_seconds=1,
            )
            return built, sent

        flaky, sent = reader(
            iter([httpx.ReadTimeout("made-up"), httpx.Response(200, json=complete)])
        )
        self.assertEqual(flaky.read(invoice_pdf()), ())
        self.assertEqual(sent, ["POST", "GET", "GET"])

        stuck, sent = reader(iter(lambda: httpx.Response(503), None))
        with self.assertRaises(ReaderError) as failure:
            stuck.read(invoice_pdf())
        # The accepted conversion may still bill, so a rerun must not resubmit it.
        self.assertFalse(failure.exception.transient)
        self.assertEqual(sent.count("POST"), 1)

    def test_a_rerun_polls_the_stored_conversion_and_never_resubmits(self):
        from quest_framework.documents.readers import Conversion, conversion_key

        class MemoryConversions:
            def __init__(self) -> None:
                self.links: dict[str, str | None] = {}

            def begin_conversion(self, key: str) -> Conversion:
                if key in self.links:
                    return Conversion(new=False, link=self.links[key])
                self.links[key] = None
                return Conversion(new=True, link=None)

            def record_conversion(self, key: str, link: str) -> None:
                self.links[key] = link

            def forget_conversion(self, key: str) -> None:
                self.links.pop(key, None)

        processing = {"status": "processing"}
        complete = {"status": "complete", "json": {"children": []}}
        source = invoice_pdf()
        key = conversion_key(source)

        def reader(
            conversions, submit, poll=lambda: httpx.Response(200, json=complete)
        ):
            sent: list[str] = []

            def respond(request: httpx.Request) -> httpx.Response:
                sent.append(request.method)
                if request.method == "POST":
                    return submit()
                return poll()

            built = DatalabReader(
                replay_installation().policy,
                transport=httpx.MockTransport(respond),
                poll_seconds=0,
                timeout_seconds=0.05,
                conversions=conversions,
            )
            return built, sent

        accepted = lambda: httpx.Response(
            200, json={"request_check_url": "convert/synthetic"}
        )

        with self.subTest("deadline, then a rerun"):
            conversions = MemoryConversions()
            slow, sent = reader(
                conversions, accepted, lambda: httpx.Response(200, json=processing)
            )
            with self.assertRaises(ReaderError) as failure:
                slow.read(source)
            # The rerun polls the same conversion, so the deadline may be retried.
            self.assertTrue(failure.exception.transient)
            rerun, resent = reader(conversions, accepted)
            self.assertEqual(rerun.read(source), ())
            self.assertEqual((sent.count("POST"), resent.count("POST")), (1, 0))

        with self.subTest("lost submission reply"):
            conversions = MemoryConversions()

            def lost():
                raise httpx.ReadTimeout("made-up")

            unclear, sent = reader(conversions, lost)
            with self.assertRaises(ReaderError) as failure:
                unclear.read(source)
            self.assertFalse(failure.exception.transient)
            blocked, resent = reader(conversions, accepted)
            with self.assertRaises(ReaderError) as failure:
                blocked.read(source)
            self.assertFalse(failure.exception.transient)
            self.assertEqual(resent, [])
            # The product checks Datalab and releases the key; then a read submits.
            conversions.forget_conversion(key)
            self.assertEqual(blocked.read(source), ())
            self.assertEqual(resent.count("POST"), 1)

        for label, submit, transient in (
            (
                "refused connection",
                lambda: (_ for _ in ()).throw(httpx.ConnectError("made-up")),
                True,
            ),
            ("rejected file", lambda: httpx.Response(400), False),
        ):
            with self.subTest(label):
                conversions = MemoryConversions()
                failing, _ = reader(conversions, submit)
                with self.assertRaises(ReaderError) as failure:
                    failing.read(source)
                self.assertIs(failure.exception.transient, transient)
                # Nothing was created, so the key is free for a new submission.
                self.assertEqual(conversions.links, {})

        with self.subTest("spending cap refuses before any send"):
            from unittest.mock import Mock

            from quest_framework.core.usage import LimitReached

            conversions = MemoryConversions()
            capped, sent = reader(conversions, accepted)
            capped.meter = Mock()
            capped.meter.measure.side_effect = LimitReached("made-up cap")
            with self.assertRaises(LimitReached):
                capped.read(source)
            self.assertEqual((sent, conversions.links), ([], {}))

        for label, reply in (
            ("finished reply that cannot be read", {"status": "complete", "json": []}),
            ("reply that is not an object", ["made-up"]),
        ):
            with self.subTest(label):
                conversions = MemoryConversions()
                unread, sent = reader(
                    conversions, lambda reply=reply: httpx.Response(200, json=reply)
                )
                with self.assertRaises(ReaderError):
                    unread.read(source)
                # Datalab may have converted and billed it: never submit again.
                rerun, resent = reader(conversions, accepted)
                with self.assertRaises(ReaderError):
                    rerun.read(source)
                self.assertEqual((sent.count("POST"), resent), (1, []))

    def test_datalab_poll_cannot_leave_approved_endpoint(self):
        sends: list[str] = []

        def mock(request: httpx.Request) -> httpx.Response:
            sends.append(request.method)
            return httpx.Response(
                200, json={"request_check_url": "https://another.invalid/convert"}
            )

        reader = DatalabReader(
            replay_installation().policy,
            transport=httpx.MockTransport(mock),
            poll_seconds=0,
        )
        with self.assertRaises(PolicyDenied):
            reader.read(invoice_pdf())
        self.assertEqual(sends, ["POST"])
