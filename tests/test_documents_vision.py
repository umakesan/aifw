import unittest
from importlib.util import find_spec

import httpx

from aifw.core.contracts import ImageRegion, PageQuote, Scope
from aifw.documents import extract
from aifw.documents.readers import DatalabReader, ReaderError
from aifw.policy import PolicyDenied
from aifw.vision import ScopedAssets, inspect
from examples.replay import replay_installation
from examples.retailsync_invoice import (
    invoice_models,
    invoice_pdf,
    invoice_photo,
    invoice_reader,
    invoice_type,
)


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
