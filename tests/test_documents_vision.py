import unittest

import httpx

from aifw.core.contracts import ImageRegion, PageQuote, Scope
from aifw.documents import extract
from aifw.documents.readers import DatalabReader
from aifw.policy import DataRule, Policy, PolicyDenied, Route
from aifw.vision import ScopedAssets, inspect
from examples.retailsync_invoice import (
    ENDPOINT,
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

    def test_datalab_poll_cannot_leave_approved_endpoint(self):
        sends: list[str] = []

        def mock(request: httpx.Request) -> httpx.Response:
            sends.append(request.method)
            return httpx.Response(
                200, json={"request_check_url": "https://another.invalid/convert"}
            )

        reader = DatalabReader(
            Policy(
                {
                    "datalab": Route(
                        service="datalab",
                        endpoint=ENDPOINT,
                        countries={"IN"},
                        keeps_data_days=0,
                    )
                },
                {
                    "invoice": DataRule(
                        services={"datalab"}, countries={"IN"}, max_keep_days=0
                    )
                },
            ),
            transport=httpx.MockTransport(mock),
            poll_seconds=0,
        )
        with self.assertRaises(PolicyDenied):
            reader.read(invoice_pdf())
        self.assertEqual(sends, ["POST"])
