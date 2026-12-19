"""Business scenarios for the statement, invoice and developer extension."""

import ast
import hashlib
import json
import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.messages import AIMessage

from examples.banking_statement import (
    statement_models,
    statement_source,
    statement_type,
)
from examples.replay import SETTINGS, RecordedChat, recorded
from examples.shop_invoice import (
    invoice_models,
    invoice_pdf,
    invoice_photo,
    invoice_reader,
    invoice_type,
)
from quest_framework.core.contracts import ImageRegion, Scope
from quest_framework.core.settings import load_installation
from quest_framework.documents import extract
from quest_framework.documents.extraction import Candidates
from quest_framework.documents.readers import DoclingReader
from quest_framework.vision import ScopedAssets, inspect

from .support import ROOT, STATE, framework_files


def photo_call(photo, reader, models):
    scope = Scope(product_id="shop_invoice", case_id="made-up-invoice")
    assets = ScopedAssets({(scope.product_id, scope.case_id, photo.reference): photo})
    return inspect(photo.reference, scope, assets, invoice_type(), reader, models)


def assert_invoice(case, draft):
    case.assertEqual(set(draft.fields), {"invoice_number", "total"})
    for name, value, words in (
        ("invoice_number", "RS001", "Invoice RS001"),
        ("total", 840, "Total 840"),
    ):
        field = draft.fields[name]
        case.assertEqual(field.value, value)
        case.assertEqual(field.raw, str(value))
        case.assertEqual(len(field.proofs), 1)
        proof = field.proofs[0]
        case.assertEqual(proof.document_id, "synthetic-invoice-pdf")
        case.assertEqual(proof.page, 1)
        case.assertEqual(proof.quote, words)
    case.assertEqual(draft.proof.failed, {})
    case.assertEqual(draft.proof.checked, 2)


def assert_region(case, photo, field, name, exact=False):
    value, top, bottom = (
        ("RS001", 50, 90) if name == "invoice_number" else ("840", 117, 156)
    )
    case.assertEqual(str(field.value), value)
    case.assertEqual(len(field.proofs), 1)
    proof = field.proofs[0]
    case.assertIsInstance(proof, ImageRegion)
    case.assertEqual(proof.asset_id, photo.reference)
    case.assertEqual(proof.page, 1)
    case.assertIn(value, proof.quote)
    box = proof.box
    # Box centre must fall on the printed line in the 600 x 320 source.
    case.assertTrue(top <= (box.y + box.height / 2) * 320 <= bottom)
    case.assertTrue(40 <= (box.x + box.width / 2) * 600 <= 490)
    if exact:
        right = 490 if name == "invoice_number" else 370
        for coordinate, expected in zip(
            (box.x, box.y, box.width, box.height),
            (40 / 600, top / 320, (right - 40) / 600, (bottom - top) / 320),
            strict=True,
        ):
            case.assertAlmostEqual(coordinate, expected)


class InvoiceSelection(RecordedChat):
    """Replay the same two recorded values, citing the locations in this request."""

    def _generate(self, messages, **kwargs):
        quotes = json.loads(messages[-1].content)["locations"]
        fields = {}
        for name, raw in (("invoice_number", "RS001"), ("total", "840")):
            index = next((i for i, words in enumerate(quotes) if raw in words), None)
            if index is not None:
                fields[name] = {"value": raw, "source_value": raw, "location": index}
        self.messages = iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": Candidates.__name__,
                            "args": {"fields": fields},
                            "id": "synthetic-invoice",
                        }
                    ],
                )
            ]
        )
        return super()._generate(messages, **kwargs)


class Documents(unittest.TestCase):
    @unittest.skipUnless(find_spec("docling"), "Requires the local Docling PDF backend")
    def test_uat_5_1(self):
        """UAT-5.1 Given a made-up Indian bank statement, when Banking asks the framework to read it, then every returned field shows document, page and exact words, and the person finds those exact words on that page."""
        source = statement_source()
        amounts = {
            "opening": 100000,
            "debits": 15000,
            "credits": 20000,
            "closing": 105000,
        }
        rows = (
            ("2026-11-03", "Groceries", "debit", "100.00"),
            ("2026-11-09", "Pharmacy", "debit", "50.00"),
            ("2026-11-15", "Salary", "credit", "200.00"),
        )

        draft = extract(source, statement_type(), DoclingReader(), statement_models())

        self.assertEqual(set(draft.fields), {*amounts, "transactions"})
        self.assertIn(b"/Count 1 ", source.payload)
        for name, value in amounts.items():
            field = draft.fields[name]
            self.assertEqual(field.value, value)
            self.assertEqual(field.raw, f"{value // 100}.00")
            self.check_page(source, field.proofs, [f"{name.title()} {field.raw}"])
        transactions = draft.fields["transactions"]
        self.check_page(source, transactions.proofs, [" ".join(row) for row in rows])
        self.assertEqual(
            transactions.raw,
            tuple(
                dict(zip(("date", "description", "kind", "amount"), row, strict=True))
                for row in rows
            ),
        )
        self.assertEqual(
            [row.amount for row in draft.data.transactions], [10000, 5000, 20000]
        )

    def check_page(self, source, proofs, lines):
        self.assertEqual(len(proofs), len(lines))
        for proof, words in zip(proofs, lines, strict=True):
            self.assertEqual(proof.document_id, source.reference)
            self.assertEqual(proof.page, 1)
            self.assertEqual(proof.quote, words)
            self.assertIn(f"({proof.quote}) Tj".encode(), source.payload)

    def test_uat_5_2(self):
        """UAT-5.2 Given a made-up shop invoice and a recorded Datalab response, when Shop Invoice asks the framework to read it through Datalab, then every returned field shows document, page and exact words."""
        source = invoice_pdf()
        reader, sends = invoice_reader()

        result = extract(source, invoice_type(), reader, invoice_models())

        self.assertEqual(sends, ["POST", "GET"])
        assert_invoice(self, result)

    @unittest.skipUnless(find_spec("PIL"), "Requires the Documents extra")
    def test_uat_6_1(self):
        """UAT-6.1 Given photos of made-up printed invoices in English and Tamil, one with an obscured value, when Shop Invoice asks the framework to read them, then each readable value shows its photo area and the obscured value is marked "cannot read"."""
        for lang, obscured in (("en", False), ("ta", True)):
            with self.subTest(language=lang):
                photo = invoice_photo(lang, obscured=obscured)
                reader, _ = invoice_reader(lang, obscured=obscured)

                result = photo_call(photo, reader, invoice_models(obscured=obscured))

                self.assertEqual(set(result.fields), {"invoice_number", "total"})
                assert_region(
                    self, photo, result.fields["invoice_number"], "invoice_number", True
                )
                if obscured:
                    self.assertEqual(result.fields["total"].status, "cannot_read")
                    self.assertIsNone(result.fields["total"].value)
                else:
                    assert_region(self, photo, result.fields["total"], "total", True)

    @unittest.skipUnless(find_spec("docling"), "Requires the local Docling PDF backend")
    def test_uat_11_1(self):
        """UAT-11.1 Given the statement rule "a person checks every statement", when Banking reads the statement, then the result is marked "needs a person to check" with the reason; when the rule changes to "check only problems" and the statement has no problems, the same statement is marked "approved automatically"."""
        source = statement_source()
        reader = DoclingReader()

        first, second = (
            extract(source, statement_type(rule), reader, statement_models())
            for rule in ("all", "flagged_only")
        )

        self.assertEqual(first.mark.status, "needs_check")
        self.assertIn("review_all", first.mark.reasons)
        self.assertEqual(first.data, second.data)
        self.assertEqual(second.mark.status, "approved_automatically")

    def test_uat_21_1(self):
        """UAT-21.1 Given the invoice prototype uses one general AI model, when a person changes the setting to a different model (stood in by a recorded answer), then the prototype still returns fields with proof and no product code changed."""
        before = framework_files()
        base = (SETTINGS / "replay.toml").read_text()
        routes = """
[models.gemini]
provider = "google_genai"
service = "replay"
model = "synthetic-gemini"
[models.claude]
provider = "anthropic"
service = "replay"
model = "synthetic-claude"
"""
        called = []
        fields = {
            name: {"location": i, "source_value": value, "value": value}
            for i, (name, value) in enumerate(
                (("invoice_number", "RS001"), ("total", "840"))
            )
        }

        def recording(name):
            def build():
                called.append(name)
                return recorded(Candidates, {"fields": fields})()

            return build

        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.toml"
            for model in ("gemini", "claude"):
                path.write_text(
                    base.replace(
                        'primary = "documents.extract"', f'primary = "{model}"'
                    )
                    + routes
                )
                owner = load_installation(
                    path,
                    secrets={},
                    replay={k: recording(k) for k in ("gemini", "claude")},
                )
                reader, _ = invoice_reader(installation=owner)

                draft = extract(invoice_pdf(), invoice_type(), reader, owner.models)

                assert_invoice(self, draft)
        self.assertEqual(called, ["gemini", "claude"])
        self.assertEqual(framework_files(), before)

    @unittest.skipUnless(find_spec("docling"), "Requires the local Docling PDF backend")
    def test_uat_25_1(self):
        """UAT-25.1 Given the finished framework, when a developer with an AI coding agent adds a new made-up document type (for example a purchase order) with its fields, checks and one sample, then it works within one working day and the framework's own files are unchanged."""
        from .delivery_receipt import read_receipt

        path = STATE / "uat/rehearsal/developer-exercise.json"
        if not path.is_file():
            self.skipTest("Requires the attributable developer exercise receipt")
        exercise = json.loads(path.read_text())

        from examples.purchase_order import run_example

        self.assertEqual(
            run_example().data.model_dump(), {"order": "PO009", "quantity": 7}
        )

        receipt = read_receipt()
        invalid = read_receipt("XX-027")

        self.assertEqual(receipt.data.model_dump(), {"receipt": "DR-027", "units": 12})
        self.assertIn("invalid_receipt_prefix", invalid.mark.reasons)
        self.assertEqual(exercise["result"]["data"], receipt.data.model_dump())
        authored = exercise["authored_source"]
        self.assertEqual(
            hashlib.sha256(authored.encode()).hexdigest(), exercise["sha256"]
        )
        # Formatting may change between the timed exercise and the formal run.
        self.assertEqual(
            ast.dump(ast.parse((ROOT / exercise["file"]).read_text())),
            ast.dump(ast.parse(authored)),
        )
        elapsed = exercise["ended"] - exercise["started"]
        self.assertGreater(elapsed, 0)
        self.assertLessEqual(elapsed, 8 * 3600)
        self.assertTrue(exercise["before"])
        self.assertEqual(exercise["after"], exercise["before"])
        print(
            f"Developer exercise: {exercise['author']}, {elapsed:.2f} s, {exercise['file']}"
        )

    @unittest.skipUnless(
        os.environ.get("QUEST_DOCLING_ASSETS"),
        "Stage the Docling OCR and layout weights",
    )
    def test_uat_25_2(self):
        """UAT-25.2 Given the Shop Invoice photo prototype, when a person changes the photo-reading provider setting (stood in by a recorded answer), then the prototype still returns values with their photo areas and no code changed."""

        before = framework_files()
        photo = invoice_photo("en")
        selects = {"vision.extract": lambda: InvoiceSelection(messages=iter(()))}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "shop_invoice.toml"
            config = (SETTINGS / "replay.toml").read_text()
            for name in ("datalab", "docling"):
                with self.subTest(reader=name):
                    path.write_text(f'reader = "{name}"\n' + config)
                    settings = load_installation(path, secrets={}, replay=selects)
                    datalab, sends = invoice_reader(installation=settings)
                    readers = {
                        "datalab": datalab,
                        "docling": DoclingReader(
                            artifacts_path=Path(os.environ["QUEST_DOCLING_ASSETS"])
                        ),
                    }

                    draft = photo_call(photo, settings.reader(readers), settings.models)

                    self.assertEqual(
                        sends, ["POST", "GET"] if name == "datalab" else []
                    )
                    self.assertEqual(set(draft.fields), {"invoice_number", "total"})
                    for field_name, field in draft.fields.items():
                        assert_region(self, photo, field, field_name)
        self.assertEqual(framework_files(), before)
