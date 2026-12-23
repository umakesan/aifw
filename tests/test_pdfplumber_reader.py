"""The approved digital-statement reader returns page-located source rows."""

import json
import unittest
from pathlib import Path

from quest_framework.core.contracts import Field
from quest_framework.core.proofs import check_proofs
from quest_framework.documents import SourceRef
from quest_framework.documents.pdfplumber_reader import PdfplumberReader
from quest_framework.documents.readers import ReaderError

FIXTURES = Path(__file__).parent / "fixtures" / "pdfplumber"


def source(name: str) -> SourceRef:
    return SourceRef(
        "invented-statement",
        "application/pdf",
        "synthetic",
        (FIXTURES / name).read_bytes(),
    )


class PdfplumberReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = PdfplumberReader(
            header_words=("Date", "Narration", "Balance"),
            row_start=r"^\d{2}/\d{2}/\d{2}$",
        )

    def test_statement_rows_have_page_and_exact_words(self) -> None:
        rows = self.reader.read(source("statement.pdf"))
        expected = json.loads((FIXTURES / "statement-quotes.json").read_text())
        self.assertEqual([row.quote for row in rows], expected)
        self.assertEqual(len(rows), 278)
        self.assertEqual(
            [sum(row.page == page for row in rows) for page in range(1, 8)],
            [40, 44, 43, 45, 47, 45, 14],
        )
        self.assertEqual(rows[0].page, 1)
        self.assertEqual(rows[0].document_id, "invented-statement")
        self.assertEqual(
            rows[0].quote,
            "01/06/26 NEFT CR-SBIN0711097-ACME WIDGETS PVT LTD-NISHA TESTNAME-SAL1950 1661318609139099 01/06/26 97,654.14 1,31,236.67",
        )
        self.assertGreater(rows[-1].page, 1)
        self.assertNotIn("STATEMENT SUMMARY", rows[-1].quote)

    def test_statement_with_only_interior_rules_keeps_both_outer_cells(self) -> None:
        """HDFC-style open sides still need the first and last column in each quote."""
        reader = PdfplumberReader(
            header_words=("Date", "Narration"), row_start=r"^\d{2}/\d{2}/\d{2}$"
        )
        rows = reader.read(source("statement-open-sides.pdf"))
        self.assertEqual(
            [(row.page, row.quote) for row in rows],
            [
                (
                    1,
                    "01/07/24 NEFT ACME WIDGETS SALARY 0000000012345678 01/07/24 58,944.05 98,235.64",
                ),
                (
                    2,
                    "02/07/24 NACH POWER BILL 0000000012345679 02/07/24 992.61 97,243.03",
                ),
            ],
        )

    def test_wrapped_text_keeps_its_leading_space_inside_table(self) -> None:
        reader = PdfplumberReader(
            header_words=("Date", "Description", "Balance"),
            row_start=r"^\d{2}/\d{2}/\d{2}$",
        )
        rows = reader.read(source("wrapped.pdf"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].page, 1)
        self.assertEqual(rows[0].quote, "01/01/26 PAYMENT TO SAMPLE SHOP 100.00")

    def test_row_words_pass_existing_proof_check(self) -> None:
        reader = PdfplumberReader(
            header_words=("Date", "Description", "Balance"),
            row_start=r"^\d{2}/\d{2}/\d{2}$",
        )
        rows = reader.read(source("wrapped.pdf"))
        field = Field[str](
            status="found", value="SAMPLE SHOP", raw="SAMPLE SHOP", proofs=(rows[0],)
        )
        result = check_proofs({"description": field}, rows)
        self.assertEqual(result.checked, 1)
        self.assertEqual(result.failed, {})

    def test_password_is_supplied_only_for_the_read(self) -> None:
        encrypted = source("encrypted.pdf")
        with self.assertRaises(ReaderError):
            self.reader.read(encrypted, password="incorrect")
        rows = self.reader.read(encrypted, password="sample-password")
        self.assertEqual(len(rows), 40)
        self.assertEqual(
            rows[0].quote,
            "01/06/26 NEFT CR-SBIN0711097-ACME WIDGETS PVT LTD-NISHA TESTNAME-SAL1950 1661318609139099 01/06/26 97,654.14 1,31,236.67",
        )
        self.assertNotIn("sample-password", repr(vars(self.reader)))
        with self.assertRaises(ReaderError):
            self.reader.read(encrypted)

    def test_scanned_page_is_not_read_as_an_empty_table(self) -> None:
        with self.assertRaisesRegex(ReaderError, "cannot read: scanned page"):
            self.reader.read(source("scanned.pdf"))

    def test_missing_table_is_not_silent(self) -> None:
        reader = PdfplumberReader(header_words=("not a header",), row_start=".")
        with self.assertRaisesRegex(ReaderError, "transaction table header not found"):
            reader.read(source("encrypted.pdf"), password="sample-password")


if __name__ == "__main__":
    unittest.main()
