import datetime
import unittest

from pydantic import BaseModel

from examples.banking_statement import (
    STATEMENT_LINES,
    Transaction,
    cell,
    statement_answer,
    statement_models,
    statement_source,
    statement_type,
)
from quest_framework.core.contracts import PageQuote
from quest_framework.documents import (
    DocumentExtractor,
    DocumentType,
    SourceRef,
    extract,
)
from quest_framework.extraction import Evidence, ExtractedField

STATEMENT = "synthetic-banking-statement"


class StatementLines:
    def read(self, source: SourceRef) -> tuple[PageQuote, ...]:
        return tuple(
            PageQuote(document_id=source.reference, page=1, quote=line)
            for line in STATEMENT_LINES
        )


def extractor(mode="flagged_only", answer=None) -> DocumentExtractor:
    return DocumentExtractor(
        lambda _: statement_source(),
        statement_type(mode),
        StatementLines(),
        statement_models(answer),
    )


class Amounts(BaseModel):
    amounts: list[int]


class DefaultedRow(BaseModel):
    description: str
    amount: int = 0


class DefaultedRows(BaseModel):
    rows: list[DefaultedRow]


class BankingStatementTest(unittest.TestCase):
    def test_row_default_requires_its_own_proof(self):
        kind = DocumentType("rows", DefaultedRows, "Read all rows.")
        draft = extract(
            statement_source(),
            kind,
            StatementLines(),
            statement_models(
                {"rows": [{"location": 4, "cells": {"description": cell("Groceries")}}]}
            ),
        )
        self.assertEqual(draft.fields["rows"].status, "cannot_read")
        self.assertEqual(draft.mark.status, "needs_check")

    def test_one_citation_cannot_supply_two_rows(self):
        answer = statement_answer()
        answer["transactions"].append(answer["transactions"][0])
        rows = extractor(answer=answer).draft(STATEMENT).fields["transactions"]
        self.assertEqual(rows.status, "cannot_read")
        self.assertEqual(rows.reason, "proof_failed: item 3")

    def test_legacy_value_is_the_words_on_the_page(self):
        """UAT-5.1: each Banking field matches its page, exact quote and amount."""
        legacy = extractor().extract(STATEMENT)
        self.assertEqual(
            legacy,
            {
                name: ExtractedField(line.split()[-1], Evidence(STATEMENT, 1, line))
                for name, line in zip(
                    ("opening", "debits", "credits", "closing"), STATEMENT_LINES
                )
            },
        )
        self.assertEqual(legacy["opening"].value, "1000.00")

    def test_draft_shows_the_review_mark_and_reasons(self):
        draft = extractor(mode="all").draft(STATEMENT)
        self.assertEqual(draft.mark.status, "needs_check")
        self.assertEqual(draft.mark.reasons, ("review_all",))
        self.assertEqual(draft.data.closing, 105000)
        missing_row = statement_answer()
        del missing_row["transactions"][2]
        draft = extractor(answer=missing_row).draft(STATEMENT)
        self.assertEqual(draft.fields["transactions"].status, "found")
        self.assertEqual(draft.mark.status, "needs_check")
        self.assertEqual(draft.mark.reasons, ("transactions_mismatch",))

    def test_unreadable_field_is_in_the_draft_and_not_the_legacy_dict(self):
        answer = statement_answer()
        answer["closing"] = None
        seam = extractor(answer=answer)
        draft = seam.draft(STATEMENT)
        self.assertEqual(draft.fields["closing"].status, "cannot_read")
        self.assertEqual(draft.fields["closing"].reason, "missing_value")
        self.assertEqual(draft.mark.status, "needs_check")
        self.assertEqual(draft.mark.reasons, ("unreadable_fields",))
        self.assertIsNone(draft.data)
        legacy = seam.extract(STATEMENT)
        self.assertNotIn("closing", legacy)
        self.assertEqual(legacy["opening"].value, "1000.00")

    def test_each_transaction_row_carries_its_own_page_quote(self):
        seam = extractor()
        draft = seam.draft(STATEMENT)
        rows = draft.fields["transactions"]
        self.assertEqual(rows.status, "found")
        self.assertEqual(
            [proof.quote for proof in rows.proofs], list(STATEMENT_LINES[4:])
        )
        self.assertEqual(
            rows.value,
            [
                Transaction(
                    date=datetime.date(2026, 11, 3),
                    description="Groceries",
                    kind="debit",
                    amount=10000,
                ),
                Transaction(
                    date=datetime.date(2026, 11, 9),
                    description="Pharmacy",
                    kind="debit",
                    amount=5000,
                ),
                Transaction(
                    date=datetime.date(2026, 11, 15),
                    description="Salary",
                    kind="credit",
                    amount=20000,
                ),
            ],
        )
        self.assertEqual(rows.raw[1]["amount"], "50.00")
        self.assertEqual(draft.mark.status, "approved_automatically")
        self.assertNotIn("transactions", seam.extract(STATEMENT))

    def test_one_unproven_or_unreadable_row_makes_the_list_unreadable(self):
        not_in_quote = statement_answer()
        not_in_quote["transactions"][1]["cells"]["amount"] = cell("75.00")
        another_row = statement_answer()
        another_row["transactions"][2]["location"] = 4
        unreadable = statement_answer()
        unreadable["transactions"][0] = None
        for answer, reason in (
            (not_in_quote, "value_not_in_quote: item 1"),
            (another_row, "value_not_in_quote: item 2"),
            (unreadable, "missing_value: item 0"),
        ):
            with self.subTest(reason=reason):
                draft = extractor(answer=answer).draft(STATEMENT)
                rows = draft.fields["transactions"]
                self.assertEqual(rows.status, "cannot_read")
                self.assertEqual(rows.reason, reason)
                self.assertEqual(rows.proofs, ())
                self.assertEqual(draft.mark.status, "needs_check")
                self.assertIn("unreadable_fields", draft.mark.reasons)

    def test_list_of_single_values_has_one_proof_per_item(self):
        kind = DocumentType(
            "totals",
            Amounts,
            "Read every total.",
            normalizers={"amounts": lambda text: int(float(text) * 100)},
        )
        totals = [
            {**cell(line.split()[-1]), "location": index}
            for index, line in enumerate(STATEMENT_LINES[:4])
        ]
        for answer, status, value in (
            (totals, "found", [100000, 15000, 20000, 105000]),
            ([*totals[:3], {**cell("1000.00"), "location": 3}], "cannot_read", None),
        ):
            with self.subTest(status=status):
                draft = extract(
                    statement_source(),
                    kind,
                    StatementLines(),
                    statement_models({"amounts": answer}),
                )
                amounts = draft.fields["amounts"]
                self.assertEqual(amounts.status, status)
                self.assertEqual(amounts.value, value)
                if status == "found":
                    self.assertEqual(
                        [proof.quote for proof in amounts.proofs],
                        list(STATEMENT_LINES[:4]),
                    )
                else:
                    self.assertEqual(amounts.reason, "value_not_in_quote: item 3")
