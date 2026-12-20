"""A made-up statement demonstrates page proof, list rows and review settings."""

import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel

from quest_framework.core.review import ReviewRule
from quest_framework.documents import DocumentType, SourceRef
from quest_framework.documents.extraction import Candidates
from examples.replay import replay_router
from examples.synthetic_pdf import synthetic_pdf

TOTALS = ("opening", "debits", "credits", "closing")
ROW = ("date", "description", "kind", "amount")
STATEMENT_LINES = (
    "Opening 1000.00",
    "Debits 150.00",
    "Credits 200.00",
    "Closing 1050.00",
    "2026-11-03 Groceries debit 100.00",
    "2026-11-09 Pharmacy debit 50.00",
    "2026-11-15 Salary credit 200.00",
)


class Transaction(BaseModel):
    date: datetime.date
    description: str
    kind: Literal["debit", "credit"]
    amount: int


class Statement(BaseModel):
    opening: int
    debits: int
    credits: int
    closing: int
    transactions: list[Transaction]


def _paise(text: str) -> int:
    amount = Decimal(text.strip().removeprefix("₹").replace(",", "")) * 100
    if not amount.is_finite() or amount != amount.to_integral_value():
        raise ValueError("Amount must contain whole paise")
    return int(amount)


def _balanced(statement: Statement) -> str | None:
    return (
        None
        if statement.opening - statement.debits + statement.credits == statement.closing
        else "balance_mismatch"
    )


def _rows_match_totals(statement: Statement) -> str | None:
    rows = statement.transactions
    debits = sum(row.amount for row in rows if row.kind == "debit")
    credits = sum(row.amount for row in rows if row.kind == "credit")
    return (
        None
        if (debits, credits) == (statement.debits, statement.credits)
        else "transactions_mismatch"
    )


def statement_type(mode: str = "all") -> DocumentType[Statement]:
    return DocumentType(
        "bank_statement",
        Statement,
        "Read the opening, debit, credit and closing totals, and each transaction row.",
        review=ReviewRule(mode=mode),
        normalizers={**dict.fromkeys(TOTALS, _paise), "transactions.amount": _paise},
        checks=(_balanced, _rows_match_totals),
    )


def statement_source() -> SourceRef:
    return SourceRef(
        "synthetic-banking-statement",
        "application/pdf",
        "bank_statement",
        synthetic_pdf(STATEMENT_LINES),
    )


def cell(words: str) -> dict[str, str]:
    return {"value": words, "source_value": words}


def statement_answer() -> dict[str, Any]:
    """The recorded field selection for the made-up statement."""
    answer: dict[str, Any] = {
        name: {**cell(line.split()[-1]), "location": index}
        for index, (name, line) in enumerate(zip(TOTALS, STATEMENT_LINES))
    }
    answer["transactions"] = [
        {
            "location": index,
            "cells": {
                key: cell(word) for key, word in zip(ROW, line.split(), strict=True)
            },
        }
        for index, line in enumerate(STATEMENT_LINES)
        if index >= len(TOTALS)
    ]
    return answer


def statement_models(answer: dict[str, Any] | None = None):
    fields = statement_answer() if answer is None else answer
    return replay_router({"documents.extract": (Candidates, {"fields": fields})})
