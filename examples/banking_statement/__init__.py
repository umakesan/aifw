"""A made-up statement demonstrates page proof and review settings."""

from decimal import Decimal

from pydantic import BaseModel

from aifw.core.review import ReviewRule
from aifw.documents import DocumentType, SourceRef
from aifw.documents.extraction import Candidates
from examples.replay import replay_router
from examples.synthetic_pdf import synthetic_pdf

STATEMENT_LINES = (
    "Opening 1000.00",
    "Debits 150.00",
    "Credits 200.00",
    "Closing 1050.00",
)


class Statement(BaseModel):
    opening: int
    debits: int
    credits: int
    closing: int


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


def statement_type(mode: str = "all") -> DocumentType[Statement]:
    return DocumentType(
        "bank_statement",
        Statement,
        "Read only the closing, opening, credit and debit totals.",
        review=ReviewRule(mode=mode),
        normalizers=dict.fromkeys(Statement.model_fields, _paise),
        checks=(_balanced,),
    )


def statement_source() -> SourceRef:
    return SourceRef(
        "synthetic-banking-statement",
        "application/pdf",
        "bank_statement",
        synthetic_pdf(STATEMENT_LINES),
    )


def statement_models():
    fields = {}
    for index, (name, line) in enumerate(
        zip(Statement.model_fields, STATEMENT_LINES, strict=True)
    ):
        value = line.split()[-1]
        fields[name] = {"value": value, "source_value": value, "location": index}
    return replay_router({"documents.extract": (Candidates, {"fields": fields})})
