"""A developer-defined document type using the existing extraction path."""

from pydantic import BaseModel, PositiveInt

from quest_framework.core.contracts import PageQuote
from quest_framework.documents import DocumentType, SourceRef, extract
from quest_framework.documents.extraction import Candidates
from examples.replay import replay_router


class PurchaseOrder(BaseModel):
    order: str
    quantity: PositiveInt


class OrderFixture:
    def read(self, source: SourceRef) -> tuple[PageQuote, ...]:
        return (
            PageQuote(
                document_id=source.reference,
                page=1,
                quote="Made-up purchase order PO009. Quantity 7.",
            ),
        )


def run_example():
    source = SourceRef(
        "synthetic-purchase-order", "application/pdf", "purchase_order", b""
    )
    kind = DocumentType(
        "purchase_order",
        PurchaseOrder,
        "Find the printed order number and item quantity.",
    )
    fields = {
        "order": {"value": "PO009", "source_value": "PO009", "location": 0},
        "quantity": {"value": "7", "source_value": "7", "location": 0},
    }
    models = replay_router({"documents.extract": (Candidates, {"fields": fields})})
    return extract(source, kind, OrderFixture(), models)
