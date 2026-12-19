"""Developer-owned extension for an invented delivery receipt."""

from pydantic import BaseModel, PositiveInt

from examples.replay import replay_router
from examples.synthetic_pdf import synthetic_pdf
from quest_framework.documents import DocumentType, SourceRef, extract
from quest_framework.documents.extraction import Candidates
from quest_framework.documents.readers import DoclingReader


class DeliveryReceipt(BaseModel):
    receipt: str
    units: PositiveInt


def valid_receipt(data):
    if not data.receipt.startswith("DR-"):
        return "invalid_receipt_prefix"
    return None


def read_receipt(identifier="DR-027"):
    kind = DocumentType(
        "delivery_receipt",
        DeliveryReceipt,
        "Read the receipt ID and delivered units.",
        checks=(valid_receipt,),
    )
    source = SourceRef(
        "made-up-delivery",
        "application/pdf",
        "invoice",
        synthetic_pdf((f"Receipt {identifier}", "Delivered 12")),
    )
    fields = {
        "receipt": {"location": 0, "value": identifier, "source_value": identifier},
        "units": {"location": 1, "value": "12", "source_value": "12"},
    }
    models = replay_router({"documents.extract": (Candidates, {"fields": fields})})
    return extract(source, kind, DoclingReader(), models)
