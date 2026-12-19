"""Loopback demonstration of the submit-and-status interface."""

from threading import Lock
from uuid import uuid4

from fastapi import HTTPException, Request

from quest_framework.core.contracts import Scope
from quest_framework.documents import extract
from quest_framework.service import ExtractionRequest, JobResult, create_service
from examples.shop_invoice import (
    invoice_models,
    invoice_pdf,
    invoice_reader,
    invoice_type,
)


class FixtureJobs:
    def __init__(self):
        self.results: dict[tuple[str, str, str], JobResult] = {}
        self.lock = Lock()

    def submit(self, scope: Scope, request: ExtractionRequest) -> str:
        source = invoice_pdf()
        if (
            scope.case_id != "synthetic-invoice-case"
            or request.document_id != source.reference
            or request.document_type != "invoice"
        ):
            raise LookupError("Fixture document")
        reader, _ = invoice_reader()
        result = extract(source, invoice_type(), reader, invoice_models())
        job_id = uuid4().hex
        with self.lock:
            self.results[scope.product_id, scope.case_id, job_id] = JobResult(
                job_id=job_id, status="complete", result=result
            )
        return job_id

    def get(self, scope: Scope, job_id: str) -> JobResult:
        with self.lock:
            return self.results[scope.product_id, scope.case_id, job_id]


def fixture_scope(request: Request) -> Scope:
    case = request.headers.get("x-synthetic-case")
    if case not in {"synthetic-invoice-case", "different-synthetic-case"}:
        raise HTTPException(401, "Synthetic example case is required")
    return Scope(product_id="shop-invoice-fixture", case_id=case)


app = create_service(FixtureJobs(), fixture_scope)
