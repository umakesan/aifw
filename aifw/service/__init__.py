"""Optional HTTP access to the same product-owned extraction contract."""

from collections.abc import Callable
from hashlib import sha256
from hmac import new
from typing import Any, Literal, Protocol

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import SecretStr

from aifw.core.contracts import Contract, NonEmpty, Scope
from aifw.documents import Draft
from aifw.policy import GuardedTransport, Policy


class ExtractionRequest(Contract):
    document_id: NonEmpty
    document_type: NonEmpty


class Submission(Contract):
    job_id: NonEmpty


class JobResult(Contract):
    job_id: NonEmpty
    status: Literal["queued", "running", "complete", "failed"]
    result: Draft[Any] | None = None
    reason: str | None = None


class Jobs(Protocol):
    def submit(self, scope: Scope, request: ExtractionRequest) -> str: ...

    def get(self, scope: Scope, job_id: str) -> JobResult: ...


def create_service(jobs: Jobs, authorize: Callable[[Request], Scope]) -> FastAPI:
    """Expose submit and status. The product supplies identity and job storage."""
    app = FastAPI(title="aifw", version="0.1.0")

    @app.post("/documents/extract", response_model=Submission, status_code=202)
    def submit(body: ExtractionRequest, request: Request) -> Submission:
        scope = authorize(request)
        try:
            return Submission(job_id=jobs.submit(scope, body))
        except LookupError:
            raise HTTPException(404, "Document or type not found") from None

    @app.get("/jobs/{job_id}", response_model=JobResult)
    def status(job_id: str, request: Request) -> JobResult:
        scope = authorize(request)
        try:
            return jobs.get(scope, job_id)
        except LookupError:
            raise HTTPException(404, "Job not found") from None

    return app


def send_job_callback(
    result: JobResult, policy: Policy, service: str, signing_key: SecretStr
) -> None:
    """Deliver a signed result to a preconfigured product callback route."""
    endpoint = policy.routes[service].endpoint
    body = result.model_dump_json().encode()
    signature = new(signing_key.get_secret_value().encode(), body, sha256).hexdigest()
    with httpx.Client(
        transport=GuardedTransport(policy, service, "job_result"),
        trust_env=False,
        follow_redirects=False,
        timeout=10,
    ) as client:
        response = client.post(
            endpoint,
            content=body,
            headers={
                "Content-Type": "application/json",
                "X-AIFW-Signature": f"sha256={signature}",
            },
        )
        response.raise_for_status()
