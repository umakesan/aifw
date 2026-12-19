"""Optional HTTP access to the same product-owned extraction contract."""

from collections.abc import Callable
from hashlib import sha256
from hmac import compare_digest, digest
from re import fullmatch
from time import time
from typing import Any, Literal, Protocol

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import SecretStr

from quest_framework.core.contracts import Contract, NonEmpty, Scope
from quest_framework.documents import Draft
from quest_framework.policy import Denied, GuardedTransport, Policy, PolicyDenied

_CALLBACK_MAX_AGE_SECONDS = 300
_CALLBACK_CLOCK_SKEW_SECONDS = 30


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
    app = FastAPI(title="Quest Framework", version="0.2.0")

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
    route = policy.routes.get(service)
    if route is None:
        raise PolicyDenied(Denied(service, "unknown_service"))
    endpoint = route.endpoint
    body = result.model_dump_json().encode()
    key = signing_key.get_secret_value().encode()
    if not key:
        raise ValueError("A callback signing key is required")
    timestamp = str(int(time()))
    signature = _callback_signature(body, timestamp, key)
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
                "X-Quest-Timestamp": timestamp,
                "X-Quest-Signature": signature,
                "X-AIFW-Timestamp": timestamp,
                "X-AIFW-Signature": signature,
            },
        )
        response.raise_for_status()


def _callback_signature(body: bytes, timestamp: str, key: bytes) -> str:
    message = timestamp.encode("ascii") + b"." + body
    return f"sha256={digest(key, message, sha256).hex()}"


def verify_job_callback(
    body: bytes, timestamp: str, signature: str, signing_key: SecretStr
) -> bool:
    """Verify the received bytes and timestamp before parsing the job result.

    A receiver's product store handles duplicate deliveries within the window.
    """
    key = signing_key.get_secret_value().encode()
    if not key or not fullmatch(r"[0-9]{1,12}", timestamp) or not signature.isascii():
        return False
    age = int(time()) - int(timestamp)
    if not -_CALLBACK_CLOCK_SKEW_SECONDS <= age <= _CALLBACK_MAX_AGE_SECONDS:
        return False
    return compare_digest(_callback_signature(body, timestamp, key), signature)
