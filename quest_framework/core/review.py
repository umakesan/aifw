"""Apply a document type's review settings to checked results."""

from hashlib import sha256
from typing import Annotated, Literal

from pydantic import Field

from quest_framework.core.contracts import Contract


class ReviewRule(Contract):
    mode: Literal["all", "flagged_only"] = "flagged_only"
    max_cannot_read: Annotated[int, Field(ge=0)] = 0
    spot_check_percent: Annotated[int, Field(ge=0, le=100)] = 0


class ReviewMark(Contract):
    status: Literal["approved_automatically", "needs_check"]
    reasons: tuple[str, ...] = ()


def review_mark(
    reference: str,
    rule: ReviewRule,
    cannot_read: int,
    check_failures: tuple[str, ...] = (),
    proof_failures: tuple[str, ...] = (),
) -> ReviewMark:
    reasons: list[str] = [*proof_failures, *check_failures]
    if rule.mode == "all":
        reasons.append("review_all")
    if cannot_read > rule.max_cannot_read:
        reasons.append("unreadable_fields")
    sample = int.from_bytes(sha256(reference.encode()).digest()[:8], "big") % 100
    if sample < rule.spot_check_percent:
        reasons.append("spot_check")
    if reasons:
        return ReviewMark(status="needs_check", reasons=tuple(dict.fromkeys(reasons)))
    return ReviewMark(status="approved_automatically")
