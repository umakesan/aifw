"""Check each found value against the text a reader located."""

import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any

from pydantic import Field as Constraint

from aifw.core.contracts import (
    CallMoment,
    Contract,
    Field,
    ImageRegion,
    PageQuote,
    Passage,
    Proof,
    RawItem,
)


class ProofReport(Contract):
    checked: Annotated[int, Constraint(ge=0)]
    failed: dict[str, str]


def normalized(text: str) -> str:
    return " ".join(text.split())


def _same_location(proof: Proof, source: Proof) -> bool:
    match proof, source:
        case PageQuote(), PageQuote():
            return proof.document_id == source.document_id and proof.page == source.page
        case ImageRegion(), ImageRegion():
            return (proof.asset_id, proof.page, proof.box) == (
                source.asset_id,
                source.page,
                source.box,
            )
        case CallMoment(), CallMoment():
            return (
                proof.session_id == source.session_id
                and proof.start_ms == source.start_ms
                and proof.end_ms == source.end_ms
            )
        case Passage(), Passage():
            return (proof.source_id, proof.passage_id) == (
                source.source_id,
                source.passage_id,
            )
        case _:
            return False


def _located(proof: Proof, located: Sequence[Proof]) -> bool:
    quote = normalized(proof.quote)
    return bool(quote) and any(
        _same_location(proof, source) and quote in normalized(source.quote)
        for source in located
    )


def complete_span(value: str, quote: str) -> bool:
    span = normalized(value)
    text = normalized(quote)
    if not span:
        return False
    for match in re.finditer(r"(?<!\w)" + re.escape(span) + r"(?!\w)", text):
        before = text[: match.start()]
        after = text[match.end() :]
        if re.match(r"[+−\-₹$€£]?\s*\d", span) and (
            re.search(r"(?:\d[,.]|[+−\-₹$€£])$", before) or re.match(r"[,.]\d", after)
        ):
            continue
        return True
    return False


def at_item(reason: str, index: int) -> str:
    """Name the list item that made a whole list field unreadable."""
    return f"{reason}: item {index}"


def _failure(
    raw: RawItem | None, proofs: Sequence[Proof], located: Sequence[Proof]
) -> str | None:
    if not all(_located(proof, located) for proof in proofs):
        return "proof_failed"
    spans = [] if raw is None else [raw] if isinstance(raw, str) else [*raw.values()]
    if not spans or not all(
        complete_span(span, proof.quote) for span in spans for proof in proofs
    ):
        return "value_not_in_quote"
    return None


def _field_failure(field: Field[Any], located: Sequence[Proof]) -> str | None:
    if not isinstance(field.raw, tuple):
        return _failure(field.raw, field.proofs, located)
    for index, (raw, proof) in enumerate(zip(field.raw, field.proofs, strict=True)):
        if (reason := _failure(raw, (proof,), located)) is not None:
            return at_item(reason, index)
    return None


def check_proofs(
    fields: Mapping[str, Field[Any]], located: Sequence[Proof]
) -> ProofReport:
    """Each found field's proofs must sit in located text and quote its raw words.

    A list field is checked item by item: each item's words against the proof
    at the same index. The first failing item fails the whole field.
    """
    found = {name: field for name, field in fields.items() if field.status == "found"}
    failed = {
        name: reason
        for name, field in found.items()
        if (reason := _field_failure(field, located)) is not None
    }
    return ProofReport(checked=len(found), failed=failed)
