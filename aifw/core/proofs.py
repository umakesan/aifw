"""Check exact source locations and bind values to complete spans."""

import re
from collections.abc import Callable, Iterable

from aifw.core.contracts import CallMoment, ImageRegion, PageQuote, Passage, Proof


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


def check_proof(proof: Proof, sources: Iterable[Proof]) -> bool:
    quote = normalized(proof.quote)
    return bool(quote) and any(
        _same_location(proof, source) and quote in normalized(source.quote)
        for source in sources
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


def value_matches(
    value: str, source_value: str, proof: Proof, normalize: Callable[[str], object]
) -> bool:
    if not complete_span(source_value, proof.quote):
        return False
    try:
        return normalize(value) == normalize(source_value)
    except (TypeError, ValueError, ArithmeticError):
        return False
