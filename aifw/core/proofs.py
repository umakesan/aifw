"""Check each found value against the text a reader located."""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, TypeAlias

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


_JOINERS = {"\u200c", "\u200d"}
_SIGNED = re.compile(r"[+−\-₹$€£(]?\s*\d")
# A sign or bracket before the digits, even with spaces between, or a digit group.
# A digit group, a touching currency mark, or a sign or bracket followed only
# by spaces, currency marks and currency codes, as in "- 840", "− ₹ 840" and
# "− INR 840".
_NUMBER_BEFORE = re.compile(
    r"(?:\d[,.]|[₹$€£]|[+−\-(](?:[\s₹$€£]|(?:[A-Z]{3}|Rs\.?)(?=[\s₹$€£]|$))*)$"
)
_NUMBER_AFTER = re.compile(r"[,.]\d")


def _joins(char: str) -> bool:
    """A character that continues a word or a grapheme cluster."""
    return (
        char.isalnum()
        or char == "_"
        or char in _JOINERS
        or unicodedata.category(char).startswith("M")
    )


def _complete(span: str, text: str, start: int, end: int) -> bool:
    if start and _joins(text[start - 1]):
        return False
    if end < len(text) and _joins(text[end]):
        return False
    if unicodedata.category(text[start]).startswith("M"):
        return False
    return not (
        _SIGNED.match(span)
        and (_NUMBER_BEFORE.search(text[:start]) or _NUMBER_AFTER.match(text, end))
    )


Span: TypeAlias = tuple[int, int]


def _places(value: str, text: str, window: Span) -> list[Span]:
    """Every complete occurrence of `value` inside the window."""
    span = normalized(value)
    if not span:
        return []
    places = []
    found = text.find(span, window[0])
    while found != -1 and found + len(span) <= window[1]:
        if _complete(span, text, found, found + len(span)):
            places.append((found, found + len(span)))
        found = text.find(span, found + 1)
    return places


def _overlaps(place: Span, taken: Sequence[Span]) -> bool:
    return any(place[0] < end and start < place[1] for start, end in taken)


_SEARCH_LIMIT = 10_000


def _assign(spans: Sequence[str], text: str, window: Span, taken: list[Span]):
    """Distinct places for every span, longest first, or None.

    Equal spans share one candidate list and take places in order, and the
    search stops after a fixed number of steps; a span set it cannot place
    in time is treated as unplaceable.
    """
    groups: dict[str, int] = {}
    for span in spans:
        groups[span] = groups.get(span, 0) + 1
    candidates = {
        span: [
            place
            for place in _places(span, text, window)
            if not _overlaps(place, taken)
        ]
        for span in groups
    }
    if any(len(candidates[span]) < count for span, count in groups.items()):
        return None
    order = sorted(groups, key=len, reverse=True)
    steps = 0

    def place(index: int, chosen: list[Span]) -> list[Span] | None:
        nonlocal steps
        if index == len(order):
            return chosen
        span = order[index]
        need = groups[span]
        free = [found for found in candidates[span] if not _overlaps(found, chosen)]

        def pick(start: int, picked: list[Span]) -> list[Span] | None:
            nonlocal steps
            steps += 1
            if steps > _SEARCH_LIMIT:
                return None
            if len(picked) == need:
                return place(index + 1, [*chosen, *picked])
            for position in range(start, len(free)):
                if not _overlaps(free[position], picked):
                    result = pick(position + 1, [*picked, free[position]])
                    if result is not None:
                        return result
            return None

        return pick(0, [])

    return place(0, [])


Block: TypeAlias = tuple[int, str, Span]


def _windows(proof: Proof, located: Sequence[Proof], blocks: Sequence[int]):
    """Where the proof's quote sits in each candidate reader block."""
    quote = normalized(proof.quote)
    if not quote:
        return
    for index in blocks:
        source = located[index]
        if _same_location(proof, source):
            text = normalized(source.quote)
            for match in re.finditer(re.escape(quote), text):
                yield index, text, (match.start(), match.end())


def at_item(reason: str, index: int) -> str:
    """Name the list item that made a whole list field unreadable."""
    return f"{reason}: item {index}"


def _spans(raw: RawItem | None) -> list[str]:
    return [] if raw is None else [raw] if isinstance(raw, str) else [*raw.values()]


def _claim(
    raw: RawItem | None,
    windows: Sequence[Block],
    claimed: dict[int, list[Span]],
) -> str | None:
    """Claim distinct places for the raw words in one window, or say why not."""
    if not windows:
        return "proof_failed"
    spans = _spans(raw)
    if not spans:
        return "value_not_in_quote"
    for index, text, window in windows:
        taken = claimed.setdefault(index, [])
        chosen = _assign(spans, text, window, taken)
        if chosen is not None:
            taken.extend(chosen)
            return None
    if any(_assign(spans, text, window, []) for _, text, window in windows):
        return "proof_failed"
    return "value_not_in_quote"


def _field_failure(
    field: Field[Any], located: Sequence[Proof], cited: Sequence[int] | None
) -> str | None:
    if cited is not None and len(cited) != len(field.proofs):
        return "proof_failed"

    def blocks(item: int) -> Sequence[int]:
        if cited is None:
            return range(len(located))
        return (cited[item],) if 0 <= cited[item] < len(located) else ()

    if not isinstance(field.raw, tuple):
        for number, proof in enumerate(field.proofs):
            windows = tuple(_windows(proof, located, blocks(number)))
            if reason := _claim(field.raw, windows, {}):
                return reason
        return None
    claimed: dict[int, list[Span]] = {}
    for index, (raw, proof) in enumerate(zip(field.raw, field.proofs, strict=True)):
        windows = tuple(_windows(proof, located, blocks(index)))
        if (reason := _claim(raw, windows, claimed)) is not None:
            return at_item(reason, index)
    return None


def check_proofs(
    fields: Mapping[str, Field[Any]],
    located: Sequence[Proof],
    *,
    cited: Mapping[str, Sequence[int]] | None = None,
) -> ProofReport:
    """Each found field's proofs must sit in located text and quote its raw words.

    A list field is checked item by item: each item's words against the proof
    at the same index. The first failing item fails the whole field. Within a
    field, every populated span needs its own printed place, so two cells or
    two items cannot rest on one number. `cited` gives, per field, the index
    of the reader block each proof came from, which keeps identical blocks
    apart.
    """
    found = {name: field for name, field in fields.items() if field.status == "found"}
    failed = {
        name: reason
        for name, field in found.items()
        if (
            reason := (
                "proof_failed"
                if cited is not None and name not in cited
                else _field_failure(
                    field, located, None if cited is None else cited[name]
                )
            )
        )
        is not None
    }
    return ProofReport(checked=len(found), failed=failed)
