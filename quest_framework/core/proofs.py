"""Check each found value against the text a reader located."""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, TypeAlias

from pydantic import Field as Constraint

from quest_framework.core.contracts import (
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
# Signs: plus, minus, the hyphen and dash forms that PDF text uses for a
# minus, and an opening bracket. Currency marks that can touch a number.
_SIGNS = "+\u2212\\-(\u2010-\u2015\ufe63\uff0d"
_MARKS = "₹$€£¥₨"
_SIGNED = re.compile(rf"[{_SIGNS}{_MARKS}]?\s*\d")
# A digit group, a touching currency mark, or a sign or bracket followed only
# by spaces, currency marks and short currency words, as in "- 840",
# "− ₹ 840", "− INR 840", "- US$ 840" and "- Rupees 840". A hyphen inside a
# word, as in "Sub-total 840", is not a sign when a word follows it, but a
# sign that only spaces and marks part from the digits always is, as in
# "Refund-840" and "Total(840)".
_WORD = rf"[A-Za-z]{{1,8}}\.?(?=[\s{_MARKS}]|$)"
_NUMBER_BEFORE = re.compile(
    rf"(?:\d[,.]|[{_MARKS}]"
    rf"|(?<![^\W_])[{_SIGNS}](?:[\s{_MARKS}]|{_WORD})*"
    rf"|[{_SIGNS}][\s{_MARKS}]*)$"
)
# A digit group, a trailing minus as in "840-", or a credit or debit mark.
_NUMBER_AFTER = re.compile(rf"[,.]\d|[{_SIGNS}](?![\w])|\s?(?:CR|DR|Cr|Dr)\b")
# The text is whitespace-normalized, so a sign and its words fit in this tail.
_TAIL = 64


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
        and (
            _NUMBER_BEFORE.search(text, max(0, start - _TAIL), start)
            or _NUMBER_AFTER.match(text, end)
        )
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


class _Budget:
    """The search steps that one claim may spend across all its searches."""

    def __init__(self) -> None:
        self.left = _SEARCH_LIMIT

    def spend(self) -> bool:
        self.left -= 1
        return self.left >= 0


def _assign(
    spans: Sequence[str],
    text: str,
    window: Span,
    taken: Sequence[Span],
    budget: _Budget,
) -> list[Span] | None:
    """Distinct places for every span, longest first, or None.

    Spans that normalize alike are one repeated cell and take places in
    order. The search is iterative and spends `budget`; a span set it cannot
    place before the budget runs out is treated as unplaceable.
    """
    groups: dict[str, int] = {}
    for span in map(normalized, spans):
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
    slots = [
        span
        for span in sorted(groups, key=len, reverse=True)
        for _ in range(groups[span])
    ]
    chosen: list[tuple[int, Span]] = []
    start = 0
    while len(chosen) < len(slots):
        slot = len(chosen)
        options = candidates[slots[slot]]
        placed = [place for _, place in chosen]
        position = start
        while position < len(options):
            if not budget.spend():
                return None
            if not _overlaps(options[position], placed):
                break
            position += 1
        if position < len(options):
            chosen.append((position, options[position]))
            repeated = slot + 1 < len(slots) and slots[slot + 1] == slots[slot]
            start = position + 1 if repeated else 0
        elif chosen:
            start = chosen.pop()[0] + 1
        else:
            return None
    return [place for _, place in chosen]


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
    budget = _Budget()
    for index, text, window in windows:
        taken = claimed.setdefault(index, [])
        chosen = _assign(spans, text, window, taken, budget)
        if chosen is not None:
            taken.extend(chosen)
            return None
    if any(_assign(spans, text, window, [], budget) for _, text, window in windows):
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
