"""Typed results and the source locations that support them."""

from typing import Annotated, Generic, Literal, TypeAlias, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    model_validator,
)
from pydantic import Field as Constraint

from aifw.extraction import Evidence, ExtractedField

T = TypeVar("T")


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Value cannot be blank")
    return value


NonEmpty = Annotated[str, AfterValidator(_nonblank)]
PageNumber = Annotated[int, Constraint(strict=True, ge=1)]
Timestamp = Annotated[int, Constraint(strict=True, ge=0)]


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Box(Contract):
    x: float
    y: float
    width: float
    height: float

    @model_validator(mode="after")
    def within_page(self) -> "Box":
        if not (
            0 <= self.x < 1
            and 0 <= self.y < 1
            and 0 < self.width <= 1 - self.x + 1e-9
            and 0 < self.height <= 1 - self.y + 1e-9
        ):
            raise ValueError("Box must have a positive area within the page")
        return self


class PageQuote(Contract):
    kind: Literal["page"] = "page"
    document_id: NonEmpty
    page: PageNumber
    quote: NonEmpty


class ImageRegion(Contract):
    kind: Literal["image"] = "image"
    asset_id: NonEmpty
    page: PageNumber = 1
    box: Box
    quote: NonEmpty


class CallMoment(Contract):
    kind: Literal["call"] = "call"
    session_id: NonEmpty
    start_ms: Timestamp
    end_ms: Timestamp
    quote: NonEmpty

    @model_validator(mode="after")
    def ordered(self) -> "CallMoment":
        if self.start_ms >= self.end_ms:
            raise ValueError("A call moment must start before it ends")
        return self


class Passage(Contract):
    kind: Literal["passage"] = "passage"
    source_id: NonEmpty
    passage_id: NonEmpty
    quote: NonEmpty


Proof: TypeAlias = Annotated[
    PageQuote | ImageRegion | CallMoment | Passage, Constraint(discriminator="kind")
]


class Field(Contract, Generic[T]):
    value: T | None = None
    raw: str | None = None
    status: Literal["found", "cannot_read"]
    proofs: tuple[Proof, ...] = ()
    reason: str | None = None

    @model_validator(mode="after")
    def evidence_required(self) -> "Field[T]":
        if self.status == "found" and (self.value is None or not self.proofs):
            raise ValueError("Found values require proof")
        if self.status == "cannot_read" and (
            self.value is not None or self.raw is not None or self.proofs
        ):
            raise ValueError("Unreadable fields cannot carry a value or proof")
        return self


class Scope(Contract):
    product_id: NonEmpty
    case_id: NonEmpty


def from_legacy(field: ExtractedField) -> Field[str]:
    source = field.evidence
    return Field[str](
        status="found",
        value=field.value,
        raw=field.value,
        proofs=(
            PageQuote(
                document_id=source.document_id, page=source.page, quote=source.quote
            ),
        ),
    )


def to_legacy(field: Field[str]) -> ExtractedField:
    if (
        field.status != "found"
        or field.value is None
        or len(field.proofs) != 1
        or not isinstance(field.proofs[0], PageQuote)
    ):
        raise ValueError("Expected a found string with one page quote")
    source = field.proofs[0]
    return ExtractedField(
        field.value, Evidence(source.document_id, source.page, source.quote)
    )
