"""Record content-free usage and reserve a capped call before dispatch."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Protocol
from uuid import uuid4

from langchain_core.callbacks import UsageMetadataCallbackHandler


@dataclass(frozen=True)
class Usage:
    product: str
    part: str
    service: str
    at: datetime
    input_tokens: int | None
    output_tokens: int | None
    cost_paise: int | None
    outcome: Literal["ok", "failed", "limit_reached"]


@dataclass(frozen=True)
class Price:
    input_paise_per_thousand: int
    output_paise_per_thousand: int
    upper_paise: int

    def __post_init__(self) -> None:
        if (
            min(
                self.input_paise_per_thousand,
                self.output_paise_per_thousand,
                self.upper_paise,
            )
            < 0
        ):
            raise ValueError("Prices cannot be negative")

    def charge(self, input_tokens: int, output_tokens: int) -> int:
        numerator = (
            input_tokens * self.input_paise_per_thousand
            + output_tokens * self.output_paise_per_thousand
        )
        return (numerator + 999) // 1000


ChargeBasis = Literal["cost", "bound", "none"]


def reconcile(usage: Usage, reserved_paise: int) -> tuple[int, ChargeBasis]:
    """What a finished call adds to the month's spend, and on what basis.

    A known cost is booked. A successful call with no cost books its
    reservation, the bounded upper charge. Any other call books nothing.
    """
    if usage.cost_paise is not None:
        return usage.cost_paise, "cost"
    if usage.outcome == "ok" and reserved_paise > 0:
        return reserved_paise, "bound"
    return 0, "none"


class UsageSink(Protocol):
    """Product-owned storage for content-free usage rows and the monthly cap.

    `reserve` admits a call only while the month's spend, its open
    reservations and `upper_paise` stay within `limit_paise`. `finish` must
    release the call's reservation on every outcome, and in the same
    transaction book the charge that `reconcile` gives. A second `finish`
    for the same key changes nothing.
    """

    def reserve(
        self,
        key: str,
        product: str,
        month: str,
        upper_paise: int,
        limit_paise: int | None,
    ) -> bool: ...

    def finish(self, key: str, month: str, usage: Usage) -> None: ...


class LimitReached(PermissionError):
    reason = "limit_reached"


@dataclass(frozen=True)
class UsageMeter:
    """Meter calls to priced services. `prices` are keyed by service."""

    product: str
    sink: UsageSink
    limit_paise: int | None = None
    prices: Mapping[str, Price] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.product or (self.limit_paise is not None and self.limit_paise < 0):
            raise ValueError("The meter needs a product and a nonnegative limit")

    @contextmanager
    def measure(
        self, part: str, service: str
    ) -> Iterator[UsageMetadataCallbackHandler]:
        price = self.prices.get(service)
        now = datetime.now(UTC)
        month = now.strftime("%Y-%m")
        key = uuid4().hex
        if (self.limit_paise is not None and price is None) or not self.sink.reserve(
            key,
            self.product,
            month,
            price.upper_paise if price else 0,
            self.limit_paise,
        ):
            self.sink.finish(
                key,
                month,
                Usage(
                    self.product, part, service, now, None, None, None, "limit_reached"
                ),
            )
            raise LimitReached("Monthly limit reached or call price is unbounded")

        handler = UsageMetadataCallbackHandler()
        succeeded = False
        try:
            yield handler
            succeeded = True
        finally:
            usage = tuple(handler.usage_metadata.values())
            input_tokens = (
                sum(detail["input_tokens"] for detail in usage) if usage else None
            )
            output_tokens = (
                sum(detail["output_tokens"] for detail in usage) if usage else None
            )
            cost = (
                price.charge(input_tokens, output_tokens)
                if price and input_tokens is not None and output_tokens is not None
                else None
            )
            self.sink.finish(
                key,
                month,
                Usage(
                    self.product,
                    part,
                    service,
                    now,
                    input_tokens,
                    output_tokens,
                    cost,
                    "ok" if succeeded else "failed",
                ),
            )
