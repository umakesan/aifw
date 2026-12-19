"""Record content-free usage and reserve a capped call before dispatch."""

import asyncio
import json
import math
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Literal, ParamSpec, Protocol, TypeVar
from uuid import uuid4

import httpx
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages.ai import add_usage
from pydantic import StrictInt


def json_utf8_length(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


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
    audio_seconds: float | None = None
    characters: int | None = None
    may_be_billed: bool = False

    def __post_init__(self) -> None:
        for name in ("input_tokens", "output_tokens", "characters", "cost_paise"):
            value = getattr(self, name)
            if value is not None and not _count(value):
                object.__setattr__(self, name, None)
                object.__setattr__(self, "cost_paise", None)
        if self.audio_seconds is not None and not _duration(self.audio_seconds):
            object.__setattr__(self, "audio_seconds", None)
            object.__setattr__(self, "cost_paise", None)


def _duration(value: object) -> bool:
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


@dataclass(frozen=True)
class Price:
    input_paise_per_thousand: StrictInt
    output_paise_per_thousand: StrictInt
    upper_paise: StrictInt
    paise_per_audio_second: StrictInt | None = None
    paise_per_thousand_characters: StrictInt | None = None

    def __post_init__(self) -> None:
        rates = (
            self.input_paise_per_thousand,
            self.output_paise_per_thousand,
            self.upper_paise,
        )
        if not all(map(_count, rates)) or any(
            rate is not None and not _count(rate)
            for rate in (
                self.paise_per_audio_second,
                self.paise_per_thousand_characters,
            )
        ):
            raise ValueError("Prices must be nonnegative integers")

    def charge(self, input_tokens: int, output_tokens: int) -> int | None:
        if not _count(input_tokens) or not _count(output_tokens):
            return None
        numerator = (
            input_tokens * self.input_paise_per_thousand
            + output_tokens * self.output_paise_per_thousand
        )
        return (numerator + 999) // 1000

    def covers(
        self, max_input_tokens: int | None, max_output_tokens: int | None
    ) -> bool:
        """Check the adapter's enforced maxima, including every priced unit."""
        if self.paise_per_audio_second or self.paise_per_thousand_characters:
            return False
        if self.input_paise_per_thousand and not _count(max_input_tokens):
            return False
        if self.output_paise_per_thousand and not _count(max_output_tokens):
            return False
        if not self.upper_paise and (
            self.input_paise_per_thousand or self.output_paise_per_thousand
        ):
            return False
        maximum = self.charge(max_input_tokens or 0, max_output_tokens or 0)
        return maximum is not None and maximum <= self.upper_paise


ChargeBasis = Literal["cost", "bound", "none"]


def reconcile(usage: Usage, reserved_paise: int) -> tuple[int, ChargeBasis]:
    """Book a known cost, else the bound when the call may have been billed.

    A call may have been billed when it succeeded, or when it failed after a
    request reached the provider without a clear rejection. A call that never
    left, or that the provider rejected, costs nothing.
    """
    if usage.cost_paise is not None:
        return usage.cost_paise, "cost"
    billed = usage.outcome == "ok" or (
        usage.outcome == "failed" and usage.may_be_billed
    )
    if billed and reserved_paise > 0:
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


class CallUsage(UsageMetadataCallbackHandler):
    """One model attempt or direct service, with incremental Pipecat counters."""

    def __init__(self) -> None:
        super().__init__()
        self.failed = False
        self.may_be_billed = False
        self._invalid = False
        self._seconds: Decimal | None = None
        self._characters: int | None = None

    def reply(self, status: int | None) -> None:
        """Record a request that left: its reply status, or None if unknown.

        A 4xx reply other than 408 is a rejection, which providers do not bill.
        """
        if status is None or not 400 <= status < 500 or status == 408:
            self.may_be_billed = True

    def unreported(self) -> None:
        """A billable part ended without its usage report: the cost is unknown."""
        self._invalid = True

    def add_tokens(self, inputs: int, outputs: int) -> None:
        if not _count(inputs) or not _count(outputs):
            self._invalid = True
            return
        self.usage_metadata["realtime"] = add_usage(
            self.usage_metadata.get("realtime"),
            {
                "input_tokens": inputs,
                "output_tokens": outputs,
                "total_tokens": inputs + outputs,
            },
        )

    def add_audio(self, seconds: float) -> None:
        if _duration(seconds):
            self._seconds = (self._seconds or Decimal(0)) + Decimal(str(seconds))
        else:
            self._invalid = True

    def add_characters(self, count: int) -> None:
        if _count(count):
            self._characters = (self._characters or 0) + count
        else:
            self._invalid = True

    def report(
        self, product: str, part: str, service: str, at: datetime, price: Price | None
    ) -> Usage:
        outcome: Literal["failed", "ok"] = "failed" if self.failed else "ok"
        inputs = outputs = cost = None
        details = self.usage_metadata.values()
        if self._invalid or any(
            not isinstance(detail, Mapping)
            or not _count(detail.get("input_tokens"))
            or not _count(detail.get("output_tokens"))
            or not _count(detail.get("total_tokens", 0))
            or (
                "total_tokens" in detail
                and detail["total_tokens"]
                != detail["input_tokens"] + detail["output_tokens"]
            )
            for detail in details
        ):
            return Usage(
                product,
                part,
                service,
                at,
                None,
                None,
                None,
                outcome,
                may_be_billed=self.may_be_billed,
            )
        if details:
            inputs = sum(detail["input_tokens"] for detail in details)
            outputs = sum(detail["output_tokens"] for detail in details)
            if price:
                cost = price.charge(inputs, outputs)
        elif (
            price
            and self._seconds is not None
            and price.paise_per_audio_second is not None
        ):
            cost = math.ceil(self._seconds * price.paise_per_audio_second)
        elif (
            price
            and self._characters is not None
            and price.paise_per_thousand_characters is not None
        ):
            cost = (
                self._characters * price.paise_per_thousand_characters + 999
            ) // 1000
        return Usage(
            product,
            part,
            service,
            at,
            inputs,
            outputs,
            cost,
            outcome,
            float(self._seconds) if self._seconds is not None else None,
            self._characters,
            self.may_be_billed,
        )


def _unsent(error: BaseException) -> bool:
    """Errors that prove no byte reached the provider: a refused connection,
    or the framework's own policy or spending refusal before the send."""
    from quest_framework.policy import PolicyDenied

    return isinstance(
        error, (httpx.ConnectError, httpx.ConnectTimeout, PolicyDenied, LimitReached)
    )


def send_recorded(
    usage: CallUsage | None, send: Callable[[], httpx.Response]
) -> httpx.Response:
    """Send one request and record whether the provider may bill it."""
    if usage is None:
        return send()
    try:
        response = send()
    except BaseException as error:
        if not _unsent(error):
            usage.reply(None)
        raise
    usage.reply(response.status_code)
    return response


async def asend_recorded(
    usage: CallUsage | None, send: Callable[[], Awaitable[httpx.Response]]
) -> httpx.Response:
    if usage is None:
        return await send()
    try:
        response = await send()
    except BaseException as error:
        if not _unsent(error):
            usage.reply(None)
        raise
    usage.reply(response.status_code)
    return response


P = ParamSpec("P")
T = TypeVar("T")


async def _offload(operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Drain the transaction before delivering cancellation to the caller."""
    task = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            cancelled = error
    result = task.result()
    if cancelled:
        raise cancelled
    return result


@dataclass(frozen=True)
class UsageMeter:
    """Meter calls to priced services. `prices` are keyed by service."""

    product: str
    sink: UsageSink
    limit_paise: int | None = None
    prices: Mapping[str, Price] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.product or (
            self.limit_paise is not None and not _count(self.limit_paise)
        ):
            raise ValueError("The meter needs a product and a nonnegative limit")
        if not isinstance(self.prices, MappingProxyType):
            object.__setattr__(self, "prices", MappingProxyType(dict(self.prices)))

    @contextmanager
    def measure(
        self,
        part: str,
        service: str,
        *,
        max_input_tokens: int | None = None,
        max_output_tokens: int | None = None,
    ) -> Iterator[CallUsage]:
        """Reserve before dispatch. Only pass hard limits enforced by the adapter."""
        price = self.prices.get(service)
        now = datetime.now(UTC)
        month = now.strftime("%Y-%m")
        key = uuid4().hex
        bounded = price is not None and price.covers(
            max_input_tokens, max_output_tokens
        )
        if (self.limit_paise is not None and not bounded) or not self.sink.reserve(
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

        handler = CallUsage()
        try:
            yield handler
        except BaseException:
            handler.failed = True
            raise
        finally:
            self.sink.finish(
                key, month, handler.report(self.product, part, service, now, price)
            )

    @asynccontextmanager
    async def ameasure(
        self,
        part: str,
        service: str,
        *,
        max_input_tokens: int | None = None,
        max_output_tokens: int | None = None,
    ) -> AsyncIterator[CallUsage]:
        stack = ExitStack()
        scope = self.measure(
            part,
            service,
            max_input_tokens=max_input_tokens,
            max_output_tokens=max_output_tokens,
        )
        try:
            yield await _offload(stack.enter_context, scope)
        except BaseException:
            await _offload(stack.__exit__, *sys.exc_info())
            raise
        else:
            await _offload(stack.close)
