"""Installation rules and enforcement before any outside payload is sent."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated

import httpx
from pydantic import Field

from quest_framework.core.contracts import Contract, NonEmpty

AREAS = frozenset({"local", "global"})


def valid_country(country: str) -> bool:
    return country in AREAS or re.fullmatch(r"[A-Z]{2}", country) is not None


class Route(Contract):
    service: NonEmpty
    endpoint: NonEmpty
    countries: frozenset[str] = frozenset()
    keeps_data_days: Annotated[int, Field(strict=True, ge=0)] | None = None


class DataRule(Contract):
    services: frozenset[str]
    countries: frozenset[str]
    max_keep_days: Annotated[int, Field(strict=True, ge=0)]


@dataclass(frozen=True)
class Denied:
    service: str
    reason: str


class PolicyDenied(PermissionError):
    def __init__(self, denial: Denied):
        self.denial = denial
        super().__init__(f"{denial.service}: not allowed ({denial.reason})")


def _endpoint_matches(endpoint: str, url: str | httpx.URL) -> bool:
    try:
        expected = httpx.URL(endpoint)
        actual = httpx.URL(url)
    except httpx.InvalidURL:
        return False
    if (
        not expected.is_absolute_url
        or (expected.scheme, expected.host, expected.port)
        != (actual.scheme, actual.host, actual.port)
        or expected.username
        or expected.password
        or actual.username
        or actual.password
    ):
        return False
    if any(part in {".", ".."} for part in actual.path.split("/")):
        return False
    prefix = expected.path.rstrip("/")
    return actual.path == prefix or actual.path.startswith(prefix + "/")


def admit(
    route: Route, data_class: str, rules: Mapping[str, DataRule]
) -> Denied | None:
    rule = rules.get(data_class)
    if rule is None or route.service not in rule.services:
        return Denied(route.service, "service_denied")
    if not route.countries or not all(map(valid_country, route.countries)):
        return Denied(route.service, "unknown_country")
    if not route.countries.issubset(rule.countries):
        return Denied(route.service, "country_denied")
    if route.keeps_data_days is None:
        return Denied(route.service, "unknown_retention")
    if route.keeps_data_days > rule.max_keep_days:
        return Denied(route.service, "retention_denied")
    return None


class Policy:
    def __init__(self, routes: Mapping[str, Route], rules: Mapping[str, DataRule]):
        if any(name != route.service for name, route in routes.items()):
            raise ValueError("Route keys must match service names")
        self.routes = MappingProxyType(dict(routes))
        self.rules = MappingProxyType(dict(rules))

    def authorize(self, service: str, data_class: str, url: str | httpx.URL) -> Route:
        route = self.routes.get(service)
        if route is None:
            raise PolicyDenied(Denied(service, "unknown_service"))
        denial = admit(route, data_class, self.rules)
        if denial:
            raise PolicyDenied(denial)
        if not _endpoint_matches(route.endpoint, url):
            raise PolicyDenied(Denied(service, "endpoint_denied"))
        actual = httpx.URL(url)
        loopback = actual.host in {"localhost", "127.0.0.1", "::1"}
        if route.countries == {"local"} and not loopback:
            raise PolicyDenied(Denied(service, "local_endpoint_required"))
        if actual.scheme not in {"https", "wss"} and not (
            loopback and actual.scheme in {"http", "ws"}
        ):
            raise PolicyDenied(Denied(service, "transport_denied"))
        return route


class GuardedTransport(httpx.BaseTransport):
    def __init__(
        self,
        policy: Policy,
        service: str,
        data_class: str,
        transport: httpx.BaseTransport | None = None,
    ):
        self.policy = policy
        self.service = service
        self.data_class = data_class
        self.transport = transport if transport is not None else httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.policy.authorize(self.service, self.data_class, request.url)
        return self.transport.handle_request(request)

    def close(self) -> None:
        self.transport.close()


class GuardedAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(
        self,
        policy: Policy,
        service: str,
        data_class: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.policy = policy
        self.service = service
        self.data_class = data_class
        self.transport = (
            transport if transport is not None else httpx.AsyncHTTPTransport()
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.policy.authorize(self.service, self.data_class, request.url)
        return await self.transport.handle_async_request(request)

    async def aclose(self) -> None:
        await self.transport.aclose()
