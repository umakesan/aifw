"""Select LangChain models by purpose and authorize each provider transport."""

import asyncio
import time
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from random import uniform
from types import MappingProxyType
from typing import TypedDict

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import convert_to_messages, messages_to_dict
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.runnables.config import merge_configs
from langchain_core.utils.function_calling import convert_to_openai_tool
from langsmith import tracing_context
from pydantic import BaseModel, SecretStr

from aifw.core.usage import LimitReached, UsageMeter, json_utf8_length
from aifw.policy import (
    Denied,
    GuardedAsyncTransport,
    GuardedTransport,
    Policy,
    PolicyDenied,
)


@dataclass(frozen=True)
class ModelRoute:
    provider: str
    service: str
    model: str
    api_key: SecretStr | None = field(default=None, repr=False)
    account_id: str | None = None
    timeout_seconds: float = 30


@dataclass(frozen=True)
class Selection:
    primary: str
    fallbacks: tuple[str, ...] = ()
    attempts: int = 1

    def __post_init__(self) -> None:
        if not 1 <= self.attempts <= 5:
            raise ValueError("Model attempts must be between 1 and 5")


class _ModelTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """Handle the Google client's shared sync and async transport option."""

    def __init__(
        self,
        sync: GuardedTransport,
        async_: GuardedAsyncTransport,
        max_request_bytes: int | None,
    ):
        self.sync = sync
        self.async_ = async_
        self.max_request_bytes = max_request_bytes

    def _check_size(self, body: bytes) -> None:
        if self.max_request_bytes is not None and len(body) > self.max_request_bytes:
            raise LimitReached("Serialized request exceeds the reserved input bound")

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.max_request_bytes is not None:
            self._check_size(request.read())
        return self.sync.handle_request(request)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.max_request_bytes is not None:
            self._check_size(await request.aread())
        return await self.async_.handle_async_request(request)

    def close(self) -> None:
        self.sync.close()

    async def aclose(self) -> None:
        await self.async_.aclose()


class _ClientOptions(TypedDict):
    base_url: str
    timeout: float
    trust_env: bool
    follow_redirects: bool
    transport: _ModelTransport


def _provider_chat(
    config: ModelRoute,
    endpoint: str,
    sync: httpx.Client,
    async_: httpx.AsyncClient,
    transport: _ModelTransport,
    max_output_tokens: int | None,
) -> BaseChatModel:
    key = config.api_key.get_secret_value() if config.api_key is not None else None
    if config.provider != "ollama" and not key:
        raise ValueError(f"A configured key is required for {config.provider}")

    if config.provider in {"openai", "vercel"}:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=config.model,
            base_url=endpoint,
            api_key=config.api_key,
            max_tokens=max_output_tokens,
            max_retries=0,
            http_client=sync,
            http_async_client=async_,
            timeout=config.timeout_seconds,
        )
    if config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=config.model,
            base_url=endpoint,
            api_key=config.api_key,
            max_tokens=max_output_tokens,
            max_retries=0,
            http_client=sync,
            http_async_client=async_,
            timeout=config.timeout_seconds,
        )
    if config.provider == "google_genai":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=config.model,
            base_url=endpoint,
            api_key=config.api_key,
            vertexai=False,
            max_tokens=max_output_tokens,
            max_retries=0,
            timeout=config.timeout_seconds,
            client_args={
                "transport": transport,
                "trust_env": False,
                "follow_redirects": False,
            },
        )
    if config.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.model,
            base_url=endpoint,
            client_kwargs={
                "transport": transport,
                "trust_env": False,
                "follow_redirects": False,
                "timeout": config.timeout_seconds,
            },
        )
    if config.provider == "cloudflare":
        from langchain_cloudflare import ChatCloudflareWorkersAI

        if not config.account_id:
            raise ValueError("Cloudflare requires an account ID")
        sync.headers["Authorization"] = f"Bearer {key}"
        async_.headers["Authorization"] = f"Bearer {key}"
        return ChatCloudflareWorkersAI(
            model_name=config.model,
            max_tokens=max_output_tokens,
            max_retries=0,
            cloudflare_account_id=config.account_id,
            cloudflare_api_token=config.api_key,
            cloudflare_api_base=endpoint,
            client=sync,
            async_client=async_,
        )
    raise ValueError(f"Unknown chat provider: {config.provider}")


_SDK_MODULES = {"openai", "anthropic", "google", "ollama"}
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_MAX_RETRY_AFTER = 30


class _RetryableCall(RuntimeError):
    pass


def _retry_delay(error: Exception, attempt: int) -> float | None:
    statuses = (httpx.HTTPStatusError, httpx.TransportError, TimeoutError)
    sdk = type(error).__module__.partition(".")[0] in _SDK_MODULES
    if not sdk and not isinstance(error, statuses):
        return None
    response = getattr(error, "response", None)
    status = getattr(error, "status_code", getattr(error, "code", None))
    if status is None:
        status = getattr(response, "status_code", None)
    if status not in _RETRY_STATUS and not (
        isinstance(error, (httpx.TransportError, TimeoutError))
        or sdk
        and isinstance(error.__cause__, (httpx.TransportError, TimeoutError))
    ):
        return None
    retry_after = getattr(response, "headers", {}).get("retry-after")
    if retry_after:
        seconds: float
        try:
            seconds = int(retry_after)
        except ValueError:
            try:
                seconds = (
                    parsedate_to_datetime(retry_after) - datetime.now(UTC)
                ).total_seconds()
            except (ValueError, TypeError, OverflowError):
                seconds = 0
        if seconds > _MAX_RETRY_AFTER:
            return None
        if seconds > 0:
            return seconds
    return uniform(0.1, min(2.0, 0.2 * 2**attempt))


def _input_bound(payload, schema: type[BaseModel] | None) -> int | None:
    if isinstance(payload, str):
        payload = [("user", payload)]
    elif isinstance(payload, PromptValue):
        payload = payload.to_messages()
    messages = convert_to_messages(payload)
    if any(not isinstance(message.content, str) for message in messages):
        return None
    try:
        request: dict[str, object] = {"messages": messages_to_dict(messages)}
        if schema is not None:
            request["response_format"] = schema.model_json_schema()
            request["tools"] = [convert_to_openai_tool(schema)]
        # Allow for the adapter's envelope, then verify the SDK's exact serialized body.
        return json_utf8_length(request) + 512
    except (TypeError, ValueError):
        return None


def _metered(
    config: RunnableConfig, usage: BaseCallbackHandler | None
) -> RunnableConfig:
    if usage is None:
        return config
    return merge_configs(config, {"callbacks": [usage]})


class ModelRouter:
    """Product configuration plus optional trusted, local replay model builders."""

    def __init__(
        self,
        policy: Policy,
        models: Mapping[str, ModelRoute],
        purposes: Mapping[str, Selection],
        replay: Mapping[str, Callable[[], BaseChatModel]] | None = None,
        meter: UsageMeter | None = None,
    ):
        self.policy = policy
        self.models = MappingProxyType(dict(models))
        self.purposes = MappingProxyType(dict(purposes))
        self.replay = MappingProxyType(dict(replay or {}))
        self.meter = meter

    def _authorized(self, name: str, data_class: str) -> tuple[ModelRoute, str]:
        config = self.models[name]
        route = self.policy.routes.get(config.service)
        if route is None:
            raise PolicyDenied(Denied(config.service, "unknown_service"))
        self.policy.authorize(config.service, data_class, route.endpoint)
        return config, route.endpoint

    def _clients(
        self,
        config: ModelRoute,
        endpoint: str,
        data_class: str,
        input_bound: int | None,
    ) -> tuple[httpx.Client, httpx.AsyncClient, _ModelTransport]:
        transport = _ModelTransport(
            GuardedTransport(self.policy, config.service, data_class),
            GuardedAsyncTransport(self.policy, config.service, data_class),
            input_bound,
        )
        options: _ClientOptions = {
            "base_url": endpoint,
            "timeout": config.timeout_seconds,
            "trust_env": False,
            "follow_redirects": False,
            "transport": transport,
        }
        return httpx.Client(**options), httpx.AsyncClient(**options), transport

    def _bounds(
        self, name: str, config: ModelRoute, payload, schema: type[BaseModel] | None
    ) -> tuple[int | None, int | None]:
        if self.meter is None or self.meter.limit_paise is None or name in self.replay:
            return None, None
        if config.provider not in {
            "openai",
            "vercel",
            "anthropic",
            "google_genai",
            "cloudflare",
        }:
            return None, None
        price = self.meter.prices.get(config.service)
        if price is None:
            return None, None
        inputs = (
            _input_bound(payload, schema) if price.input_paise_per_thousand else None
        )
        if not price.output_paise_per_thousand:
            return inputs, None
        remaining = (
            price.upper_paise * 1000 - (inputs or 0) * price.input_paise_per_thousand
        )
        outputs = remaining // price.output_paise_per_thousand
        return inputs, outputs if outputs > 0 else None

    @contextmanager
    def _chat(self, name: str, data_class: str, purpose: str, payload, schema=None):
        config, endpoint = self._authorized(name, data_class)
        inputs, limit = self._bounds(name, config, payload, schema)
        scope = (
            self.meter.measure(
                purpose,
                config.service,
                max_input_tokens=inputs,
                max_output_tokens=limit,
            )
            if self.meter
            else nullcontext()
        )
        with scope as usage, tracing_context(enabled=False):
            if name in self.replay:
                yield self.replay[name](), usage
                return
            sync, async_, transport = self._clients(
                config, endpoint, data_class, inputs
            )
            with sync:
                yield (
                    _provider_chat(config, endpoint, sync, async_, transport, limit),
                    usage,
                )

    @asynccontextmanager
    async def _achat(
        self, name: str, data_class: str, purpose: str, payload, schema=None
    ):
        config, endpoint = self._authorized(name, data_class)
        inputs, limit = self._bounds(name, config, payload, schema)
        scope = (
            self.meter.ameasure(
                purpose,
                config.service,
                max_input_tokens=inputs,
                max_output_tokens=limit,
            )
            if self.meter
            else nullcontext()
        )
        async with scope as usage:
            with tracing_context(enabled=False):
                if name in self.replay:
                    yield self.replay[name](), usage
                    return
                sync, async_, transport = self._clients(
                    config, endpoint, data_class, inputs
                )
                with sync:
                    async with async_:
                        yield (
                            _provider_chat(
                                config, endpoint, sync, async_, transport, limit
                            ),
                            usage,
                        )

    def _routed(self, purpose: str, choice: Callable[[str], Runnable]) -> Runnable:
        """Try each model in order, `attempts` times, while sends fail in transit."""
        selection = self.purposes[purpose]
        chains = [
            chain
            for chain in map(choice, (selection.primary, *selection.fallbacks))
            for _ in range(selection.attempts)
        ]
        if len(chains) == 1:
            return chains[0]

        def with_delay(chain: Runnable, attempt: int) -> Runnable:
            def stream(payload, config):
                started = False
                try:
                    for chunk in chain.stream(payload, config):
                        started = True
                        yield chunk
                except Exception as error:
                    delay = None if started else _retry_delay(error, attempt)
                    if delay is None:
                        raise
                    time.sleep(delay)
                    raise _RetryableCall("Model attempt failed in transit") from error

            async def astream(payload, config):
                started = False
                try:
                    async for chunk in chain.astream(payload, config):
                        started = True
                        yield chunk
                except Exception as error:
                    delay = None if started else _retry_delay(error, attempt)
                    if delay is None:
                        raise
                    await asyncio.sleep(delay)
                    raise _RetryableCall("Model attempt failed in transit") from error

            return RunnableLambda(stream, afunc=astream, name=chain.get_name())

        first, *rest = [
            with_delay(chain, attempt) for attempt, chain in enumerate(chains[:-1])
        ] + chains[-1:]
        return first.with_fallbacks(rest, exceptions_to_handle=(_RetryableCall,))

    def structured(
        self, purpose: str, data_class: str, schema: type[BaseModel]
    ) -> Runnable:
        def choice(name: str) -> Runnable:
            def invoke(payload, config):
                with self._chat(name, data_class, purpose, payload, schema) as (
                    model,
                    usage,
                ):
                    return model.with_structured_output(schema).invoke(
                        payload, _metered(config, usage)
                    )

            async def ainvoke(payload, config):
                async with self._achat(name, data_class, purpose, payload, schema) as (
                    model,
                    usage,
                ):
                    return await model.with_structured_output(schema).ainvoke(
                        payload, _metered(config, usage)
                    )

            return RunnableLambda(invoke, afunc=ainvoke, name=name)

        return self._routed(purpose, choice)

    def chat_model(self, purpose: str, data_class: str) -> Runnable:
        """Bind a stream to a configured model for a live conversation."""

        def choice(name: str) -> Runnable:
            def stream(payload, config):
                with self._chat(name, data_class, purpose, payload) as (model, usage):
                    yield from model.stream(payload, _metered(config, usage))

            async def astream(payload, config):
                async with self._achat(name, data_class, purpose, payload) as (
                    model,
                    usage,
                ):
                    async for chunk in model.astream(payload, _metered(config, usage)):
                        yield chunk

            return RunnableLambda(stream, afunc=astream, name=name)

        return self._routed(purpose, choice)
