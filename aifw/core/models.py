"""Select LangChain models by purpose and authorize each provider transport."""

from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypedDict

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.runnables.config import merge_configs
from langsmith import tracing_context
from pydantic import BaseModel, SecretStr

from aifw.core.usage import UsageMeter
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

    def __init__(self, sync: GuardedTransport, async_: GuardedAsyncTransport):
        self.sync = sync
        self.async_ = async_

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self.sync.handle_request(request)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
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


_RETRYABLE = (httpx.TransportError, TimeoutError)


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
        self, config: ModelRoute, endpoint: str, data_class: str
    ) -> tuple[httpx.Client, httpx.AsyncClient, _ModelTransport]:
        transport = _ModelTransport(
            GuardedTransport(self.policy, config.service, data_class),
            GuardedAsyncTransport(self.policy, config.service, data_class),
        )
        options: _ClientOptions = {
            "base_url": endpoint,
            "timeout": config.timeout_seconds,
            "trust_env": False,
            "follow_redirects": False,
            "transport": transport,
        }
        return httpx.Client(**options), httpx.AsyncClient(**options), transport

    def _output_limit(self, name: str, config: ModelRoute) -> int | None:
        """Pass a hard generation limit only to adapters that enforce max_tokens."""
        if self.meter is None or self.meter.limit_paise is None or name in self.replay:
            return None
        if config.provider not in {
            "openai",
            "vercel",
            "anthropic",
            "google_genai",
            "cloudflare",
        }:
            return None
        price = self.meter.prices.get(config.service)
        if price is None or not price.output_paise_per_thousand:
            return None
        return (price.upper_paise * 1000 // price.output_paise_per_thousand) or None

    @contextmanager
    def _chat(self, name: str, data_class: str, purpose: str):
        config, endpoint = self._authorized(name, data_class)
        limit = self._output_limit(name, config)
        scope = (
            self.meter.measure(purpose, config.service, max_output_tokens=limit)
            if self.meter
            else nullcontext()
        )
        with scope as usage, tracing_context(enabled=False):
            if name in self.replay:
                yield self.replay[name](), usage
                return
            sync, async_, transport = self._clients(config, endpoint, data_class)
            with sync:
                yield (
                    _provider_chat(config, endpoint, sync, async_, transport, limit),
                    usage,
                )

    @asynccontextmanager
    async def _achat(self, name: str, data_class: str, purpose: str):
        config, endpoint = self._authorized(name, data_class)
        limit = self._output_limit(name, config)
        scope = (
            self.meter.ameasure(purpose, config.service, max_output_tokens=limit)
            if self.meter
            else nullcontext()
        )
        async with scope as usage:
            with tracing_context(enabled=False):
                if name in self.replay:
                    yield self.replay[name](), usage
                    return
                sync, async_, transport = self._clients(config, endpoint, data_class)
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
        first, *rest = [
            chain
            for chain in map(choice, (selection.primary, *selection.fallbacks))
            for _ in range(selection.attempts)
        ]
        if not rest:
            return first
        return first.with_fallbacks(rest, exceptions_to_handle=_RETRYABLE)

    def structured(
        self, purpose: str, data_class: str, schema: type[BaseModel]
    ) -> Runnable:
        def choice(name: str) -> Runnable:
            def invoke(payload, config):
                with self._chat(name, data_class, purpose) as (model, usage):
                    return model.with_structured_output(schema).invoke(
                        payload, _metered(config, usage)
                    )

            async def ainvoke(payload, config):
                async with self._achat(name, data_class, purpose) as (model, usage):
                    return await model.with_structured_output(schema).ainvoke(
                        payload, _metered(config, usage)
                    )

            return RunnableLambda(invoke, afunc=ainvoke, name=name)

        return self._routed(purpose, choice)

    def chat_model(self, purpose: str, data_class: str) -> Runnable:
        """Bind a stream to a configured model for a live conversation."""

        def choice(name: str) -> Runnable:
            def stream(payload, config):
                with self._chat(name, data_class, purpose) as (model, usage):
                    yield from model.stream(payload, _metered(config, usage))

            async def astream(payload, config):
                async with self._achat(name, data_class, purpose) as (model, usage):
                    async for chunk in model.astream(payload, _metered(config, usage)):
                        yield chunk

            return RunnableLambda(stream, afunc=astream, name=name)

        return self._routed(purpose, choice)
