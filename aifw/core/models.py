"""Select LangChain models by purpose and authorize each provider transport."""

from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypedDict

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.runnables.config import merge_configs
from langsmith import tracing_context
from pydantic import BaseModel, SecretStr

from aifw.core.usage import Price, UsageMeter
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
    price: Price | None = None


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
            model=config.model,
            account_id=config.account_id,
            api_token=key,
            base_url=endpoint,
            client=sync,
            async_client=async_,
        )
    raise ValueError(f"Unknown chat provider: {config.provider}")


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

    def _clients(
        self, name: str, data_class: str
    ) -> tuple[ModelRoute, str, httpx.Client, httpx.AsyncClient, _ModelTransport]:
        config = self.models[name]
        route = self.policy.routes.get(config.service)
        if route is None:
            raise PolicyDenied(Denied(config.service, "unknown_service"))
        endpoint = route.endpoint
        self.policy.authorize(config.service, data_class, endpoint)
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
        return (
            config,
            endpoint,
            httpx.Client(**options),
            httpx.AsyncClient(**options),
            transport,
        )

    @contextmanager
    def _chat(self, name: str, data_class: str):
        if name in self.replay:
            yield self.replay[name]()
            return
        config, endpoint, sync, async_, transport = self._clients(name, data_class)
        with sync:
            yield _provider_chat(config, endpoint, sync, async_, transport)

    @asynccontextmanager
    async def _achat(self, name: str, data_class: str):
        if name in self.replay:
            yield self.replay[name]()
            return
        config, endpoint, sync, async_, transport = self._clients(name, data_class)
        with sync:
            async with async_:
                yield _provider_chat(config, endpoint, sync, async_, transport)

    def _measure(self, name: str, purpose: str):
        if self.meter is None:
            return nullcontext()
        route = self.models[name]
        return self.meter.measure(purpose, route.service, route.price)

    def _options(
        self, purpose: str, data_class: str, schema: type[BaseModel] | None
    ) -> Runnable:
        selection = self.purposes[purpose]

        def choice(name: str) -> Runnable:
            def invoke(payload, config):
                with (
                    self._chat(name, data_class) as model,
                    self._measure(name, purpose) as usage,
                    tracing_context(enabled=False),
                ):
                    if usage is not None:
                        config = merge_configs(config, {"callbacks": [usage]})
                    chain = (
                        model.with_structured_output(schema)
                        if schema is not None
                        else model
                    )
                    return chain.invoke(payload, config)

            async def ainvoke(payload, config):
                async with self._achat(name, data_class) as model:
                    with (
                        self._measure(name, purpose) as usage,
                        tracing_context(enabled=False),
                    ):
                        if usage is not None:
                            config = merge_configs(config, {"callbacks": [usage]})
                        chain = (
                            model.with_structured_output(schema)
                            if schema is not None
                            else model
                        )
                        return await chain.ainvoke(payload, config)

            chain: Runnable = RunnableLambda(invoke, afunc=ainvoke, name=name)
            if selection.attempts > 1:
                chain = chain.with_retry(
                    retry_if_exception_type=(httpx.TransportError, TimeoutError),
                    stop_after_attempt=selection.attempts,
                )
            return chain

        primary = choice(selection.primary)
        if not selection.fallbacks:
            return primary
        return primary.with_fallbacks(
            [choice(name) for name in selection.fallbacks],
            exceptions_to_handle=(httpx.TransportError, TimeoutError),
        )

    def structured(
        self, purpose: str, data_class: str, schema: type[BaseModel]
    ) -> Runnable:
        return self._options(purpose, data_class, schema)

    def chat_model(self, purpose: str, data_class: str) -> Runnable:
        """Bind a stream to a configured model for a live conversation."""
        name = self.purposes[purpose].primary

        def stream(payload, config):
            with (
                self._chat(name, data_class) as model,
                self._measure(name, purpose) as usage,
                tracing_context(enabled=False),
            ):
                if usage is not None:
                    config = merge_configs(config, {"callbacks": [usage]})
                yield from model.stream(payload, config)

        async def astream(payload, config):
            async with self._achat(name, data_class) as model:
                with (
                    self._measure(name, purpose) as usage,
                    tracing_context(enabled=False),
                ):
                    if usage is not None:
                        config = merge_configs(config, {"callbacks": [usage]})
                    async for chunk in model.astream(payload, config):
                        yield chunk

        return RunnableLambda(stream, afunc=astream, name=name)
