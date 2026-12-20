"""Select LangChain models by purpose and authorize each provider transport."""

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from random import uniform
from types import MappingProxyType
from typing import Any, NamedTuple, TypedDict

import httpx
from langchain_core.callbacks import AsyncCallbackHandler, BaseCallbackHandler
from langchain_core.exceptions import ModelError, ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, convert_to_messages, messages_to_dict
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tracers.context import _configure_hooks
from langchain_core.tracers.stdout import ConsoleCallbackHandler
from langchain_core.utils.env import env_var_is_set
from langchain_core.utils.function_calling import convert_to_openai_tool
from langsmith import tracing_context
from pydantic import BaseModel, SecretStr, ValidationError

from quest_framework.core.failures import ModelOutputInvalid
from quest_framework.core.usage import (
    CallUsage,
    LimitReached,
    UsageMeter,
    asend_recorded,
    json_utf8_length,
    send_recorded,
)
from quest_framework.policy import (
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


# Where each provider's request carries its output token ceiling.
_CEILING_PATHS: dict[str, tuple[tuple[str, ...], ...]] = {
    "openai": (("max_completion_tokens",), ("max_tokens",)),
    "vercel": (("max_completion_tokens",), ("max_tokens",)),
    "anthropic": (("max_tokens",),),
    "google_genai": (("generationConfig", "maxOutputTokens"),),
    "cloudflare": (("max_tokens",),),
}


# The OpenAI adapter sends some models to the Responses API, with its own field.
_RESPONSES_CEILING = (("max_output_tokens",),)


def _output_ceiling(body: bytes, provider: str, operation: str = "") -> int | None:
    """The positive output ceiling at the field that this provider and operation
    honour, if present."""
    try:
        request = json.loads(body)
    except ValueError:
        return None
    paths = _CEILING_PATHS.get(provider, ())
    if provider in {"openai", "vercel"} and operation.rstrip("/").endswith(
        "/responses"
    ):
        paths = _RESPONSES_CEILING
    for path in paths:
        value: object = request
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if type(value) is int and value > 0:
            return value
    return None


class _ModelTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """Check the final request against the reservation, then send and record it.

    The Google client shares one option for its sync and async transport.
    """

    def __init__(
        self,
        sync: GuardedTransport,
        async_: GuardedAsyncTransport,
        max_request_bytes: int | None,
        max_output_tokens: int | None = None,
        usage: CallUsage | None = None,
        *,
        provider: str = "",
    ):
        self.provider = provider
        self.sync = sync
        self.async_ = async_
        self.max_request_bytes = max_request_bytes
        self.max_output_tokens = max_output_tokens
        self.usage = usage

    def _check(self, body: bytes, operation: str) -> None:
        if self.max_request_bytes is not None and len(body) > self.max_request_bytes:
            raise LimitReached("Serialized request exceeds the reserved input bound")
        if self.max_output_tokens is not None:
            ceiling = _output_ceiling(body, self.provider, operation)
            if ceiling is None or ceiling > self.max_output_tokens:
                raise LimitReached("Request lacks the reserved output ceiling")

    def _checked(self) -> bool:
        return self.max_request_bytes is not None or self.max_output_tokens is not None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self._checked():
            self._check(request.read(), request.url.path)
        return send_recorded(self.usage, lambda: self.sync.handle_request(request))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self._checked():
            self._check(await request.aread(), request.url.path)
        return await asend_recorded(
            self.usage, lambda: self.async_.handle_async_request(request)
        )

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
            max_completion_tokens=max_output_tokens,
            max_retries=0,
            cache=False,
            http_client=sync,
            http_async_client=async_,
            timeout=config.timeout_seconds,
        )
    if config.provider == "anthropic":
        from quest_framework.core.anthropic_chat import anthropic_chat

        assert key is not None
        return anthropic_chat(
            config.model,
            endpoint,
            key,
            transport,
            max_output_tokens,
            config.timeout_seconds,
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
            cache=False,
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
            cache=False,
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
            cache=False,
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


def _wrapped_denial(error: BaseException) -> Exception | None:
    """A guarded-transport refusal that an SDK wrapped as a connection failure.

    The wrapper holds the request, so the caller gets a fresh framework error,
    raised outside the handler so that it has no context.
    """
    seen: set[int] = set()
    cause = error.__cause__ or error.__context__
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, PolicyDenied):
            return PolicyDenied(cause.denial)
        if isinstance(cause, LimitReached):
            return LimitReached(*cause.args)
        cause = cause.__cause__ or cause.__context__
    return None


# The OpenAI SDK reports a cut-off or filtered structured reply with the raw
# response attached; it is invalid output like any other decoding failure.
_SDK_DECODING_ERRORS = {
    ("openai", "LengthFinishReasonError"),
    ("openai", "ContentFilterFinishReasonError"),
}


def _decoding_failure(error: Exception) -> bool:
    if isinstance(error, (ModelRefusalError, ValueError)):
        return True
    return any(
        (kind.__module__.partition(".")[0], kind.__name__) in _SDK_DECODING_ERRORS
        for kind in type(error).__mro__
    )


class _RetryableCall(RuntimeError):
    pass


def _retry_delay(error: Exception, attempt: int) -> float | None:
    if isinstance(error, ModelError) and not error.is_retryable:
        return None
    # LangChain's typed provider errors say themselves whether a retry may work.
    typed = isinstance(error, ModelError)
    statuses = (httpx.HTTPStatusError, httpx.TransportError, TimeoutError)
    sdk = typed or type(error).__module__.partition(".")[0] in _SDK_MODULES
    if not sdk and not isinstance(error, statuses):
        return None
    # Some wrappers keep the provider response only on the error they wrap.
    response = getattr(error, "response", None) or getattr(
        error.__cause__, "response", None
    )
    status = getattr(error, "status_code", getattr(error, "code", None))
    if status is None:
        status = getattr(response, "status_code", None)
    if (
        not typed
        and status not in _RETRY_STATUS
        and not (
            isinstance(error, (httpx.TransportError, TimeoutError))
            or sdk
            and isinstance(error.__cause__, (httpx.TransportError, TimeoutError))
        )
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


def _messages(payload) -> list[BaseMessage]:
    if isinstance(payload, str):
        payload = [("user", payload)]
    elif isinstance(payload, PromptValue):
        payload = payload.to_messages()
    return convert_to_messages(payload)


_INLINE_IMAGE = re.compile(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/]*={0,2}")
_TEXT_KEYS = frozenset({"type", "text", "id", "index", "annotations", "extras"})
_IMAGE_KEYS = frozenset({"type", "source_type", "base64", "data", "mime_type"})


def _inline_image(url: object, detail: object = None) -> dict[str, Any] | None:
    if not isinstance(url, str) or not _INLINE_IMAGE.fullmatch(url):
        return None
    image = {"url": url}
    if detail is not None:
        if detail not in ("auto", "low", "high"):
            return None
        image["detail"] = detail
    return {"type": "image_url", "image_url": image}


def _canonical_block(block: object) -> str | dict[str, Any] | None:
    """Text, or one inline image, rebuilt from its allowed fields; else None.

    A block with competing or unknown fields is refused: providers read
    fields that a check of selected keys would miss.
    """
    if isinstance(block, str):
        return block
    if not isinstance(block, Mapping):
        return None
    kind, keys = block.get("type"), block.keys()
    if kind == "text" and keys <= _TEXT_KEYS and isinstance(block.get("text"), str):
        return {"type": "text", "text": block["text"]}
    if kind == "image_url" and keys == {"type", "image_url"}:
        image = block["image_url"]
        if isinstance(image, Mapping) and image.keys() <= {"url", "detail"}:
            return _inline_image(image.get("url"), image.get("detail"))
        return _inline_image(image)
    if kind == "image" and keys <= _IMAGE_KEYS:
        data = [block[key] for key in ("base64", "data") if key in block]
        mime = block.get("mime_type")
        if block.get("source_type", "base64") == "base64" and len(data) == 1:
            return _inline_image(f"data:{mime};base64,{data[0]}")
    return None


def _canonical(messages: list[BaseMessage], service: str) -> list[BaseMessage]:
    """The messages a call sends: allowed fields only, media inline.

    Message-level metadata is dropped; a message-level media reference is refused.
    """
    sent = []
    for message in messages:
        content = message.content
        if isinstance(content, list):
            blocks = [_canonical_block(block) for block in content]
            if None in blocks:
                raise PolicyDenied(Denied(service, "external_media"))
            content = [block for block in blocks if block is not None]
        if "audio" in message.additional_kwargs:
            raise PolicyDenied(Denied(service, "external_media"))
        sent.append(
            message.model_copy(
                update={
                    "content": content,
                    "additional_kwargs": {},
                    "response_metadata": {},
                }
            )
        )
    return sent


# Input tokens a provider adds that the request body does not carry: its chat
# template and, with tools, its own system prompt. The largest published one is
# Anthropic's tool use system prompt, 804 tokens (Claude Opus 4.7, forced tool).
_FRAMING_TOKENS = 1024
_FRAMING_TOKENS_PER_MESSAGE = 16


class _Bounds(NamedTuple):
    """What one capped call may send and what its reservation covers.

    Each billed token of the body covers at least one of its bytes, as a token
    of a byte-level or byte-fallback vocabulary does, and JSON escaping only
    adds bytes. So a body within `request_bytes` bills at most `input_tokens`
    of input, framing included.
    """

    request_bytes: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


def _request_bytes(
    messages: list[BaseMessage], schema: type[BaseModel] | None
) -> int | None:
    if any(not isinstance(message.content, str) for message in messages):
        return None
    try:
        request: dict[str, object] = {"messages": messages_to_dict(messages)}
        if schema is not None:
            request["response_format"] = schema.model_json_schema()
            request["tools"] = [convert_to_openai_tool(schema)]
        # Allow for the adapter's envelope; the transport checks the exact body.
        return json_utf8_length(request) + 512
    except (TypeError, ValueError):
        return None


_SEALED: ContextVar[bool] = ContextVar("quest_framework_sealed_call", default=False)


class _SealedRecords(logging.Filter):
    """Drop library records written while a framework call holds content."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not _SEALED.get()


# Library loggers that write content during a call: the tools parser logs the
# model's text at max_tokens, and the Anthropic SDK logs request options and
# an unparsable reply at DEBUG.
for _logger in (
    "langchain_core.output_parsers.openai_tools",
    "anthropic._base_client",
    "anthropic._response",
):
    logging.getLogger(_logger).addFilter(_SealedRecords())


def _ignore(*args: Any, **kwargs: Any) -> None:
    return None


class _Inert(BaseCallbackHandler):
    """Fills a slot LangChain would otherwise fill with a handler; observes nothing.

    LangChain adds its debug printer and each environment-enabled configure
    hook only when no handler of that class is present yet.
    """

    raise_error = False
    run_inline = True
    ignore_llm = ignore_chain = ignore_agent = ignore_retriever = True
    ignore_retry = ignore_chat_model = ignore_custom_event = True

    def __init__(self) -> None:
        """The occupied class's own constructor never runs."""


for _event in dir(AsyncCallbackHandler):
    if _event.startswith("on_"):
        setattr(_Inert, _event, _ignore)


def _occupant(kind: type[BaseCallbackHandler]) -> BaseCallbackHandler:
    return type(f"_Inert{kind.__name__}", (_Inert, kind), {})()


def _inner_config(usage: BaseCallbackHandler | None) -> RunnableConfig:
    """The only callbacks a framework model call runs: the meter, no host handler."""
    handlers = [_occupant(ConsoleCallbackHandler)]
    handlers += [
        _occupant(kind)
        for _, _, kind, variable in _configure_hooks
        if kind is not None and variable is not None and env_var_is_set(variable)
    ]
    if usage is not None:
        handlers.append(usage)
    return {"callbacks": handlers}


def _sealed_context() -> Context:
    """A context without host tracers, run collectors or parent runs.

    Runnables that `prepare` invokes inherit the sealed callbacks from it.
    """
    context = Context()
    context.run(_SEALED.set, True)
    context.run(var_child_runnable_config.set, _inner_config(None))
    return context


def _uncached(model: BaseChatModel) -> BaseChatModel:
    """No cache and no callbacks bound to the model itself."""
    return model.model_copy(update={"cache": False, "callbacks": None})


def _decoded(result: object, schema: type[BaseModel]) -> BaseModel:
    """The parsed answer, or a content-free failure without the parser's error."""
    parsed = None
    if isinstance(result, Mapping) and result.get("parsing_error") is None:
        try:
            parsed = schema.model_validate(result.get("parsed"))
        except ValidationError:
            parsed = None
    if parsed is None:
        raise ModelOutputInvalid()
    return parsed


class _SealedCall(Runnable[Any, Any]):
    """Try each model in order, `attempts` times, while sends fail in transit.

    It starts no callback with the input: the host's tracers, debug printer,
    run collectors and cache never see the customer content. Only the usage
    meter observes the call.
    """

    def __init__(
        self,
        router: "ModelRouter",
        purpose: str,
        data_class: str,
        schema: type[BaseModel] | None,
        prepare: Callable[[Any], Any] | None = None,
    ):
        selection = router.purposes[purpose]
        self.router = router
        self.purpose = purpose
        self.data_class = data_class
        self.schema = schema
        self.prepare = prepare
        self.names = [
            name
            for name in (selection.primary, *selection.fallbacks)
            for _ in range(selection.attempts)
        ]

    def _payload(self, payload):
        return payload if self.prepare is None else self.prepare(payload)

    def _delay(self, error: Exception, attempt: int) -> float | None:
        if attempt == len(self.names) - 1:
            return None
        return _retry_delay(error, attempt)

    def _invoke_once(self, name: str, payload):
        assert self.schema is not None
        with self.router._chat(
            name, self.data_class, self.purpose, payload, self.schema
        ) as (model, usage, messages):
            # Binding errors are configuration errors, not output: keep them out.
            structured = model.with_structured_output(self.schema, include_raw=True)
            refused = False
            try:
                result = structured.invoke(messages, _inner_config(usage))
            except Exception as error:
                if not _decoding_failure(error):
                    raise
                # SDK decoding errors can carry the response; keep only the fact.
                refused = True
            if refused:
                raise ModelOutputInvalid()
            return _decoded(result, self.schema)

    async def _ainvoke_once(self, name: str, payload):
        assert self.schema is not None
        async with self.router._achat(
            name, self.data_class, self.purpose, payload, self.schema
        ) as (model, usage, messages):
            # Binding errors are configuration errors, not output: keep them out.
            structured = model.with_structured_output(self.schema, include_raw=True)
            refused = False
            try:
                result = await structured.ainvoke(messages, _inner_config(usage))
            except Exception as error:
                if not _decoding_failure(error):
                    raise
                refused = True
            if refused:
                raise ModelOutputInvalid()
            return _decoded(result, self.schema)

    def _invoke(self, payload):
        with tracing_context(enabled=False):
            payload = _messages(self._payload(payload))
            for attempt, name in enumerate(self.names):
                try:
                    return self._invoke_once(name, payload)
                except Exception as error:
                    denial = _wrapped_denial(error)
                    delay = self._delay(error, attempt)
                    if delay is None and denial is None:
                        raise
                if denial is not None:
                    raise denial
                if delay is not None:
                    time.sleep(delay)
        raise AssertionError("unreachable")

    async def _ainvoke(self, payload):
        with tracing_context(enabled=False):
            payload = _messages(self._payload(payload))
            for attempt, name in enumerate(self.names):
                try:
                    return await self._ainvoke_once(name, payload)
                except Exception as error:
                    denial = _wrapped_denial(error)
                    delay = self._delay(error, attempt)
                    if delay is None and denial is None:
                        raise
                if denial is not None:
                    raise denial
                if delay is not None:
                    await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    def _stream(self, payload) -> Generator[Any, None, None]:
        with tracing_context(enabled=False):
            payload = _messages(self._payload(payload))
            for attempt, name in enumerate(self.names):
                started = False
                try:
                    with self.router._chat(
                        name, self.data_class, self.purpose, payload
                    ) as (model, usage, messages):
                        for chunk in model.stream(messages, _inner_config(usage)):
                            started = True
                            yield chunk
                    return
                except Exception as error:
                    denial = None if started else _wrapped_denial(error)
                    delay = None if started else self._delay(error, attempt)
                    if delay is None and denial is None:
                        raise
                if denial is not None:
                    raise denial
                if delay is not None:
                    time.sleep(delay)

    async def _astream(self, payload) -> AsyncGenerator[Any, None]:
        with tracing_context(enabled=False):
            payload = _messages(self._payload(payload))
            for attempt, name in enumerate(self.names):
                started = False
                try:
                    async with self.router._achat(
                        name, self.data_class, self.purpose, payload
                    ) as (model, usage, messages):
                        async for chunk in model.astream(
                            messages, _inner_config(usage)
                        ):
                            started = True
                            yield chunk
                    return
                except Exception as error:
                    denial = None if started else _wrapped_denial(error)
                    delay = None if started else self._delay(error, attempt)
                    if delay is None and denial is None:
                        raise
                if denial is not None:
                    raise denial
                if delay is not None:
                    await asyncio.sleep(delay)

    def invoke(self, input, config: RunnableConfig | None = None, **kwargs):
        if self.schema is None:
            return _join(list(self.stream(input, config)))
        return _sealed_context().run(self._invoke, input)

    async def ainvoke(self, input, config: RunnableConfig | None = None, **kwargs):
        if self.schema is None:
            return _join([chunk async for chunk in self.astream(input, config)])
        return await asyncio.create_task(
            self._ainvoke(input), context=_sealed_context()
        )

    def stream(self, input, config: RunnableConfig | None = None, **kwargs):
        if self.schema is not None:
            # A structured answer is one validated value, never raw chunks.
            yield self.invoke(input, config)
            return
        context = _sealed_context()
        chunks = context.run(self._stream, input)
        try:
            while True:
                try:
                    chunk = context.run(next, chunks)
                except StopIteration:
                    return
                yield chunk
        finally:
            context.run(chunks.close)

    async def astream(self, input, config: RunnableConfig | None = None, **kwargs):
        if self.schema is not None:
            yield await self.ainvoke(input, config)
            return
        context = _sealed_context()
        chunks = self._astream(input)

        async def step():
            return await anext(chunks)

        try:
            while True:
                try:
                    chunk = await asyncio.create_task(step(), context=context)
                except StopAsyncIteration:
                    return
                yield chunk
        finally:
            await asyncio.create_task(chunks.aclose(), context=context)


def _join(chunks: list[Any]):
    if not chunks:
        raise ModelOutputInvalid()
    message = chunks[0]
    for chunk in chunks[1:]:
        message = message + chunk
    return message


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
        output_limit: int | None,
        usage: CallUsage | None,
    ) -> tuple[httpx.Client, httpx.AsyncClient, _ModelTransport]:
        transport = _ModelTransport(
            GuardedTransport(self.policy, config.service, data_class),
            GuardedAsyncTransport(self.policy, config.service, data_class),
            input_bound,
            output_limit,
            usage,
            provider=config.provider,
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
        self,
        name: str,
        config: ModelRoute,
        messages: list[BaseMessage],
        schema: type[BaseModel] | None,
    ) -> _Bounds:
        if self.meter is None or self.meter.limit_paise is None or name in self.replay:
            return _Bounds()
        if config.provider not in {
            "openai",
            "vercel",
            "anthropic",
            "google_genai",
            "cloudflare",
        }:
            return _Bounds()
        price = self.meter.prices.get(config.service)
        if price is None:
            return _Bounds()
        body = (
            _request_bytes(messages, schema) if price.input_paise_per_thousand else None
        )
        inputs = (
            None
            if body is None
            else body + _FRAMING_TOKENS + _FRAMING_TOKENS_PER_MESSAGE * len(messages)
        )
        if not price.output_paise_per_thousand:
            return _Bounds(body, inputs)
        remaining = (
            price.upper_paise * 1000 - (inputs or 0) * price.input_paise_per_thousand
        )
        outputs = remaining // price.output_paise_per_thousand
        return _Bounds(body, inputs, outputs if outputs > 0 else None)

    def _admit(
        self, name: str, data_class: str, payload, schema
    ) -> tuple[ModelRoute, str, _Bounds, list[BaseMessage]]:
        """Authorize the route and fix the messages it sends before any reservation."""
        config, endpoint = self._authorized(name, data_class)
        messages = _canonical(_messages(payload), config.service)
        return config, endpoint, self._bounds(name, config, messages, schema), messages

    @contextmanager
    def _chat(self, name: str, data_class: str, purpose: str, payload, schema=None):
        config, endpoint, bounds, messages = self._admit(
            name, data_class, payload, schema
        )
        limit = bounds.output_tokens
        scope = (
            self.meter.measure(
                purpose,
                config.service,
                max_input_tokens=bounds.input_tokens,
                max_output_tokens=limit,
            )
            if self.meter
            else nullcontext()
        )
        with scope as usage:
            if name in self.replay:
                yield _uncached(self.replay[name]()), usage, messages
                return
            sync, async_, transport = self._clients(
                config, endpoint, data_class, bounds.request_bytes, limit, usage
            )
            with sync:
                yield (
                    _provider_chat(config, endpoint, sync, async_, transport, limit),
                    usage,
                    messages,
                )

    @asynccontextmanager
    async def _achat(
        self, name: str, data_class: str, purpose: str, payload, schema=None
    ):
        config, endpoint, bounds, messages = self._admit(
            name, data_class, payload, schema
        )
        limit = bounds.output_tokens
        scope = (
            self.meter.ameasure(
                purpose,
                config.service,
                max_input_tokens=bounds.input_tokens,
                max_output_tokens=limit,
            )
            if self.meter
            else nullcontext()
        )
        async with scope as usage:
            if name in self.replay:
                yield _uncached(self.replay[name]()), usage, messages
                return
            sync, async_, transport = self._clients(
                config, endpoint, data_class, bounds.request_bytes, limit, usage
            )
            with sync:
                async with async_:
                    yield (
                        _provider_chat(
                            config, endpoint, sync, async_, transport, limit
                        ),
                        usage,
                        messages,
                    )

    def structured(
        self, purpose: str, data_class: str, schema: type[BaseModel]
    ) -> Runnable:
        """A sealed call that returns `schema`, or raises `ModelOutputInvalid`."""
        return _SealedCall(self, purpose, data_class, schema)

    def chat_model(
        self,
        purpose: str,
        data_class: str,
        *,
        prepare: Callable[[Any], Any] | None = None,
    ) -> Runnable:
        """Bind a sealed stream to a configured model for a live conversation.

        `prepare` turns the input into messages inside the sealed call, so no
        outer runnable sees the customer text.
        """
        return _SealedCall(self, purpose, data_class, None, prepare)
