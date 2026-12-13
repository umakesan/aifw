"""Build the Anthropic chat model on the guarded transport, with complete usage."""

from typing import Any

from langchain_anthropic import ChatAnthropic
from pydantic import PrivateAttr, SecretStr

from aifw.core.httpx2_bridge import httpx2_clients

# message_delta counts are cumulative; the API omits those that did not change.
_INPUT_COUNTS = (
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


class _CumulativeUsage(ChatAnthropic):
    """Keep the message_start input counts that a message_delta omits, as the SDK's
    own stream accumulator does; the adapter would read each omitted count as 0."""

    _started: Any = PrivateAttr(default=None)

    def _make_message_chunk_from_anthropic_event(self, event, **kwargs):
        if event.type == "message_start":
            self._started = event.message.usage
        elif event.type == "message_delta" and self._started is not None:
            kept = {
                name: getattr(self._started, name)
                for name in _INPUT_COUNTS
                if getattr(event.usage, name) is None
                and getattr(self._started, name, None) is not None
            }
            if kept:
                event = event.model_copy(
                    update={"usage": event.usage.model_copy(update=kept)}
                )
        return super()._make_message_chunk_from_anthropic_event(event, **kwargs)


def anthropic_chat(
    model: str,
    endpoint: str,
    key: str,
    transport: Any,
    max_output_tokens: int | None,
    timeout: float,
) -> ChatAnthropic:
    sync, async_ = httpx2_clients(transport, endpoint, timeout)
    # mypy reads the pydantic aliases; the field names keep the SDK defaults.
    return _CumulativeUsage(  # type: ignore[call-arg]
        model=model,
        base_url=endpoint,
        api_key=SecretStr(key),
        max_tokens=max_output_tokens,
        max_retries=0,
        cache=False,
        http_client=sync,
        http_async_client=async_,
        timeout=timeout,
    )
