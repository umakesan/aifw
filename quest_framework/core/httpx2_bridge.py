"""Give SDKs built on `httpx2` the same guarded transport as every other provider.

The Anthropic SDK accepts only `httpx2` clients. Each request is copied into an
`httpx` request and sent through the model transport, so the policy gate, the
size and ceiling checks and usage recording keep one owner. The reply body is
passed back raw, so `httpx2` decodes it once.
"""

from typing import TYPE_CHECKING

import httpx
import httpx2

if TYPE_CHECKING:
    from quest_framework.core.models import _ModelTransport

_REPLY_EXTENSIONS = ("http_version", "reason_phrase")


def _outbound(request: httpx2.Request, body: bytes) -> httpx.Request:
    timeout = request.extensions.get("timeout")
    return httpx.Request(
        request.method,
        str(request.url),
        headers=request.headers.raw,
        content=body,
        extensions={"timeout": timeout} if timeout is not None else {},
    )


def _inbound(
    response: httpx.Response, stream: httpx2.SyncByteStream | httpx2.AsyncByteStream
) -> httpx2.Response:
    return httpx2.Response(
        response.status_code,
        headers=response.headers.raw,
        stream=stream,
        extensions={
            name: response.extensions[name]
            for name in _REPLY_EXTENSIONS
            if name in response.extensions
        },
    )


class _Body(httpx2.SyncByteStream):
    def __init__(self, response: httpx.Response):
        self.response = response

    def __iter__(self):
        assert isinstance(self.response.stream, httpx.SyncByteStream)
        yield from self.response.stream

    def close(self) -> None:
        self.response.close()


class _AsyncBody(httpx2.AsyncByteStream):
    def __init__(self, response: httpx.Response):
        self.response = response

    async def __aiter__(self):
        assert isinstance(self.response.stream, httpx.AsyncByteStream)
        async for chunk in self.response.stream:
            yield chunk

    async def aclose(self) -> None:
        await self.response.aclose()


class Httpx2Transport(httpx2.BaseTransport, httpx2.AsyncBaseTransport):
    def __init__(self, transport: "_ModelTransport"):
        self.transport = transport

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        response = self.transport.handle_request(_outbound(request, request.read()))
        return _inbound(response, _Body(response))

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        response = await self.transport.handle_async_request(
            _outbound(request, await request.aread())
        )
        return _inbound(response, _AsyncBody(response))

    def close(self) -> None:
        self.transport.close()

    async def aclose(self) -> None:
        await self.transport.aclose()


def httpx2_clients(
    transport: "_ModelTransport", endpoint: str, timeout: float
) -> tuple[httpx2.Client, httpx2.AsyncClient]:
    """Clients that only borrow `transport`: its httpx owner closes it."""
    bridge = Httpx2Transport(transport)
    return (
        httpx2.Client(
            base_url=endpoint,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            transport=bridge,
        ),
        httpx2.AsyncClient(
            base_url=endpoint,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            transport=bridge,
        ),
    )
