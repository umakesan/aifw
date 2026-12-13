"""Adapters for local Docling and the Datalab Convert reading service."""

from collections.abc import Iterator
from contextlib import nullcontext
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from typing import Any, cast
from urllib.parse import urljoin

import httpx
from pydantic import SecretStr, ValidationError

from aifw.core.contracts import Box, ImageRegion, PageQuote, Proof
from aifw.core.usage import CallUsage, UsageMeter, send_recorded
from aifw.documents.extraction import SourceRef
from aifw.policy import Denied, GuardedTransport, Policy, PolicyDenied


class ReaderError(ValueError):
    """Reader failure without captured source content.

    `transient` is True when the same read may succeed later: a broken
    connection, a timeout, a rate limit or a server error.
    """

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}


def _transient(error: Exception) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in _TRANSIENT_STATUS
    return isinstance(error, httpx.TransportError)


class _RecordedTransport(httpx.BaseTransport):
    """Record each Datalab send on the call's usage handler."""

    def __init__(self, inner: httpx.BaseTransport, usage: CallUsage | None):
        self.inner = inner
        self.usage = usage

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return send_recorded(self.usage, lambda: self.inner.handle_request(request))

    def close(self) -> None:
        self.inner.close()


def _located(
    source: SourceRef,
    page: int,
    text: str,
    bbox: tuple[float, float, float, float] | None = None,
    page_bbox: tuple[float, float, float, float] | None = None,
) -> Proof | None:
    if not text.strip():
        return None
    if not source.media_type.startswith("image/"):
        return PageQuote(document_id=source.reference, page=page, quote=text)
    if bbox is None or page_bbox is None:
        return None
    left, top, right, bottom = bbox
    origin_x, origin_y, page_right, page_bottom = page_bbox
    width, height = page_right - origin_x, page_bottom - origin_y
    if width <= 0 or height <= 0:
        return None
    try:
        return ImageRegion(
            asset_id=source.reference,
            page=page,
            box=Box(
                x=(left - origin_x) / width,
                y=(top - origin_y) / height,
                width=(right - left) / width,
                height=(bottom - top) / height,
            ),
            quote=text,
        )
    except ValidationError:
        return None


class DoclingReader:
    def __init__(self, converter: Any = None, *, artifacts_path: Path | None = None):
        self._converter = converter
        self._provided_converter = converter is not None
        self.artifacts_path = artifacts_path

    def _initialize(self):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import (
            DocumentConverter,
            ImageFormatOption,
            PdfFormatOption,
        )
        from docling.pipeline.native_pdf_pipeline import NativePdfPipeline

        if self.artifacts_path is None:
            return DocumentConverter(
                allowed_formats=[InputFormat.PDF],
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_cls=NativePdfPipeline)
                },
            )
        if not self.artifacts_path.is_dir():
            raise ReaderError("Docling model assets must be staged before conversion")
        options = PdfPipelineOptions(
            artifacts_path=self.artifacts_path, enable_remote_services=False
        )
        return DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.IMAGE],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=options),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
            },
        )

    def read(self, source: SourceRef) -> tuple[Proof, ...]:
        from docling.datamodel.base_models import DocumentStream

        if self._converter is None:
            self._converter = self._initialize()
        extension = {
            "application/pdf": "pdf",
            "image/png": "png",
            "image/jpeg": "jpg",
        }.get(source.media_type)
        if extension is None:
            raise ReaderError("Unsupported document type")
        if (
            extension != "pdf"
            and self.artifacts_path is None
            and not self._provided_converter
        ):
            raise ReaderError("Stage local Docling models before reading a photo")
        try:
            result = self._converter.convert(
                DocumentStream(
                    name=f"input.{extension}", stream=BytesIO(source.payload)
                )
            )
            document = result.document
            output = []
            for item, _ in document.iterate_items():
                text = getattr(item, "text", None)
                if not isinstance(text, str):
                    continue
                for position in getattr(item, "prov", ()):
                    page = document.pages[position.page_no]
                    box = position.bbox.to_top_left_origin(page.size.height)
                    found = _located(
                        source,
                        position.page_no,
                        text,
                        (box.l, box.t, box.r, box.b),
                        (0, 0, page.size.width, page.size.height),
                    )
                    if found is not None:
                        output.append(found)
            return tuple(output)
        except (AttributeError, KeyError, TypeError, RuntimeError, ValueError):
            raise ReaderError("Docling could not read the source") from None


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.parts.append(data.strip())


def _text(block: dict[str, Any]) -> str:
    if isinstance(raw := block.get("text"), str):
        return raw
    if isinstance(raw := block.get("html"), str):
        parser = _Text()
        parser.feed(raw)
        return " ".join(parser.parts)
    return ""


def _box(value: Any) -> tuple[float, float, float, float] | None:
    if (
        not isinstance(value, list)
        or len(value) != 4
        or not all(type(item) in {float, int} for item in value)
    ):
        return None
    return cast(tuple[float, float, float, float], tuple(value))


def _blocks(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    children = node.get("children")
    if not children:
        yield node
    elif isinstance(children, list):
        for item in children:
            if isinstance(item, dict):
                yield from _blocks(item)


def datalab_locations(source: SourceRef, response: dict[str, Any]) -> tuple[Proof, ...]:
    if (
        response.get("success") is False
        or response.get("status", "complete") != "complete"
    ):
        raise ReaderError("Datalab could not read the source")
    root = response.get("json")
    if not isinstance(root, dict) or not isinstance(
        pages := root.get("children"), list
    ):
        raise ReaderError("Datalab response is missing structured pages")
    locations = []
    for page_number, page in enumerate(pages, 1):
        if not isinstance(page, dict):
            raise ReaderError("Datalab response has an invalid page")
        page_box = _box(page.get("bbox"))
        for block in _blocks(page):
            proof = _located(
                source, page_number, _text(block), _box(block.get("bbox")), page_box
            )
            if proof is not None:
                locations.append(proof)
    return tuple(locations)


class DatalabReader:
    def __init__(
        self,
        policy: Policy,
        service: str = "datalab",
        *,
        api_key: SecretStr | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 30,
        poll_seconds: float = 0.5,
        meter: UsageMeter | None = None,
    ):
        if timeout_seconds <= 0 or poll_seconds < 0:
            raise ValueError("Datalab deadline must be positive")
        self.policy = policy
        self.service = service
        self.api_key = api_key
        self.transport = transport
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds
        self.meter = meter

    def read(self, source: SourceRef) -> tuple[Proof, ...]:
        route = self.policy.routes.get(self.service)
        if route is None:
            raise PolicyDenied(Denied(self.service, "unknown_service"))
        self.policy.authorize(self.service, source.data_class, route.endpoint)
        deadline = monotonic() + self.timeout_seconds
        headers = (
            {"X-API-Key": self.api_key.get_secret_value()}
            if self.api_key is not None
            else {}
        )
        if not headers and self.transport is None:
            raise ReaderError("A configured Datalab key is required")
        file_name = (
            "input.pdf" if source.media_type == "application/pdf" else "input.png"
        )
        accepted = False
        metered = (
            nullcontext()
            if self.meter is None
            else self.meter.measure("documents.read", self.service)
        )
        try:
            with (
                metered as usage,
                httpx.Client(
                    transport=_RecordedTransport(
                        GuardedTransport(
                            self.policy, self.service, source.data_class, self.transport
                        ),
                        usage,
                    ),
                    trust_env=False,
                    follow_redirects=False,
                    timeout=self.timeout_seconds,
                    headers=headers,
                ) as client,
            ):
                response = client.post(
                    route.endpoint.rstrip("/") + "/convert",
                    files={"file": (file_name, source.payload, source.media_type)},
                    data={"output_format": "json"},
                )
                response.raise_for_status()
                result = response.json()
                if (
                    not isinstance(result, dict)
                    or result.get("success") is False
                    or result.get("status") in {"failed", "error"}
                ):
                    raise ReaderError("Invalid Datalab response")
                if "json" not in result:
                    poll = result.get("request_check_url")
                    if not isinstance(poll, str):
                        raise ReaderError("Datalab did not return a status link")
                    url = urljoin(route.endpoint.rstrip("/") + "/", poll)
                    accepted = True
                    while monotonic() < deadline:
                        try:
                            response = client.get(
                                url, timeout=max(0.001, deadline - monotonic())
                            )
                            response.raise_for_status()
                        except httpx.HTTPError as error:
                            # A status check may be repeated; the conversion
                            # itself is never sent again.
                            if not _transient(error):
                                raise
                            sleep(
                                min(self.poll_seconds, max(0, deadline - monotonic()))
                            )
                            continue
                        result = response.json()
                        if result.get("status") == "complete":
                            break
                        if (
                            result.get("status") != "processing"
                            or result.get("success") is False
                        ):
                            raise ReaderError("Datalab could not read the source")
                        sleep(min(self.poll_seconds, max(0, deadline - monotonic())))
                    else:
                        raise ReaderError("Datalab reading deadline exceeded")
                return datalab_locations(source, result)
        except (httpx.HTTPError, TypeError, AttributeError, ValueError) as error:
            if isinstance(error, ReaderError):
                raise
            # After Datalab accepted the file, a rerun would convert and bill
            # it again, so only a failure before acceptance is transient.
            transient = _transient(error) and not accepted
        raise ReaderError("Datalab could not read the source", transient=transient)
