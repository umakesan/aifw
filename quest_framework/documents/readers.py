"""Adapters for local Docling and the Datalab Convert reading service."""

import json
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Protocol, cast
from urllib.parse import urljoin

import httpx
from pydantic import SecretStr, ValidationError

from quest_framework.core.contracts import Box, ImageRegion, PageQuote, Proof
from quest_framework.core.usage import CallUsage, UsageMeter, send_recorded
from quest_framework.documents.extraction import SourceRef
from quest_framework.policy import Denied, GuardedTransport, Policy, PolicyDenied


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


@dataclass(frozen=True)
class Conversion:
    """A claim on one source's Datalab conversion.

    `new` is True when this claim created the record, so the caller submits.
    `link` is Datalab's status link once the submission was accepted.
    """

    new: bool
    link: str | None


class Conversions(Protocol):
    """Product-owned record of Datalab submissions, keyed by `conversion_key`.

    It holds no customer content, only the key and Datalab's status link, and
    it outlives the process, so a rerun polls an accepted conversion instead of
    submitting and paying for it again. `begin_conversion` must be atomic per key.
    """

    def begin_conversion(self, key: str) -> Conversion: ...

    def record_conversion(self, key: str, link: str) -> None: ...

    def forget_conversion(self, key: str) -> None:
        """Forget the key, so the next read submits the source again."""


def conversion_key(source: SourceRef) -> str:
    """The digest of what binds a conversion to its source."""
    binding = [
        source.reference,
        source.media_type,
        source.data_class,
        sha256(source.payload).hexdigest(),
    ]
    return sha256(json.dumps(binding).encode()).hexdigest()


def _not_created(error: Exception) -> bool:
    """A submission that certainly created no conversion."""
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return 400 <= status < 500 and status != 408
    return isinstance(
        error, (httpx.ConnectError, httpx.ConnectTimeout, PermissionError)
    )


class _Unknown(Exception):
    """The submission may have been accepted; its outcome is unknown."""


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


def _lines(
    result: Any, page_no: int, height: float, area: Any
) -> list[tuple[str, Any]]:
    """The text lines Docling read inside `area` on a page, top to bottom.

    Docling's layout model can join lines printed one under another into one
    item whose area covers them all; the lines its OCR read keep their own.
    """
    lines: dict[tuple[str, float, float, float, float], tuple[str, Any]] = {}
    for page in getattr(result, "pages", None) or ():
        layout = getattr(getattr(page, "predictions", None), "layout", None)
        if getattr(page, "page_no", None) != page_no or layout is None:
            continue
        for cluster in layout.clusters:
            for cell in cluster.cells:
                box = cell.rect.to_bounding_box().to_top_left_origin(height)
                across, down = (box.l + box.r) / 2, (box.t + box.b) / 2
                if (
                    cell.text.strip()
                    and area.l <= across <= area.r
                    and area.t <= down <= area.b
                ):
                    lines[(cell.text, box.l, box.t, box.r, box.b)] = (cell.text, box)
    return sorted(lines.values(), key=lambda line: (line[1].t, line[1].l))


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
                    parts = [(text, box)]
                    if extension != "pdf":
                        lines = _lines(result, position.page_no, page.size.height, box)
                        # Each line comes first with its own area; the joined
                        # item stays for a value that runs across its lines.
                        if len(lines) > 1:
                            parts = [*lines, (text, box)]
                    for words, area in parts:
                        found = _located(
                            source,
                            position.page_no,
                            words,
                            (area.l, area.t, area.r, area.b),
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
        conversions: Conversions | None = None,
    ):
        """`conversions` records each submission, so that a rerun polls an
        accepted conversion and never submits it again. Without it, a failure
        after Datalab accepted the file is not transient."""
        if timeout_seconds <= 0 or poll_seconds < 0:
            raise ValueError("Datalab deadline must be positive")
        self.policy = policy
        self.service = service
        self.api_key = api_key
        self.transport = transport
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds
        self.meter = meter
        self.conversions = conversions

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
        key = conversion_key(source)
        link: str | None = None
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
                # Claimed only once the spending cap has reserved the call, so
                # a refusal leaves no claim behind.
                if self.conversions is not None:
                    claim = self.conversions.begin_conversion(key)
                    if not claim.new and claim.link is None:
                        # An earlier submission may have been accepted.
                        raise _Unknown()
                    link = claim.link
                    accepted = link is not None
                result: Any = None
                inline = False
                if link is None:
                    result = self._submit(
                        client, route.endpoint, source, file_name, key
                    )
                    if "json" not in result:
                        poll = result.get("request_check_url")
                        if not isinstance(poll, str):
                            raise _Unknown()
                        link = urljoin(route.endpoint.rstrip("/") + "/", poll)
                        accepted = True
                        if self.conversions is not None:
                            self.conversions.record_conversion(key, link)
                    else:
                        inline = True
                if link is not None:
                    result = self._poll(client, link, deadline)
                locations = datalab_locations(source, result)
                if inline and self.conversions is not None:
                    # Finished inline and read: no conversion is left to poll.
                    self.conversions.forget_conversion(key)
                return locations
        except _Unknown:
            raise ReaderError("Datalab conversion outcome unknown") from None
        except (httpx.HTTPError, TypeError, AttributeError, ValueError) as error:
            if isinstance(error, ReaderError):
                raise
            # After Datalab accepted the file, a rerun without a stored link
            # would convert and bill it again; with one, it polls that link.
            transient = _transient(error) and (
                not accepted or self.conversions is not None
            )
        raise ReaderError("Datalab could not read the source", transient=transient)

    def _submit(
        self,
        client: httpx.Client,
        endpoint: str,
        source: SourceRef,
        file_name: str,
        key: str,
    ) -> dict[str, Any]:
        """Send the file once; release the claim only when nothing was created."""
        try:
            response = client.post(
                endpoint.rstrip("/") + "/convert",
                files={"file": (file_name, source.payload, source.media_type)},
                data={"output_format": "json"},
            )
            response.raise_for_status()
        except Exception as error:
            if not _not_created(error):
                if self.conversions is not None:
                    raise _Unknown() from None
                raise
            if self.conversions is not None:
                self.conversions.forget_conversion(key)
            raise
        try:
            result = response.json()
        except ValueError:
            raise _Unknown() from None
        if not isinstance(result, dict):
            raise _Unknown()
        if result.get("success") is False or result.get("status") in {
            "failed",
            "error",
        }:
            if self.conversions is not None:
                self.conversions.forget_conversion(key)
            raise ReaderError("Invalid Datalab response")
        return result

    def _poll(self, client: httpx.Client, link: str, deadline: float) -> Any:
        while monotonic() < deadline:
            try:
                response = client.get(link, timeout=max(0.001, deadline - monotonic()))
                response.raise_for_status()
            except httpx.HTTPError as error:
                # A status check may be repeated; the conversion itself is
                # never sent again.
                if not _transient(error):
                    raise
                sleep(min(self.poll_seconds, max(0, deadline - monotonic())))
                continue
            result = response.json()
            if result.get("status") == "complete":
                return result
            if result.get("status") != "processing" or result.get("success") is False:
                raise ReaderError("Datalab could not read the source")
            sleep(min(self.poll_seconds, max(0, deadline - monotonic())))
        raise httpx.ReadTimeout("Datalab reading deadline exceeded")
