"""Quick, source-located extraction from product-owned printed images."""

from collections.abc import Mapping
from io import BytesIO
from typing import Protocol, TypeVar

from pydantic import BaseModel

from quest_framework.core.contracts import ImageRegion, Scope
from quest_framework.core.models import ModelRouter
from quest_framework.documents import DocumentType, Draft, Reader, SourceRef, extract


class AssetStore(Protocol):
    def resolve(self, scope: Scope, asset_id: str) -> SourceRef:
        """Resolve an asset for the product and case or raise LookupError."""


class ScopedAssets:
    def __init__(self, assets: Mapping[tuple[str, str, str], SourceRef]):
        self._assets = dict(assets)

    def resolve(self, scope: Scope, asset_id: str) -> SourceRef:
        return self._assets[scope.product_id, scope.case_id, asset_id]


def clean_image(
    payload: bytes, *, max_bytes: int = 12_000_000, max_pixels: int = 24_000_000
) -> bytes:
    from PIL import Image, ImageOps

    if not payload or len(payload) > max_bytes:
        raise ValueError("Image exceeds the input size limit")
    try:
        with Image.open(
            BytesIO(payload), formats=("PNG", "JPEG", "WEBP", "TIFF")
        ) as image:
            if (
                image.width * image.height > max_pixels
                or getattr(image, "n_frames", 1) != 1
            ):
                raise ValueError("Image exceeds the pixel limit or has multiple frames")
            upright = ImageOps.exif_transpose(image).convert("RGB")
            clean = Image.frombytes("RGB", upright.size, upright.tobytes())
            output = BytesIO()
            clean.save(output, format="PNG")
            if output.tell() > max_bytes:
                raise ValueError("Decoded image exceeds the output size limit")
            return output.getvalue()
    except (Image.DecompressionBombError, OSError):
        raise ValueError("Image cannot be read safely") from None


F = TypeVar("F", bound=BaseModel)


def inspect(
    asset_id: str,
    scope: Scope,
    assets: AssetStore,
    doc_type: DocumentType[F],
    reader: Reader,
    models: ModelRouter,
) -> Draft[F]:
    source = assets.resolve(scope, asset_id)
    if source.reference != asset_id or not source.media_type.startswith("image/"):
        raise LookupError(asset_id)
    sanitized = SourceRef(
        asset_id, "image/png", source.data_class, clean_image(source.payload)
    )

    class Regions:
        def read(self, source: SourceRef) -> tuple[ImageRegion, ...]:
            return tuple(
                proof
                for proof in reader.read(source)
                if isinstance(proof, ImageRegion) and proof.asset_id == asset_id
            )

    return extract(sanitized, doc_type, Regions(), models, purpose="vision.extract")
