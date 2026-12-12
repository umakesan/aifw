"""Printed English and Tamil examples with a synthetic Datalab response."""

from io import BytesIO
from pathlib import Path

import httpx
from pydantic import BaseModel

from aifw.documents import DocumentType, SourceRef
from aifw.documents.extraction import Candidates
from aifw.documents.readers import DatalabReader
from aifw.policy import DataRule, Policy, Route
from examples.replay import replay_router
from examples.synthetic_pdf import synthetic_pdf

ENDPOINT = "https://synthetic-datalab.invalid/api/v1"


class Invoice(BaseModel):
    invoice_number: str
    total: int


def invoice_type() -> DocumentType[Invoice]:
    return DocumentType(
        "invoice", Invoice, "Read the printed invoice identifier and total."
    )


def invoice_pdf() -> SourceRef:
    return SourceRef(
        "synthetic-invoice-pdf",
        "application/pdf",
        "invoice",
        synthetic_pdf(("Invoice RS001", "Total 840")),
    )


def invoice_photo(language: str, *, obscured: bool = False) -> SourceRef:
    from PIL import Image, ImageDraw, ImageFont

    if language == "ta":
        labels = ("விலைப்பட்டியல்", "மொத்தம்")
        fonts = (
            Path("/System/Library/Fonts/Supplemental/Tamil MN.ttc"),
            Path("/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansTamil-Regular.ttf"),
        )
        font_path = next((path for path in fonts if path.is_file()), None)
        if font_path is None:
            raise FileNotFoundError(
                "A Tamil font is needed to draw the synthetic invoice"
            )
        font = ImageFont.truetype(str(font_path), 32)
    elif language == "en":
        labels = ("Invoice", "Total")
        font = ImageFont.load_default(size=32)
    else:
        raise ValueError("Invoice fixture supports English and Tamil")
    canvas = Image.new("RGB", (600, 320), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 50), f"{labels[0]} RS001", font=font, fill="black")
    draw.text(
        (40, 117),
        f"{labels[1]} 840" if not obscured else labels[1],
        font=font,
        fill="black",
    )
    if obscured:
        draw.rectangle((190, 117, 360, 155), fill="black")
    buffer = BytesIO()
    canvas.save(buffer, format="PNG")
    return SourceRef(
        f"synthetic-invoice-{language}", "image/png", "invoice", buffer.getvalue()
    )


def invoice_reader(language: str = "en", *, obscured: bool = False):
    labels = ("விலைப்பட்டியல்", "மொத்தம்") if language == "ta" else ("Invoice", "Total")
    blocks = [
        {"html": f"<p>{labels[0]} RS001</p>", "bbox": [40, 50, 490, 90]},
        {
            "html": f"<p>{labels[1]}{' 840' if not obscured else ''}</p>",
            "bbox": [40, 117, 370, 156],
        },
    ]
    sent: list[str] = []

    def mock(request: httpx.Request) -> httpx.Response:
        sent.append(request.method)
        if request.method == "POST":
            return httpx.Response(
                200, json={"request_check_url": ENDPOINT + "/convert/synthetic"}
            )
        return httpx.Response(
            200,
            json={
                "status": "complete",
                "json": {"children": [{"bbox": [0, 0, 600, 320], "children": blocks}]},
            },
        )

    return DatalabReader(
        Policy(
            {
                "datalab": Route(
                    service="datalab",
                    endpoint=ENDPOINT,
                    countries={"IN"},
                    keeps_data_days=0,
                )
            },
            {
                "invoice": DataRule(
                    services={"datalab"}, countries={"IN"}, max_keep_days=0
                )
            },
        ),
        transport=httpx.MockTransport(mock),
        poll_seconds=0,
    ), sent


def invoice_models(*, obscured: bool = False):
    fields = {
        "invoice_number": {"value": "RS001", "source_value": "RS001", "location": 0}
    }
    if not obscured:
        fields["total"] = {"value": "840", "source_value": "840", "location": 1}
    return replay_router(
        {
            purpose: (Candidates, {"fields": fields})
            for purpose in ("vision.extract", "documents.extract")
        }
    )
