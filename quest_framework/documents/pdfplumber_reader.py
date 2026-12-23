"""Read ruled, text-layer PDF tables without a model or network call."""

import re
from io import BytesIO
from itertools import pairwise
from typing import Any

from quest_framework.core.contracts import PageQuote
from quest_framework.documents.extraction import SourceRef
from quest_framework.documents.readers import ReaderError


class PdfplumberReader:
    """Read table rows using product-supplied header words and row-start pattern.

    Passwords are passed to ``read`` for one operation and are not retained.
    The first column identifies a new row; other lines continue its cells.
    """

    def __init__(self, *, header_words: tuple[str, ...], row_start: str):
        if not header_words or any(not word.strip() for word in header_words):
            raise ValueError("At least one nonempty header word is required")
        self.header_words = tuple(word.casefold() for word in header_words)
        self.row_start = re.compile(row_start)

    def read(
        self, source: SourceRef, *, password: str | None = None
    ) -> tuple[PageQuote, ...]:
        if source.media_type != "application/pdf":
            raise ReaderError("Unsupported document type")
        import pdfplumber
        from pdfminer.pdfexceptions import PDFException
        from pdfplumber.utils.exceptions import PdfminerException

        locations: list[PageQuote] = []
        try:
            with pdfplumber.open(BytesIO(source.payload), password=password) as pdf:
                for number, page in enumerate(pdf.pages, 1):
                    if not page.chars:
                        raise ReaderError("cannot read: scanned page")
                    for quote in self._page(page):
                        locations.append(
                            PageQuote(
                                document_id=source.reference, page=number, quote=quote
                            )
                        )
        except ReaderError:
            raise
        except (
            PDFException,
            PdfminerException,
            OSError,
            ValueError,
            TypeError,
            EOFError,
        ):
            raise ReaderError("pdfplumber could not read the source") from None
        return tuple(locations)

    def _page(self, page: Any) -> list[str]:
        words = page.extract_words(
            keep_blank_chars=True, x_tolerance=1.5, y_tolerance=2
        )
        candidates = [
            w
            for w in words
            if any(h in w["text"].casefold() for h in self.header_words)
        ]
        headers = None
        for anchor in candidates:
            group = [c for c in candidates if abs(c["top"] - anchor["top"]) <= 3]
            if all(
                any(h in w["text"].casefold() for w in group) for h in self.header_words
            ):
                headers = [w for w in words if abs(w["top"] - anchor["top"]) <= 3]
                break
        if not headers:
            raise ReaderError("transaction table header not found")
        top = min(w["top"] for w in headers)
        header_bottom = max(w["bottom"] for w in headers)
        rules = [
            line
            for line in page.lines
            if abs(line["x0"] - line["x1"]) < 0.5
            and line["top"] <= top
            and line["bottom"] > header_bottom
        ]
        edges = sorted({round(line["x0"], 1) for line in rules})
        if len(edges) < 2:
            raise ReaderError("transaction table boundaries not found")
        bottom = min(line["bottom"] for line in rules)
        underline = min(
            (
                line
                for line in page.lines
                if abs(line["top"] - line["bottom"]) < 0.5
                and header_bottom <= line["top"] < bottom
                and round(line["x0"], 1) <= edges[0]
                and round(line["x1"], 1) >= edges[-1]
            ),
            key=lambda line: line["top"],
            default=None,
        )
        if underline is not None:
            # Widen an open side only when the header puts a column there, not
            # just because a horizontal rule extends past an existing border.
            left, right = underline["x0"], underline["x1"]
            heading_x = [(w["x0"] + w["x1"]) / 2 for w in headers]
            if any(left <= x < edges[0] for x in heading_x):
                edges.insert(0, left)
            if any(edges[-1] <= x < right for x in heading_x):
                edges.append(right)
        lines: list[list[Any]] = []
        for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
            if word["top"] <= header_bottom or word["bottom"] > bottom:
                continue
            if not lines or abs(word["top"] - lines[-1][0]["top"]) > 2:
                lines.append([])
            lines[-1].append(word)
        rows: list[list[str]] = []
        for line in lines:
            cells = ["" for _ in range(len(edges) - 1)]
            for word in sorted(line, key=lambda w: w["x0"]):
                midpoint = (word["x0"] + word["x1"]) / 2
                for index, (left, right) in enumerate(pairwise(edges)):
                    if left <= midpoint < right:
                        cells[index] += word["text"]
                        break
            if self.row_start.match(cells[0].strip()):
                rows.append(cells)
            elif rows:
                for index, cell in enumerate(cells):
                    rows[-1][index] += cell
        return [" ".join(cell for cell in row if cell) for row in rows]
