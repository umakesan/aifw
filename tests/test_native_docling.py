import importlib.util
import unittest
from types import SimpleNamespace

from examples.banking_statement import (
    STATEMENT_LINES,
    statement_models,
    statement_source,
    statement_type,
)
from quest_framework.documents import SourceRef, extract
from quest_framework.documents.readers import DoclingReader


@unittest.skipUnless(
    importlib.util.find_spec("docling"), "Requires the local Docling PDF backend"
)
class DoclingExampleTest(unittest.TestCase):
    def test_digital_statement_exacts_words_and_marks_review(self):
        source = statement_source()
        reader = DoclingReader()
        self.assertEqual([p.quote for p in reader.read(source)], list(STATEMENT_LINES))
        result = extract(source, statement_type(), reader, statement_models())
        self.assertEqual(result.fields["closing"].value, 105000)
        self.assertEqual(result.fields["closing"].proofs[0].page, 1)
        self.assertEqual(result.mark.status, "needs_check")

    def test_photo_lines_joined_by_layout_keep_their_own_areas(self):
        from docling_core.types.doc import BoundingBox, CoordOrigin
        from docling_core.types.doc.page import BoundingRectangle

        def line(text, left, top, right, bottom):
            box = BoundingBox(
                l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
            )
            return SimpleNamespace(
                text=text, rect=BoundingRectangle.from_bounding_box(box)
            )

        # Two lines printed one under the other on a 600 x 320 photo, which
        # the layout model returned as one heading covering both.
        lines = [
            line("Invoice RS001", 33, 49, 250, 90),
            line("Total 840", 35, 114, 182, 156),
        ]
        joined = BoundingBox(
            l=33, t=320 - 49, r=250, b=320 - 156, coord_origin=CoordOrigin.BOTTOMLEFT
        )
        item = SimpleNamespace(
            text="Invoice RS001 Total 840",
            prov=[SimpleNamespace(page_no=1, bbox=joined)],
        )
        size = SimpleNamespace(width=600.0, height=320.0)
        result = SimpleNamespace(
            document=SimpleNamespace(
                iterate_items=lambda: iter([(item, 0)]),
                pages={1: SimpleNamespace(size=size)},
            ),
            pages=[
                SimpleNamespace(
                    page_no=1,
                    predictions=SimpleNamespace(
                        layout=SimpleNamespace(
                            clusters=[SimpleNamespace(cells=list(reversed(lines)))]
                        )
                    ),
                )
            ],
        )
        converter = SimpleNamespace(convert=lambda stream: result)
        photo = SourceRef("synthetic-photo", "image/png", "invoice", b"made-up")

        regions = DoclingReader(converter).read(photo)

        self.assertEqual(
            [
                (
                    region.quote,
                    tuple(
                        round(value * scale)
                        for value, scale in zip(
                            (
                                region.box.x,
                                region.box.y,
                                region.box.width,
                                region.box.height,
                            ),
                            (600, 320, 600, 320),
                            strict=True,
                        )
                    ),
                )
                for region in regions
            ],
            [
                ("Invoice RS001", (33, 49, 217, 41)),
                ("Total 840", (35, 114, 147, 42)),
                ("Invoice RS001 Total 840", (33, 49, 217, 107)),
            ],
        )
