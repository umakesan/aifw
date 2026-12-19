"""Checks that use the real local Docling and multilingual E5 assets."""

import os
import unittest
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.replay import SETTINGS
from examples.shop_invoice import (
    invoice_models,
    invoice_photo,
    invoice_reader,
    invoice_type,
)
from examples.volunteer_guide import ENGLISH, TAMIL
from quest_framework.core.contracts import Scope
from quest_framework.core.settings import Installation, load_installation
from quest_framework.documents.readers import DoclingReader
from quest_framework.vision import ScopedAssets, clean_image, inspect

DOCLING_ASSETS = os.getenv("QUEST_DOCLING_ASSETS")
E5_ASSETS = os.getenv("QUEST_E5_MODEL_DIR")
E5_REVISION = os.getenv("QUEST_E5_REVISION")


def shop_invoice(reader: str) -> Installation:
    with TemporaryDirectory() as folder:
        path = Path(folder) / "shop_invoice.toml"
        path.write_text(
            f'reader = "{reader}"\n' + (SETTINGS / "replay.toml").read_text()
        )
        return load_installation(path, secrets={})


class StagedModelsTest(unittest.TestCase):
    @unittest.skipUnless(DOCLING_ASSETS, "Stage the Docling OCR and layout weights")
    def test_reader_setting_switches_on_the_same_printed_photo(self):
        from examples.replay import replay_router
        from quest_framework.documents import SourceRef
        from quest_framework.documents.extraction import Candidates

        photo = invoice_photo("en")
        scope = Scope(product_id="shop_invoice", case_id="synthetic-invoice-case")
        assets = ScopedAssets(
            {(scope.product_id, scope.case_id, photo.reference): photo}
        )
        owner = shop_invoice("datalab")
        datalab, _ = invoice_reader(installation=owner)
        docling = DoclingReader(artifacts_path=Path(DOCLING_ASSETS))
        readers = {"docling": docling, "datalab": datalab}
        first = inspect(
            photo.reference,
            scope,
            assets,
            invoice_type(),
            owner.reader(readers),
            invoice_models(),
        )
        safe_photo = SourceRef(
            photo.reference,
            photo.media_type,
            photo.data_class,
            clean_image(photo.payload),
        )
        locations = docling.read(safe_photo)
        fields = {}
        for name, expected in (("invoice_number", "RS001"), ("total", "840")):
            offset = next(
                (i for i, item in enumerate(locations) if expected in item.quote), None
            )
            self.assertIsNotNone(offset, [item.quote for item in locations])
            fields[name] = {
                "location": offset,
                "source_value": expected,
                "value": expected,
            }
        second = inspect(
            photo.reference,
            scope,
            assets,
            invoice_type(),
            shop_invoice("docling").reader(readers),
            replay_router({"vision.extract": (Candidates, {"fields": fields})}),
        )
        self.assertEqual(first.data, second.data)
        for draft in (first, second):
            self.assertIsNotNone(draft.fields["total"].proofs[0].box)

    @unittest.skipUnless(
        E5_ASSETS and E5_REVISION, "Stage the pinned multilingual E5 model"
    )
    def test_local_embeddings_rank_approved_guide_passages(self):
        from quest_framework.knowledge.embeddings import LocalE5Embeddings

        embeddings = LocalE5Embeddings(Path(E5_ASSETS), E5_REVISION)
        unrelated = "The canteen closes at three in the afternoon."
        passages = embeddings.embed_documents([ENGLISH, TAMIL, unrelated])
        for question, correct in (
            ("How do I add a case update?", 0),
            ("வழக்கில் புதுப்பிப்பை எப்படிச் சேர்ப்பது?", 1),
        ):
            query = embeddings.embed_query(question)
            self.assertEqual(len(query), 768)
            scores = [
                fsum(a * b for a, b in zip(query, vector, strict=True))
                for vector in passages
            ]
            self.assertGreater(scores[correct], scores[2])
