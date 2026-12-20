import unittest
from dataclasses import FrozenInstanceError

from quest_framework import Evidence, ExtractedField, Extractor, FixtureExtractor


class FixtureExtractionTest(unittest.TestCase):
    def test_preserves_raw_value_and_source_on_replay(self):
        fields = {
            "amount": ExtractedField(
                value="₹1,00,000.00",
                evidence=Evidence("synthetic.txt", 2, "Total ₹1,00,000.00"),
            )
        }
        fixtures = {"synthetic.txt": fields}
        extractor: Extractor = FixtureExtractor(fixtures)
        fields.clear()
        fixtures.clear()

        draft = extractor.extract("synthetic.txt")
        amount = draft.pop("amount")
        self.assertEqual(amount.value, "₹1,00,000.00")
        self.assertEqual(amount.evidence.document_id, "synthetic.txt")
        self.assertEqual(amount.evidence.page, 2)
        self.assertEqual(amount.evidence.quote, "Total ₹1,00,000.00")
        self.assertEqual(extractor.extract("synthetic.txt"), {"amount": amount})
        with self.assertRaises(FrozenInstanceError):
            setattr(amount.evidence, "page", 1)

    def test_unknown_document_raises_key_error(self):
        with self.assertRaises(KeyError):
            FixtureExtractor({}).extract("missing.txt")

    def test_fixture_rejects_evidence_for_another_document(self):
        fields = {"amount": ExtractedField("5", Evidence("other.txt", 1, "Total 5"))}
        with self.assertRaises(ValueError):
            FixtureExtractor({"synthetic.txt": fields})

    def test_evidence_rejects_invalid_locators(self):
        for locator in [("", 1, "Quote"), ("doc", 0, "Quote"), ("doc", 1, " ")]:
            with self.subTest(locator=locator), self.assertRaises(ValueError):
                Evidence(*locator)


if __name__ == "__main__":
    unittest.main()
