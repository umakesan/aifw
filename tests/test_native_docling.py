import importlib.util
import unittest

from examples.banking_statement import (
    STATEMENT_LINES,
    statement_models,
    statement_source,
    statement_type,
)
from quest_framework.documents import extract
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
