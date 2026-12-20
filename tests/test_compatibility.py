"""The approved 0.2.x migration keeps the old import modules identical."""

import importlib
import subprocess
import sys
import unittest
import warnings
from importlib.util import find_spec


class CompatibilityTest(unittest.TestCase):
    def check_alias(self, old, new, children):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", DeprecationWarning)
            legacy = importlib.import_module(old)
            self.assertIs(legacy, importlib.import_module(new))
            for child in children:
                module = importlib.import_module(f"{old}.{child}")
                self.assertIs(module, importlib.import_module(f"{new}.{child}"))
                self.assertEqual(module.__spec__.name, f"{new}.{child}")
            self.assertEqual(
                sum(issubclass(w.category, DeprecationWarning) for w in seen), 1
            )
            self.assertEqual(sys.modules[old].__name__, new)
        result = subprocess.run(
            [sys.executable, "-c", f"import {old}"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn(
            f"<string>:1: DeprecationWarning: {old} is deprecated; import {new} instead.",
            result.stderr,
        )

    def test_framework_alias(self):
        self.check_alias("aifw", "quest_framework", ("core", "extraction"))

    @unittest.skipUnless(
        find_spec("quest_framework_langgraph"), "Requires the LangGraph kit"
    )
    def test_kit_alias(self):
        self.check_alias("aifw_langgraph", "quest_framework_langgraph", ("store",))
