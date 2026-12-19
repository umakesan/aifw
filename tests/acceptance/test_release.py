"""Cross-part scenarios derive their evidence by running the synthetic journeys."""

import hashlib
import importlib
import io
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

from zero_egress import zero_egress

from examples.banking_statement import statement_source
from examples.shop_invoice import invoice_pdf, invoice_photo
from examples.synthetic_pdf import synthetic_pdf
from examples.volunteer_guide import ENGLISH, TAMIL
from quest_framework.documents import SourceRef

from . import records
from .support import ROOT, digest

MODULES = {
    "documents.Documents": "5.1 5.2 6.1 11.1 21.1 25.1 25.2",
    "access.Access": "9.1 10.1 12.2 18.1",
    "postgres.Postgres": "8.1 8.2 12.1 16.1 24.1",
    "voice.Voice": "7.1 13.1",
    "design.Design": "20.1 22.1 23.1",
}
IDS = {
    s: f"{__package__}.test_{key}.test_uat_{s.replace('.', '_')}"
    for key, scenarios in MODULES.items()
    for s in scenarios.split()
}

# Each aggregate runs the underlying user actions, never another aggregate.
# Human reads produce no framework calls. Their tables are judged separately.
ACTIONS = tuple(s for s in IDS if s not in {"20.1", "23.1"})


def observe(case, scenario):
    suite = unittest.defaultTestLoader.loadTestsFromName(IDS[scenario])
    out = io.StringIO()
    result = unittest.TextTestRunner(stream=out).run(suite)
    case.assertEqual(result.testsRun, 1, out.getvalue())
    if not result.wasSuccessful():
        return ("fail", out.getvalue())
    if result.skipped:
        return ("skip", "; ".join(str(why) for _, why in result.skipped))
    return ("pass", "")


def completed(case, statuses):
    failed = {s: why for s, (state, why) in statuses.items() if state == "fail"}
    case.assertFalse(failed, failed)
    missing = [f"{s} {why}" for s, (state, why) in statuses.items() if state == "skip"]
    if missing:
        case.skipTest("Incomplete run: " + "; ".join(missing))


def fingerprint(source):
    return source.reference, hashlib.sha256(source.payload).hexdigest()


def synthetic_inventory():
    from dataclasses import replace

    sources = [
        statement_source(),
        invoice_pdf(),
        replace(invoice_pdf(), reference="synthetic-other-case-pdf"),
    ]
    for lang, obscured in (("en", False), ("ta", False), ("ta", True)):
        sources.append(invoice_photo(lang, obscured=obscured))
    for name, text in (("volunteer-guide-en", ENGLISH), ("volunteer-guide-ta", TAMIL)):
        sources.append(SourceRef(name, "text/plain", "knowledge", text.encode()))
    for identifier in ("DR-027", "XX-027"):
        sources.append(
            SourceRef(
                "made-up-delivery",
                "application/pdf",
                "invoice",
                synthetic_pdf((f"Receipt {identifier}", "Delivered 12")),
            )
        )
    sources.append(
        SourceRef("synthetic-purchase-order", "application/pdf", "purchase_order", b"")
    )
    sources.append(SourceRef("synthetic-call", "text/plain", "call_text", b""))
    return {fingerprint(s) for s in sources}


class Release(unittest.TestCase):
    def test_uat_1_1(self):
        """UAT-1.1 Given the first release, when a person lists the parts and their scenarios, then all six parts are present and each has a passing scenario."""
        components = {
            "quest_framework.documents": ("5.1", "5.2"),
            "quest_framework.vision": ("6.1", "12.2"),
            "quest_framework.voice": ("7.1", "13.1"),
            "quest_framework.knowledge": ("8.1", "8.2"),
            "quest_framework.policy": ("9.1", "10.1"),
            "quest_framework_langgraph": ("12.1",),
        }

        missing = []
        for package, candidates in components.items():
            rows = {s: observe(self, s) for s in candidates}
            print(package, {s: status for s, (status, _) in rows.items()})
            if "pass" not in {outcome for outcome, _ in rows.values()}:
                if any(status == "skip" for status, _ in rows.values()):
                    missing.extend(
                        f"{s} {why}"
                        for s, (state, why) in rows.items()
                        if state == "skip"
                    )
                    continue
                self.fail(f"No passing scenario for {package}: {rows}")
            self.assertIsNotNone(importlib.import_module(package))
        if missing:
            self.skipTest("Six-part passing evidence incomplete: " + "; ".join(missing))
        self.assertEqual(len(components), 6)

    def test_uat_2_1(self):
        """UAT-2.1 Given a clean copy of the framework on our own computer with no outside platform account, when a person runs every simple prototype, then each runs from start to end with no step done by hand and no change to any product repository."""
        journeys = (
            "5.1",
            "5.2",
            "6.1",
            "7.1",
            "8.1",
            "9.1",
            "12.1",
            "16.1",
            "18.1",
            "25.1",
        )
        archive = subprocess.check_output(["git", "archive", "HEAD"], cwd=ROOT)
        with tempfile.TemporaryDirectory() as folder:
            clone = Path(folder) / "framework"
            clone.mkdir()
            with tarfile.open(fileobj=io.BytesIO(archive)) as tracked:
                tracked.extractall(clone, filter="data")
            # Acceptance authoring can be rehearsed before the lead commits it.
            shutil.copytree(
                ROOT / "tests/acceptance",
                clone / "tests/acceptance",
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            before = {
                p.relative_to(clone): digest(p) for p in clone.rglob("*") if p.is_file()
            }
            env = {
                k: v
                for k, v in os.environ.items()
                if k in ("PATH", "TMPDIR", "LANG", "SYSTEMROOT")
                or k.startswith("QUEST_")
            }
            env.update(
                HOME=folder,
                PYTHONPATH=str(clone / "kit"),
                PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1",
                LANGSMITH_TRACING="false",
            )
            from .support import STATE

            env["QUEST_SDLC_STATE"] = str(STATE)
            statuses = {}
            for s in journeys:
                result = subprocess.run(
                    [sys.executable, "scripts/prove.py", "--test", IDS[s]],
                    cwd=clone,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=160,
                )
                stdout = result.stdout + result.stderr
                print(s, stdout.strip())
                self.assertIn("Blocked outside connection attempts: 0", stdout)
                self.assertEqual(result.returncode, 0, stdout)
                statuses[s] = (
                    ("skip", stdout.split(" ... skipped ")[-1].splitlines()[0])
                    if "OK (skipped=" in stdout
                    else ("pass", "")
                )
            after = {
                p.relative_to(clone): digest(p) for p in clone.rglob("*") if p.is_file()
            }
        self.assertEqual(before, after)
        completed(self, statuses)

    @unittest.skipUnless(find_spec("PIL"), "Requires the Documents extra")
    def test_uat_4_1(self):
        """UAT-4.1 Given all scenarios, when they run with outside connections watched, then 0 requests go to paid services and no real customer record is used."""
        approved = synthetic_inventory()
        seen = set()
        original = SourceRef.__post_init__

        def watch(source):
            original(source)
            seen.add(fingerprint(source))

        with patch.object(SourceRef, "__post_init__", watch), zero_egress() as attempts:
            from . import phone

            generated = set()
            synthesize = phone._speech

            def utterance(words, rate):
                generated.add((words, rate))
                return synthesize(words, rate)

            with patch.object(phone, "_speech", utterance):
                statuses = {s: observe(self, s) for s in ACTIONS}

        speech = {
            ("ನನ್ನ ಹೆಸರು ಕಿರಣ", 8000),
            ("ಒಂದು ನಿಮಿಷ ದಯವಿಟ್ಟು", 8000),
            ("ಇದು ಕೇವಲ ಒಂದು ಕಲ್ಪಿತ ಉತ್ತರ", 24000),
        }
        self.assertFalse(generated - speech, "unrecognized synthetic call input")
        self.assertEqual(attempts, [])
        self.assertEqual(seen - approved, set(), "unrecognized synthetic input")
        completed(self, statuses)
        self.assertEqual(generated, speech)
        self.assertEqual(seen, approved)
        print("Synthetic sources by ID and SHA-256:", sorted(seen))

    def test_uat_14_1(self):
        """UAT-14.1 Given all scenarios have run, when a person opens the framework's own records, then they see only times, counts, costs and reason codes, and no photo, recording or customer text."""
        audit = records.Records()
        token = records.ACTIVE.set(audit)
        self.addCleanup(records.ACTIVE.reset, token)

        class Capture(logging.Handler):
            def emit(self, record):
                audit.inspect("python logs", self.format(record))

        root = logging.getLogger()
        handler = Capture()
        root.addHandler(handler)
        self.addCleanup(root.removeHandler, handler)
        output = io.StringIO()
        from langchain_core.caches import InMemoryCache
        from langchain_core.globals import get_llm_cache, set_llm_cache
        from langchain_core.tracers.context import collect_runs

        with ExitStack() as stack:
            cache = InMemoryCache()
            stack.callback(set_llm_cache, get_llm_cache())
            set_llm_cache(cache)
            traces = stack.enter_context(collect_runs())
            # Keep intended proof output from the test modules out of the
            # framework console stream. Calls inside product code still print.
            for module in MODULES:
                path = f"{__package__}.test_{module.split('.')[0]}"
                stack.enter_context(
                    patch(path + ".print", lambda *args, **kwargs: None, create=True)
                )
            original_exit = unittest.case._AssertRaisesContext.__exit__

            def record_error(context, kind, value, tb):
                if value is not None:
                    audit.inspect("returned errors", str(value))
                return original_exit(context, kind, value, tb)

            stack.enter_context(
                patch.object(
                    unittest.case._AssertRaisesContext, "__exit__", record_error
                )
            )
            if os.getenv("QUEST_RUN_VOICE") == "1":
                from loguru import logger

                from . import phone

                # Register before the first call to observe the host's prior choice.
                sink = logger.add(
                    lambda m: audit.inspect("pipecat logs", str(m)), filter="pipecat"
                )
                stack.callback(logger.remove, sink)
                logger.disable("pipecat")
                stack.callback(logger.enable, "pipecat")
                speech = phone._speech

                def measured_audio(*args):
                    pcm = speech(*args)
                    for start in (0, len(pcm) // 2):
                        audit.media.append(pcm[start : start + 64])
                    return pcm

                stack.enter_context(patch.object(phone, "_speech", measured_audio))
            with redirect_stdout(output), redirect_stderr(output):
                statuses = {s: observe(self, s) for s in ACTIONS}
            audit.inspect("console", output.getvalue())
            for entry in cache._cache.items():
                audit.inspect("model cache", entry)
            for run in traces.traced_runs:
                # UAT-16.1 invokes these tools as the product's agent. Its
                # collected root run includes the tool's entire child tree.
                if run.run_type == "tool" and run.name in {"ask", "inspect", "extract"}:
                    continue
                audit.inspect("trace", run.model_dump())
            if os.getenv("QUEST_RUN_VOICE") == "1":
                diagnostic = FunctionType(
                    (lambda: sink_logger.info("SYNTHETIC-PIPECAT-AFTER-CALL")).__code__,  # noqa: F821
                    {"__name__": "pipecat.synthetic", "sink_logger": logger},
                )
                diagnostic()

        self.assertEqual(
            audit.unexpected, set(), "unexpected framework record tables or columns"
        )
        self.assertEqual(
            audit.content, set(), "seeded content found in framework records"
        )
        completed(self, statuses)
        for stream in (
            "voice usage",
            "returned errors",
            "quest_usage_month",
            "quest_usage_calls",
            "checkpoints",
            "checkpoint_blobs",
            "checkpoint_writes",
        ):
            self.assertGreater(audit.counts.get(stream, 0), 0, stream)
        print("Inspected framework record values:", audit.counts)
