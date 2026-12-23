"""Approved design tables and observable direct connector behavior."""

import asyncio
import os
import unittest
from importlib.util import find_spec

from zero_egress import zero_egress

from examples.banking_statement import (
    statement_models,
    statement_source,
    statement_type,
)
from examples.kannada_call import CALLER, note_models, plan
from examples.replay import replay_installation
from examples.shop_invoice import (
    invoice_models,
    invoice_pdf,
    invoice_reader,
    invoice_type,
)
from quest_framework.core.proofs import check_proofs
from quest_framework.documents import extract
from quest_framework.documents.readers import DatalabReader, DoclingReader
from quest_framework.policy import DataRule, Policy, PolicyDenied
from quest_framework.voice import VoiceSession, call_notes

from .support import ROOT, STATE

PARTS = {
    "Documents": ("quest_framework/documents/extraction.py", "extract"),
    "Vision": ("quest_framework/vision/__init__.py", "inspect"),
    "Voice": ("quest_framework/voice/__init__.py", "VoiceSession"),
    "Knowledge": ("quest_framework/knowledge/__init__.py", "ask"),
    "Policy": ("quest_framework/policy/__init__.py", "authorize"),
    "Shared kit": ("kit/quest_framework_langgraph/__init__.py", "finalize_job"),
}
DESIGN = STATE / "docs/design/06-packaging-access-proof.md"


def table(section):
    lines = section.split("\n## ", 1)[0].splitlines()
    return [
        tuple(c.strip() for c in line.strip("|").split("|"))
        for line in lines
        if line.startswith("|")
    ][2:]


def design_table(case, title):
    if not DESIGN.exists():
        case.skipTest("Requires the approved SDLC design (QUEST_SDLC_STATE)")
    rows = table(DESIGN.read_text().split(title, 1)[1])
    case.assertCountEqual([r[0] for r in rows if r[0] in PARTS], PARTS)
    return {row[0]: row[1:] for row in rows}


class Design(unittest.TestCase):
    def test_uat_20_1(self):
        """UAT-20.1 Given the technical design, when the captain reads the reuse table, then each of the six parts names the existing tool it reuses and the reason for any new code."""
        rows = design_table(self, "## Reuse or build (all six parts)")
        reuse = {
            "Documents": (
                "Docling",
                "quest_framework/documents/readers.py",
                "from docling.",
            ),
            "Vision": (
                "Pillow",
                "quest_framework/vision/__init__.py",
                "from PIL import",
            ),
            "Voice": (
                "Pipecat",
                "quest_framework/voice/pipecat_pipeline.py",
                "from pipecat.",
            ),
            "Knowledge": (
                "LangChain",
                "quest_framework/knowledge/__init__.py",
                "from langchain_postgres import",
            ),
            "Shared kit": (
                "LangGraph",
                "kit/quest_framework_langgraph/__init__.py",
                "from langgraph.",
            ),
        }

        for part, (file, entry) in PARTS.items():
            with self.subTest(part=part):
                tool, rationale = rows[part]
                print(f"{part} | {tool} | {rationale} | {file}")
                self.assertIn(entry, (ROOT / file).read_text())
                if part in reuse:
                    label, source, library = reuse[part]
                    self.assertIn(label, tool)
                    self.assertIn(library, (ROOT / source).read_text())
                    self.assertNotIn("none adopted", tool.lower())
                self.assertTrue(rationale.strip(" -"))
                self.assertTrue(tool.strip(" -"))
        self.skipTest("Pending captain read of the six reuse rows")

    def test_uat_23_1(self):
        """UAT-23.1 Given the technical design, when the captain reads the LangGraph table, then each of the six parts says where LangGraph is used and where it is not, with the reason."""
        rows = design_table(self, "## Where LangGraph is used (all six parts)")
        durable = (ROOT / "kit/quest_framework_langgraph/__init__.py").read_text()
        jobs = {
            "Documents": "document_job",
            "Vision": "document_job",
            "Voice": "call_notes_job",
            "Knowledge": "reindex_job",
            "Shared kit": "finalize_job",
        }

        for part, (file, entry) in PARTS.items():
            with self.subTest(part=part):
                used, quick = rows[part]
                print(
                    f"{part} | {used} | {quick} | {file} | {jobs.get(part, 'pure policy')}"
                )
                if part in jobs:
                    self.assertTrue(used.strip(" -"))
                    self.assertIn("def " + jobs[part] + "(", durable)
                else:
                    self.assertEqual(used, "-")
                    self.assertIn("pure check", quick)
                if part == "Shared kit":
                    self.assertIn("Every job", used)
                    self.assertEqual(quick, "-")
                else:
                    self.assertTrue(quick.strip(" -"))
                    code = (ROOT / file).read_text()
                    self.assertIn(entry, code)
                    self.assertNotRegex(
                        code,
                        r"(?m)^\s*(?:from|import) (?:langgraph|quest_framework_langgraph|aifw_langgraph)\b",
                    )
        self.skipTest("Pending captain read of the six LangGraph rows")

    @unittest.skipUnless(find_spec("docling"), "Requires the local Docling PDF backend")
    def test_uat_22_1(self):
        """UAT-22.1 Given the list of connectors, when a person checks each connector that skips LangChain, then each has a written reason, and each passes the same proof check and policy check as the others."""
        import httpx

        rows = table((ROOT / "docs/direct-connectors.md").read_text())
        self.assertCountEqual(
            [row[0] for row in rows],
            [
                "Docling",
                "pdfplumber",
                "Datalab Convert",
                "Exotel",
                "Sarvam",
                "Silero",
                "GPT Live",
            ],
        )
        for connector, tool, reason, boundary in rows:
            with self.subTest(connector=connector):
                self.assertTrue(reason.strip(" -"))
                self.assertTrue(boundary.strip(" -"))

        for source, kind, reader, model in (
            (statement_source(), statement_type(), DoclingReader(), statement_models()),
            (invoice_pdf(), invoice_type(), invoice_reader()[0], invoice_models()),
        ):
            with zero_egress() as attempts:
                result = extract(source, kind, reader, model)
                checked = check_proofs(result.fields, reader.read(source))
            self.assertEqual(checked.checked, len(kind.fields.model_fields))
            self.assertEqual(checked.failed, {})
            self.assertEqual(attempts, [])

        sends = []
        disallowed = Policy(replay_installation().policy.routes, {})

        def deliver(request):
            sends.append(request.content)
            return httpx.Response(500)

        blocked = DatalabReader(disallowed, transport=httpx.MockTransport(deliver))
        with self.assertRaises(PolicyDenied):
            blocked.read(invoice_pdf())
        self.assertEqual(sends, [])

        if os.getenv("QUEST_RUN_VOICE") != "1":
            self.skipTest("Requires the isolated Linux voice runner")
        from quest_framework.core.models import ModelRouter
        from quest_framework.voice import PhoneLine, VoiceSettings

        from .phone import place_call

        for mode, routes in (
            ("live", ("exotel", "realtime")),
            ("step", ("exotel", "sarvam-stt", "sarvam-tts")),
        ):
            with self.subTest(mode=mode):
                call = asyncio.run(place_call(mode))
                self.assertNotEqual(call.record.ended, "failed")
                admitted = {name for name, _ in call.admitted}
                self.assertTrue(set(routes) <= admitted, admitted)
                turns = [
                    t
                    for t in call.record.turns
                    if t.text.strip() and t.end_ms > t.start_ms
                ]
                idx = next(
                    i
                    for i, t in enumerate(turns)
                    if t.speaker == "caller" and t.text == CALLER
                )
                notes = call_notes(call.record, plan(), note_models(idx))
                self.assertEqual(notes.proof.checked, 1)
                self.assertEqual(notes.proof.failed, {})
                (cue,) = notes.fields["teacher"].proofs
                self.assertEqual(
                    (cue.session_id, cue.quote), (call.record.session_id, CALLER)
                )
                # Remove permission for one connector at a time. A real session
                # must stop before attempting any socket or paid service.
                from quest_framework.policy import Route

                addresses = {
                    name: Route(
                        service=name,
                        endpoint=f"ws://127.0.0.1:9/{name}",
                        countries={"local"},
                        keeps_data_days=0,
                    )
                    for name in routes
                }
                for denied in routes:
                    rule = DataRule(
                        services=set(routes) - {denied},
                        countries={"local"},
                        max_keep_days=0,
                    )
                    policy = Policy(addresses, {"call_audio": rule, "call_text": rule})
                    line = PhoneLine(
                        None, "synthetic", "stream", addresses["exotel"].endpoint
                    )
                    session = VoiceSession(
                        line,
                        plan(),
                        policy,
                        ModelRouter(policy, {}, {}),
                        VoiceSettings(mode=mode),
                    )
                    with self.assertRaises(PolicyDenied) as failure:
                        asyncio.run(session.run())
                    self.assertEqual(failure.exception.denial.service, denied)
