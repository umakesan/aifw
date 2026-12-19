import asyncio
import unittest
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import httpx
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, SecretStr, ValidationError

from examples.replay import recorded, replay_router
from quest_framework.core.contracts import Box, Field, PageQuote, from_legacy, to_legacy
from quest_framework.core.models import ModelRoute, ModelRouter, Selection
from quest_framework.core.proofs import ProofReport, check_proofs
from quest_framework.core.review import ReviewRule, review_mark
from quest_framework.core.settings import load_installation
from quest_framework.core.usage import UsageSink
from quest_framework.documents import DocumentType, SourceRef, extract
from quest_framework.documents.extraction import Candidates
from quest_framework.extraction import Evidence, ExtractedField
from quest_framework.policy import GuardedTransport, Policy, PolicyDenied

SETTINGS = Path(__file__).resolve().parents[1] / "examples" / "settings"
KEYS = {
    "GEMINI_API_KEY": SecretStr("made-up"),
    "ANTHROPIC_API_KEY": SecretStr("made-up"),
}


class FixtureAnswer(BaseModel):
    answer: str


class Closing(BaseModel):
    closing: int


class ClosingLine:
    def read(self, source: SourceRef) -> tuple[PageQuote, ...]:
        return (
            PageQuote(document_id=source.reference, page=1, quote="Closing 1050.00"),
        )


class Outage(GenericFakeChatModel):
    def _stream(self, *args, **kwargs):
        raise httpx.ConnectError("made-up outage")


def counted(calls: list[str], name: str, build):
    def counting():
        calls.append(name)
        return build()

    return counting


def streamed(chat: Runnable, mode: str) -> list:
    if mode == "stream":
        return list(chat.stream("made-up question"))

    async def collect():
        return [chunk async for chunk in chat.astream("made-up question")]

    return asyncio.run(collect())


def found(raw: str, quote: str, page: int = 1) -> Field[str]:
    return Field[str](
        status="found",
        value=raw,
        raw=raw,
        proofs=(PageQuote(document_id="made-up", page=page, quote=quote),),
    )


class FoundationTest(unittest.TestCase):
    def test_original_evidence_round_trip_including_whitespace(self):
        original = ExtractedField(" ₹10 ", Evidence(" synthetic ", 1, " Quote ₹10 "))
        self.assertEqual(to_legacy(from_legacy(original)), original)

    def test_fields_and_locations_are_validated(self):
        with self.assertRaises(ValidationError):
            Field[str](status="found", value="5")
        with self.assertRaises(ValidationError):
            Box(x=0.8, y=0.2, width=0.3, height=0.4)

    def test_proof_check_needs_located_text_and_the_whole_value(self):
        located = (
            PageQuote(document_id="made-up", page=1, quote="Total 10,000"),
            PageQuote(document_id="made-up", page=1, quote="Refund -10"),
        )
        report = check_proofs(
            {
                "total": found("10,000", "Total 10,000"),
                "not_on_page": found("20,000", "Total 20,000"),
                "wrong_page": found("10,000", "Total 10,000", page=2),
                "part_of_number": found("10", "Total 10,000"),
                "clipped_quote": found("10", "Total 10"),
                "sign_dropped": found("10", "Refund -10"),
                "unreadable": Field[str](status="cannot_read", reason="missing_value"),
            },
            located,
        )
        self.assertEqual(
            report,
            ProofReport(
                checked=6,
                failed={
                    "not_on_page": "proof_failed",
                    "wrong_page": "proof_failed",
                    "part_of_number": "value_not_in_quote",
                    "clipped_quote": "value_not_in_quote",
                    "sign_dropped": "value_not_in_quote",
                },
            ),
        )

    def test_signs_graphemes_and_shared_spans_are_checked(self):
        located = (
            PageQuote(document_id="made-up", page=1, quote="Refund - 840"),
            PageQuote(document_id="made-up", page=1, quote="Credit ( 840 )"),
            PageQuote(document_id="made-up", page=1, quote="नाम रामा"),
            PageQuote(document_id="made-up", page=1, quote="वर्ग क्षमा"),
            PageQuote(document_id="made-up", page=1, quote="Debit 100"),
            PageQuote(document_id="made-up", page=1, quote="Debit 100 Balance 100"),
        )

        def row(quote: str) -> Field[Any]:
            cells = {"debit": "100", "balance": "100"}
            return Field[Any](
                status="found",
                value=(cells,),
                raw=(cells,),
                proofs=(PageQuote(document_id="made-up", page=1, quote=quote),),
            )

        report = check_proofs(
            {
                "separated_sign": found("840", "Refund - 840"),
                "bracketed": found("840", "Credit ( 840 )"),
                "partial_vowel": found("राम", "नाम रामा"),
                "before_virama": found("क", "वर्ग क्षमा"),
                "shared_number": row("Debit 100"),
                "two_numbers": row("Debit 100 Balance 100"),
            },
            located,
        )
        self.assertEqual(
            report.failed,
            {
                "separated_sign": "value_not_in_quote",
                "bracketed": "value_not_in_quote",
                "partial_vowel": "value_not_in_quote",
                "before_virama": "value_not_in_quote",
                "shared_number": "value_not_in_quote: item 0",
            },
        )

    def test_a_sign_before_a_currency_code_is_part_of_the_number(self):
        quotes = (
            "Refund − INR 840",
            "Refund -Rs. 840",
            "(USD 840)",
            "Refund - US$ 840",
            "Refund - R$ 840",
            "Refund - inr 840",
            "Refund - Rupees 840",
            "Refund-840",
            "Total(840)",
            "Total:-840",
            "x-840",
            "Refund –840",
            "Refund —840",
            "Refund ‐840",
            "Refund -¥840",
            "Refund -₨ 840",
            "Balance 840-",
            "Balance 840 CR",
            "Total INR 840",
            "Sub-total 840",
            "Pre-tax INR 840",
        )
        located = tuple(
            PageQuote(document_id="made-up", page=1, quote=quote) for quote in quotes
        )
        report = check_proofs({quote: found("840", quote) for quote in quotes}, located)
        self.assertEqual(
            report.failed,
            {quote: "value_not_in_quote" for quote in quotes[:-3]},
        )

    def test_the_sign_check_reads_only_a_short_tail(self):
        import time

        # Many signed copies of the span before the one that proves it.
        quote = "Refund -840 " * 4_000 + "Total 840"
        located = (PageQuote(document_id="made-up", page=1, quote=quote),)
        started = time.monotonic()
        report = check_proofs({"total": found("840", quote)}, located)
        self.assertEqual(report.failed, {})
        self.assertLess(time.monotonic() - started, 2)

    def test_whole_money_prefix_and_bounded_matching(self):
        import time

        located = (
            PageQuote(document_id="made-up", page=1, quote="Refund − ₹ 840"),
            PageQuote(document_id="made-up", page=1, quote="Total ₹ 840"),
            PageQuote(document_id="made-up", page=1, quote=" ".join(["100"] * 29)),
        )
        cells = {f"c{n}": "100" for n in range(30)}
        wide = Field[Any](
            status="found",
            value=(cells,),
            raw=(cells,),
            proofs=(located[2],),
        )
        started = time.monotonic()
        report = check_proofs(
            {
                "signed": found("840", "Refund − ₹ 840"),
                "unsigned": found("840", "Total ₹ 840"),
                "wide": wide,
            },
            located,
        )
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(
            report.failed,
            {"signed": "value_not_in_quote", "wide": "value_not_in_quote: item 0"},
        )
        partial = check_proofs(
            {
                "unsigned": found("840", "Total ₹ 840"),
                "other": found("840", "Total ₹ 840"),
            },
            located,
            cited={"unsigned": ()},
        )
        self.assertEqual(
            partial.failed, {"unsigned": "proof_failed", "other": "proof_failed"}
        )

    def test_a_wide_row_is_placed_and_an_unplaceable_row_has_one_step_budget(self):
        from quest_framework.core import proofs

        def row(cells: dict[str, str], quote: str) -> Field[Any]:
            return Field[Any](
                status="found",
                value=(cells,),
                raw=(cells,),
                proofs=(PageQuote(document_id="made-up", page=1, quote=quote),),
            )

        wide = " ".join(f"v{n}" for n in range(1500))
        report = check_proofs(
            {"wide": row({f"c{n}": f"v{n}" for n in range(1500)}, wide)},
            (PageQuote(document_id="made-up", page=1, quote=wide),),
        )
        self.assertEqual(report.failed, {})

        # Thirteen words on twelve printed ones, in four copies of the quote.
        # The six pairs differ only in spacing, so they are one repeated cell.
        quote = " ".join(["a"] * 12)
        pairs = ("a a", " a a", "a a ", "a  a", "\ta a", "a a\n")
        cells = {f"pair{n}": pair for n, pair in enumerate(pairs)} | {"one": "a"}
        located = (
            PageQuote(document_id="made-up", page=1, quote=" | ".join([quote] * 4)),
        )
        checks = 0
        overlaps = proofs._overlaps

        def counted(place, taken):
            nonlocal checks
            checks += 1
            return overlaps(place, taken)

        with (
            patch.object(proofs, "_SEARCH_LIMIT", 300),
            patch.object(proofs, "_overlaps", counted),
        ):
            report = check_proofs({"row": row(cells, quote)}, located)
        self.assertEqual(report.failed, {"row": "value_not_in_quote: item 0"})
        # One budget for every window and the second search, plus the
        # candidate filter for each window.
        self.assertLess(checks, 300 + 8 * 23 + 50)

    def test_identical_rows_in_separate_blocks_are_distinct(self):
        class Receipt(BaseModel):
            items: list[str]

        located = (
            PageQuote(document_id="made-up", page=1, quote="Tea 40"),
            PageQuote(document_id="made-up", page=1, quote="Tea 40"),
        )

        class Lines:
            def read(self, source):
                return located

        def answer(*places: int):
            entry = {"value": "Tea 40", "source_value": "Tea 40"}
            return {"items": [{**entry, "location": place} for place in places]}

        kind = DocumentType("receipt", Receipt, "Read the receipt items.")
        source = SourceRef("made-up", "text/plain", "invoice", b"")
        for places, status in (((0, 1), "found"), ((0, 0), "cannot_read")):
            with self.subTest(places=places):
                router = replay_router(
                    {"documents.extract": (Candidates, {"fields": answer(*places)})}
                )
                draft = extract(source, kind, Lines(), router)
                self.assertEqual(draft.fields["items"].status, status)

    def test_unproven_value_becomes_cannot_read_and_needs_check(self):
        kind = DocumentType(
            "statement",
            Closing,
            "Read the closing balance.",
            normalizers={"closing": lambda text: int(Decimal(text) * 100)},
        )
        source = SourceRef(
            "made-up-statement", "application/pdf", "bank_statement", b""
        )
        for value, source_value, expected, report in (
            ("1050.00", "1050.00", 105000, ProofReport(checked=1, failed={})),
            (
                "50.00",
                "50.00",
                None,
                ProofReport(checked=1, failed={"closing": "value_not_in_quote"}),
            ),
            ("1000.00", "1050.00", None, ProofReport(checked=0, failed={})),
        ):
            with self.subTest(source_value=source_value, value=value):
                candidate = {
                    "value": value,
                    "source_value": source_value,
                    "location": 0,
                }
                models = replay_router(
                    {
                        "documents.extract": (
                            Candidates,
                            {"fields": {"closing": candidate}},
                        )
                    }
                )
                draft = extract(source, kind, ClosingLine(), models)
                self.assertEqual(draft.fields["closing"].value, expected)
                self.assertEqual(draft.proof, report)
                if expected is None:
                    self.assertEqual(draft.fields["closing"].status, "cannot_read")
                    self.assertEqual(draft.mark.status, "needs_check")
                    self.assertIn("value_not_in_quote", draft.mark.reasons)

    def test_review_rule_changes_result_for_same_input(self):
        self.assertEqual(
            review_mark("synthetic", ReviewRule(), 0).status, "approved_automatically"
        )
        self.assertEqual(
            review_mark("synthetic", ReviewRule(mode="all"), 0).reasons, ("review_all",)
        )

    def test_uat_10_1_india_to_us_is_a_settings_change(self):
        send = "https://synthetic-claude.invalid/v1/messages"
        requests = []
        stand_in = httpx.MockTransport(
            lambda request: requests.append(request.content) or httpx.Response(200)
        )
        for name, delivered in (("india.toml", 0), ("us.toml", 1)):
            with self.subTest(settings=name):
                requests.clear()
                policy = load_installation(
                    SETTINGS / name, secrets=KEYS, sink=Mock(spec=UsageSink)
                ).policy
                guard = GuardedTransport(policy, "claude", "bank_statement", stand_in)
                with httpx.Client(transport=guard) as client:
                    with self.assertRaises(PolicyDenied):
                        client.post("https://other.invalid/v1", content="made-up")
                    if delivered:
                        client.post(send, content="made-up statement")
                    else:
                        with self.assertRaises(PolicyDenied) as denial:
                            client.post(send, content="made-up statement")
                        self.assertEqual(
                            denial.exception.denial.reason, "country_denied"
                        )
                self.assertEqual(len(requests), delivered)

    def test_unknown_route_is_denied_before_loading_provider(self):
        model = ModelRoute(provider="openai", service="not_configured", model="made-up")
        router = ModelRouter(Policy({}, {}), {"a": model}, {"test": Selection("a")})
        with self.assertRaises(PolicyDenied):
            router.structured("test", "invoice", FixtureAnswer).invoke(
                "fixture documents"
            )

    @unittest.skipUnless(
        find_spec("langchain_cloudflare"), "Requires the Cloudflare extra"
    )
    def test_rate_limit_waits_before_retry_and_keeps_the_stream(self):
        policy = replay_router({}).policy
        route = ModelRoute(
            "cloudflare", "replay", "@cf/synthetic", SecretStr("fixture"), "synthetic"
        )
        router = ModelRouter(policy, {"a": route}, {"test": Selection("a", attempts=2)})
        requests = []

        def respond(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(429, headers={"Retry-After": "2"})
            return httpx.Response(200, text='data: {"response":"ok"}\n\ndata: [DONE]\n')

        with (
            patch("httpx.HTTPTransport", return_value=httpx.MockTransport(respond)),
            patch("time.sleep") as sleep,
        ):
            chunks = streamed(router.chat_model("test", "invoice"), "stream")
        self.assertEqual("".join(chunk.content for chunk in chunks), "ok")
        self.assertEqual(len(requests), 2)
        sleep.assert_called_once_with(2)

    def test_fixture_uses_structured_output_parser(self):
        router = replay_router(
            {"documents.extract": (FixtureAnswer, {"answer": "made-up"})}
        )
        result = router.structured(
            "documents.extract", "invoice", FixtureAnswer
        ).invoke("fixture documents")
        self.assertEqual(result, FixtureAnswer(answer="made-up"))

    def test_replayed_call_passes_the_send_gate_first(self):
        built: list[str] = []
        replay = {
            name: counted(built, name, recorded(FixtureAnswer, {"answer": "made-up"}))
            for name in ("statement-reader", "statement-backup")
        }
        models = load_installation(
            SETTINGS / "india.toml",
            secrets={},
            replay=replay,
            sink=Mock(spec=UsageSink),
        ).models
        with self.assertRaises(PolicyDenied) as denial:
            models.structured(
                "documents.extract", "medical_record", FixtureAnswer
            ).invoke("made-up record")
        self.assertEqual(denial.exception.denial.reason, "service_denied")
        self.assertEqual(built, [])
        answer = models.structured(
            "documents.extract", "bank_statement", FixtureAnswer
        ).invoke("made-up statement")
        self.assertEqual(answer, FixtureAnswer(answer="made-up"))
        self.assertEqual(built, ["statement-reader"])

    def test_chat_model_falls_back_in_transit_but_never_to_a_denied_route(self):
        for settings, reply in (("us.toml", "made-up reply"), ("india.toml", None)):
            for mode in ("stream", "astream"):
                with self.subTest(settings=settings, mode=mode):
                    built: list[str] = []
                    replay = {
                        "statement-reader": counted(
                            built, "reader", lambda: Outage(messages=iter([]))
                        ),
                        "statement-backup": counted(
                            built,
                            "backup",
                            lambda: GenericFakeChatModel(
                                messages=iter([AIMessage(content="made-up reply")])
                            ),
                        ),
                    }
                    chat = load_installation(
                        SETTINGS / settings,
                        secrets={},
                        replay=replay,
                        sink=Mock(spec=UsageSink),
                    ).models.chat_model("documents.extract", "bank_statement")
                    if reply is None:
                        with self.assertRaises(PolicyDenied) as denial:
                            streamed(chat, mode)
                        self.assertEqual(
                            denial.exception.denial.reason, "country_denied"
                        )
                        self.assertEqual(built, ["reader", "reader"])
                    else:
                        text = "".join(chunk.content for chunk in streamed(chat, mode))
                        self.assertEqual(text, reply)
                        self.assertEqual(built, ["reader", "reader", "backup"])
