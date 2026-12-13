import unittest
from pathlib import Path

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from aifw.core.contracts import Box, Field, PageQuote, from_legacy, to_legacy
from aifw.core.models import ModelRoute, ModelRouter, Selection
from aifw.core.proofs import check_proof, complete_span, value_matches
from aifw.core.review import ReviewRule, review_mark
from aifw.core.settings import load_installation
from aifw.extraction import Evidence, ExtractedField
from aifw.policy import GuardedTransport, Policy, PolicyDenied
from examples.replay import replay_router

SETTINGS = Path(__file__).resolve().parents[1] / "examples" / "settings"
KEYS = {
    "GEMINI_API_KEY": SecretStr("made-up"),
    "ANTHROPIC_API_KEY": SecretStr("made-up"),
}


class FixtureAnswer(BaseModel):
    answer: str


class FoundationTest(unittest.TestCase):
    def test_original_evidence_round_trip_including_whitespace(self):
        original = ExtractedField(" ₹10 ", Evidence(" synthetic ", 1, " Quote ₹10 "))
        self.assertEqual(to_legacy(from_legacy(original)), original)

    def test_fields_and_locations_are_validated(self):
        with self.assertRaises(ValidationError):
            Field[str](status="found", value="5")
        with self.assertRaises(ValidationError):
            Box(x=0.8, y=0.2, width=0.3, height=0.4)
        proof = PageQuote(document_id="made-up", page=1, quote="Total 10,000")
        wrong_page = proof.model_copy(update={"page": 2})
        self.assertTrue(check_proof(proof, [proof]))
        self.assertFalse(check_proof(wrong_page, [proof]))
        self.assertFalse(complete_span("10", proof.quote))
        self.assertFalse(complete_span("10", "Total -10"))
        self.assertFalse(
            value_matches("20", "10,000", proof, lambda text: text.replace(",", ""))
        )
        self.assertTrue(
            value_matches("10000", "10,000", proof, lambda text: text.replace(",", ""))
        )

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
                policy = load_installation(SETTINGS / name, secrets=KEYS).policy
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

    def test_fixture_uses_structured_output_parser(self):
        router = replay_router({"test": (FixtureAnswer, {"answer": "made-up"})})
        result = router.structured("test", "invoice", FixtureAnswer).invoke(
            "fixture documents"
        )
        self.assertEqual(result, FixtureAnswer(answer="made-up"))
