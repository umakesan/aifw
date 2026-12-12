import unittest

import httpx
from pydantic import BaseModel, ValidationError

from aifw.core.contracts import Box, Field, PageQuote, from_legacy, to_legacy
from aifw.core.models import ModelRoute, ModelRouter, Selection
from aifw.core.proofs import check_proof, complete_span, value_matches
from aifw.core.review import ReviewRule, review_mark
from aifw.extraction import Evidence, ExtractedField
from aifw.policy import DataRule, GuardedTransport, Policy, PolicyDenied, Route
from examples.replay import replay_router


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

    def test_country_policy_and_wrong_endpoint_deliver_zero_bytes(self):
        requests = []
        endpoint = "https://reader.invalid/api/v1"
        stand_in = httpx.MockTransport(
            lambda request: requests.append(request.content) or httpx.Response(200)
        )
        route = Route(
            service="reader", endpoint=endpoint, countries={"US"}, keeps_data_days=0
        )
        for allowed_country, expected_count in (("IN", 0), ("US", 1)):
            policy = Policy(
                {"reader": route},
                {
                    "invoice": DataRule(
                        services={"reader"},
                        countries={allowed_country},
                        max_keep_days=0,
                    )
                },
            )
            with httpx.Client(
                transport=GuardedTransport(policy, "reader", "invoice", stand_in)
            ) as client:
                with self.assertRaises(PolicyDenied):
                    client.post("https://other.invalid/api/v1", content="made-up")
                if expected_count:
                    client.post(endpoint + "/read", content="made-up")
                else:
                    with self.assertRaises(PolicyDenied):
                        client.post(endpoint + "/read", content="made-up")
            self.assertEqual(len(requests), expected_count)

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
