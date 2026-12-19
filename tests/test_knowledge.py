import asyncio
import json
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

import httpx
from pydantic import SecretStr

from examples.replay import replay_router
from quest_framework.core.contracts import Passage, Scope
from quest_framework.core.models import ModelRoute
from quest_framework.core.usage import LimitReached, Price, UsageMeter, reconcile
from quest_framework.knowledge import (
    Claim,
    IndexModel,
    Knowledge,
    ModelSupportCheck,
    PostgresIndex,
    ProposedAnswer,
    SearchHit,
    SupportVerdict,
)
from quest_framework.knowledge.embeddings import RemoteEmbeddings
from quest_framework.policy import DataRule, Policy, PolicyDenied, Route

CLOUDFLARE = "https://api.cloudflare.com/client/v4"
ROUTE = ModelRoute(
    provider="cloudflare",
    service="cloudflare",
    model="@cf/baai/bge-m3",
    api_key=SecretStr("made-up-token"),
    account_id="synthetic-account",
)


def cloudflare_policy(
    allowed: str,
    *,
    route: frozenset[str] = frozenset({"global"}),
    rule: frozenset[str] = frozenset({"global"}),
) -> Policy:
    return Policy(
        {
            "cloudflare": Route(
                service="cloudflare",
                endpoint=CLOUDFLARE,
                countries=route,
                keeps_data_days=0,
            )
        },
        {
            allowed: DataRule(
                services=frozenset({"cloudflare"}),
                countries=rule,
                max_keep_days=0,
            )
        },
    )


class RecordedCloudflare:
    """Answer each embedding request with one made-up vector per text."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        texts = json.loads(request.content)["text"]
        vectors = [[float(len(text)), 1.0, 0.0] for text in texts]
        return httpx.Response(200, json={"success": True, "result": vectors})


@unittest.skipUnless(find_spec("langchain_cloudflare"), "Requires the Cloudflare extra")
class RemoteEmbeddingsTest(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("langchain_postgres"), "Requires the Knowledge extra"
    )
    def test_remote_index_rejects_source_and_query_class_mismatch(self):
        recorded = RecordedCloudflare()
        embeddings = RemoteEmbeddings(
            ROUTE,
            cloudflare_policy("guide"),
            data_class="guide",
            replay=recorded.transport,
        )
        with patch("langchain_postgres.PGVector") as connector:
            index = PostgresIndex(
                "unused", "fixture", embeddings, IndexModel("fixture", "1")
            )
        scope = Scope(product_id="fixture", case_id="synthetic")
        passage = Passage(
            source_id="fixture", passage_id="1", quote="made-up patient note"
        )
        with self.assertRaises(PolicyDenied):
            index.add(scope, [passage], shared=False, data_class="patient_note")
        with self.assertRaises(PolicyDenied):
            index.search(scope, "made-up patient query", 1, data_class="patient_note")
        connector.return_value.add_texts.assert_not_called()
        connector.return_value.similarity_search_with_score.assert_not_called()
        self.assertEqual(recorded.requests, [])

    def test_embedding_requests_reserve_each_batch_and_stop_when_cap_is_hit(self):
        recorded = RecordedCloudflare()
        sink = Mock()
        sink.reserve.side_effect = [True, False]
        meter = UsageMeter("fixture", sink, 300, {"cloudflare": Price(1000, 0, 300)})
        embeddings = RemoteEmbeddings(
            ROUTE,
            cloudflare_policy("knowledge"),
            meter=meter,
            replay=recorded.transport,
        )
        self.assertEqual(embeddings.embed_query("guide"), [5.0, 1.0, 0.0])
        with self.assertRaises(LimitReached):
            asyncio.run(embeddings.aembed_documents(["made-up guide"]))
        self.assertEqual(len(recorded.requests), 1)
        self.assertEqual(sink.reserve.call_count, 2)
        self.assertEqual(
            [record.args[-1].outcome for record in sink.finish.call_args_list],
            ["ok", "limit_reached"],
        )

    def test_a_malformed_embedding_reply_books_the_bound(self):
        for status, body, expected in (
            (200, b"not json", (300, "bound")),
            (400, b"{}", (0, "none")),
        ):
            with self.subTest(status=status):
                sink = Mock()
                meter = UsageMeter(
                    "fixture", sink, 300, {"cloudflare": Price(1000, 0, 300)}
                )
                embeddings = RemoteEmbeddings(
                    ROUTE,
                    cloudflare_policy("knowledge"),
                    meter=meter,
                    replay=httpx.MockTransport(
                        lambda request, status=status, body=body: httpx.Response(
                            status, content=body
                        )
                    ),
                )
                with self.assertRaises((ValueError, httpx.HTTPError)):
                    embeddings.embed_query("made-up guide")
                usage = sink.finish.call_args.args[-1]
                self.assertEqual(reconcile(usage, 300), expected)

    def test_each_embedding_batch_must_cover_its_own_texts(self):
        def offset(request: httpx.Request) -> httpx.Response:
            texts = json.loads(request.content)["text"]
            # One batch is short by one, the next has one extra: the sum matches.
            count = len(texts) - 1 if len(texts) > 1 else len(texts) + 1
            vectors = [[float(n), 1.0, 0.0] for n in range(count)]
            return httpx.Response(200, json={"success": True, "result": vectors})

        texts = [f"made-up passage {n}" for n in range(51)]
        embeddings = RemoteEmbeddings(
            ROUTE, cloudflare_policy("knowledge"), replay=httpx.MockTransport(offset)
        )
        with self.assertRaises(ValueError):
            embeddings.embed_documents(texts)
        with self.assertRaises(ValueError):
            asyncio.run(embeddings.aembed_documents(texts))

    def test_cloudflare_embeddings_replay_through_the_send_gate(self):
        recorded = RecordedCloudflare()
        embeddings = RemoteEmbeddings(
            ROUTE, cloudflare_policy("knowledge"), replay=recorded.transport
        )
        self.assertEqual(
            embeddings.embed_documents(["made-up\nguide", "case"]),
            [[13.0, 1.0, 0.0], [4.0, 1.0, 0.0]],
        )
        self.assertEqual(
            asyncio.run(embeddings.aembed_query("update")), [6.0, 1.0, 0.0]
        )
        self.assertEqual(
            [str(request.url) for request in recorded.requests],
            [f"{CLOUDFLARE}/accounts/synthetic-account/ai/run/@cf/baai/bge-m3"] * 2,
        )
        self.assertEqual(
            json.loads(recorded.requests[0].content),
            {"text": ["made-up guide", "case"]},
        )
        self.assertEqual(
            recorded.requests[0].headers["Authorization"], "Bearer made-up-token"
        )

    def test_denied_cloudflare_route_delivers_zero_bytes(self):
        recorded = RecordedCloudflare()
        embeddings = RemoteEmbeddings(
            ROUTE, cloudflare_policy("made_up_other"), replay=recorded.transport
        )
        with self.assertRaises(PolicyDenied) as denial:
            embeddings.embed_query("made-up patient note")
        self.assertEqual(denial.exception.denial.reason, "service_denied")
        with self.assertRaises(PolicyDenied):
            asyncio.run(embeddings.aembed_documents(["made-up patient note"]))
        self.assertEqual(recorded.requests, [])

    def test_global_route_reaches_cloudflare_only_through_a_rule_naming_global(self):
        cases = (
            ({"global"}, {"global"}, None),
            ({"global"}, {"IN"}, "country_denied"),
            ({"global"}, {"US"}, "country_denied"),
            ({"global"}, {"IN", "US"}, "country_denied"),
            ({"global", "US"}, {"global"}, "country_denied"),
            ({"global", "US"}, {"US"}, "country_denied"),
            ({"global", "US"}, {"global", "US"}, None),
            ({"world"}, {"world"}, "unknown_country"),
            ({"us"}, {"us"}, "unknown_country"),
            ({"GLOBAL"}, {"GLOBAL"}, "unknown_country"),
        )
        for route, rule, reason in cases:
            with self.subTest(route=sorted(route), rule=sorted(rule)):
                recorded = RecordedCloudflare()
                policy = cloudflare_policy(
                    "knowledge", route=frozenset(route), rule=frozenset(rule)
                )
                embeddings = RemoteEmbeddings(ROUTE, policy, replay=recorded.transport)
                if reason is None:
                    self.assertEqual(
                        embeddings.embed_query("made-up guide"), [13.0, 1.0, 0.0]
                    )
                    self.assertEqual(len(recorded.requests), 1)
                    continue
                with self.assertRaises(PolicyDenied) as denial:
                    embeddings.embed_query("made-up guide")
                self.assertEqual(denial.exception.denial.reason, reason)
                self.assertEqual(recorded.requests, [])


class SupportCheckTest(unittest.TestCase):
    def test_built_in_support_check_uses_the_answer_installation(self):
        router = replay_router({})
        other = replay_router({})
        index = Mock(model=IndexModel("fixture", "1"))
        for support in (
            ModelSupportCheck(other),
            ModelSupportCheck(router, data_class="medical_record"),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                Knowledge(index, index.model, router, support=support)
        Knowledge(index, index.model, router, support=ModelSupportCheck(router))

    def test_malformed_support_verdict_refuses_without_leaking_model_text(self):
        router = replay_router(
            {
                "knowledge.support": (SupportVerdict, {"supported": "made-up client"}),
            }
        )
        passage = Passage(source_id="fixture", passage_id="1", quote="Guide text")
        claim = Claim(sentence="Guide text", passage_id="1", quote="Guide text")
        self.assertFalse(
            ModelSupportCheck(router).supported("Question?", claim, passage)
        )

    def test_support_check_receives_the_exact_excerpt_returned_to_caller(self):
        source = Passage(
            source_id="fixture",
            passage_id="1",
            quote="After inspection, the clinic may reopen.",
        )
        quote = "the clinic may reopen."
        router = replay_router(
            {
                "knowledge.answer": (
                    ProposedAnswer,
                    {
                        "answers_question": True,
                        "claims": [
                            {"sentence": quote, "passage_id": "1", "quote": quote}
                        ],
                    },
                )
            }
        )
        index = Mock()
        index.model = IndexModel("fixture", "1")
        index.search.return_value = [SearchHit(source, 1)]
        support = Mock()
        support.supported.side_effect = lambda question, claim, proof: (
            "After" in proof.quote
        )
        answer = Knowledge(index, index.model, router, support=support).ask(
            Scope(product_id="fixture", case_id="synthetic"), "May the clinic reopen?"
        )
        self.assertEqual(answer.status, "do_not_know")
        self.assertEqual(support.supported.call_args.args[-1].quote, quote)


if __name__ == "__main__":
    unittest.main()
