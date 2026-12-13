import asyncio
import json
import unittest

import httpx
from pydantic import SecretStr

from aifw.core.models import ModelRoute
from aifw.knowledge.embeddings import RemoteEmbeddings
from aifw.policy import DataRule, Policy, PolicyDenied, Route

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


class RemoteEmbeddingsTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
