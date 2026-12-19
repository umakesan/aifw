import unittest
from importlib.util import find_spec
from unittest.mock import patch

import httpx
from pydantic import SecretStr

from examples.purchase_order import run_example
from quest_framework.policy import DataRule, Policy, Route


class AccessExamplesTest(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("fastapi"), "Requires the quest_framework service extra"
    )
    def test_generated_contract_and_scoped_job_access(self):
        from fastapi.testclient import TestClient

        from examples.shop_invoice.http_service import app

        client = TestClient(app)
        request = {"document_id": "synthetic-invoice-pdf", "document_type": "invoice"}
        self.assertEqual(
            client.post("/documents/extract", json=request).status_code, 401
        )
        case = {"x-synthetic-case": "synthetic-invoice-case"}
        response = client.post("/documents/extract", json=request, headers=case)
        self.assertEqual(response.status_code, 202)
        path = f"/jobs/{response.json()['job_id']}"
        self.assertEqual(
            client.get(
                path, headers={"x-synthetic-case": "different-synthetic-case"}
            ).status_code,
            404,
        )
        result = client.get(path, headers=case).json()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(
            result["result"]["fields"]["total"]["proofs"][0]["quote"], "Total 840"
        )

    @unittest.skipUnless(
        find_spec("fastapi"), "Requires the quest_framework service extra"
    )
    def test_signed_callback_binds_the_timestamp_and_rejects_stale_delivery(self):
        from quest_framework.service import (
            JobResult,
            send_job_callback,
            verify_job_callback,
        )

        key = SecretStr("synthetic-callback-key")
        endpoint = "http://127.0.0.1:9000/callback"
        timestamp = 1_797_140_000
        policy = Policy(
            {
                "callback": Route(
                    service="callback",
                    endpoint=endpoint,
                    countries={"local"},
                    keeps_data_days=0,
                )
            },
            {
                "job_result": DataRule(
                    services={"callback"}, countries={"local"}, max_keep_days=0
                )
            },
        )
        requests = []

        def receive(request):
            requests.append(request)
            return httpx.Response(204)

        result = JobResult(job_id="synthetic", status="complete")
        with (
            patch("quest_framework.service.time", return_value=timestamp),
            patch("httpx.HTTPTransport", return_value=httpx.MockTransport(receive)),
        ):
            send_job_callback(result, policy, "callback", key)
            (delivery,) = requests
            self.assertEqual(str(delivery.url), endpoint)
            sent = delivery.headers["X-Quest-Timestamp"]
            signature = delivery.headers["X-Quest-Signature"]
            self.assertEqual(delivery.headers["X-AIFW-Timestamp"], sent)
            self.assertEqual(delivery.headers["X-AIFW-Signature"], signature)
            self.assertEqual(sent, str(timestamp))
            self.assertEqual(JobResult.model_validate_json(delivery.content), result)
            self.assertTrue(verify_job_callback(delivery.content, sent, signature, key))
            self.assertFalse(
                verify_job_callback(
                    delivery.content, str(timestamp - 1), signature, key
                )
            )
            self.assertFalse(verify_job_callback(b"{}", sent, signature, key))
        with patch("quest_framework.service.time", return_value=timestamp + 301):
            self.assertFalse(
                verify_job_callback(delivery.content, sent, signature, key)
            )
        with patch("quest_framework.service.time", return_value=timestamp - 31):
            self.assertFalse(
                verify_job_callback(delivery.content, sent, signature, key)
            )

    def test_purchase_order_uses_the_existing_framework(self):
        draft = run_example()
        self.assertEqual(draft.data.quantity, 7)
        self.assertEqual(draft.data.order, "PO009")
        self.assertEqual(draft.fields["quantity"].proofs[0].page, 1)
