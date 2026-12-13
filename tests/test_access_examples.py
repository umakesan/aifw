import unittest
from importlib.util import find_spec

from examples.purchase_order import run_example


class AccessExamplesTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("fastapi"), "Requires the aifw service extra")
    def test_generated_contract_and_scoped_job_access(self):
        from fastapi.testclient import TestClient

        from examples.retailsync_invoice.http_service import app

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

    def test_purchase_order_uses_the_existing_framework(self):
        draft = run_example()
        self.assertEqual(draft.data.quantity, 7)
        self.assertEqual(draft.data.order, "PO009")
        self.assertEqual(draft.fields["quantity"].proofs[0].page, 1)
