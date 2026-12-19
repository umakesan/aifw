import assert from "node:assert/strict";
import createClient from "openapi-fetch";
import type { paths } from "./schema.d.ts";

const baseUrl = process.env.QUEST_TEST_HTTP_URL;
assert(baseUrl, "Set QUEST_TEST_HTTP_URL to the loopback synthetic service");
const endpoint = new URL(baseUrl);
assert.equal(endpoint.hostname, "127.0.0.1");
assert.equal(endpoint.protocol, "http:");

const client = createClient<paths>({baseUrl, headers: {"x-synthetic-case": "synthetic-invoice-case"}});
const submitted = await client.POST("/documents/extract", {
  body: {document_id: "synthetic-invoice-pdf", document_type: "invoice"},
});
assert.equal(submitted.response.status, 202);
assert(submitted.data);
const result = await client.GET("/jobs/{job_id}", {
  params: {path: {job_id: submitted.data.job_id}},
});
assert.equal(result.response.status, 200);
assert.equal(result.data?.status, "complete");
const total = result.data?.result?.fields.total;
assert.equal(total?.value, 840);
assert.equal(total?.raw, "840");
assert.deepEqual(total?.proofs, [{kind: "page", document_id: "synthetic-invoice-pdf", page: 1, quote: "Total 840"}]);
assert.deepEqual(result.data?.result?.proof, {checked: 2, failed: {}});

const blocked = await client.GET("/jobs/{job_id}", {
  headers: {"x-synthetic-case": "different-synthetic-case"},
  params: {path: {job_id: submitted.data.job_id}},
});
assert.equal(blocked.response.status, 404);
console.log(JSON.stringify({scenario: "UAT-18.1", total, blockedStatus: blocked.response.status}));
