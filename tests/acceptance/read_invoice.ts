// Exercise the checked-in generated-client journey and return the complete typed result.
import assert from "node:assert/strict";
import createClient from "openapi-fetch";
import type { paths } from "./schema.d.ts";

const origin = process.env.QUEST_TEST_HTTP_URL;
assert(origin);
assert.equal(new URL(origin).hostname, "127.0.0.1");
const send = globalThis.fetch;
const destinations: string[] = [];
globalThis.fetch = async (input, init) => {
  const request = new Request(input, init);
  destinations.push(new URL(request.url).origin);
  assert.equal(destinations.at(-1), origin);
  return send(request, {redirect: "error"});
};
await import("./client.test.ts");
const client = createClient<paths>({
  baseUrl: process.env.QUEST_TEST_HTTP_URL,
  headers: {"x-synthetic-case": "synthetic-invoice-case"},
});
const submitted = await client.POST("/documents/extract", {
  body: {document_id: "synthetic-invoice-pdf", document_type: "invoice"},
});
assert(submitted.data);
const reply = await client.GET("/jobs/{job_id}", {
  params: {path: {job_id: submitted.data.job_id}},
});
assert.equal(reply.response.status, 200);
assert(reply.data?.result);
assert.deepEqual(destinations, Array(5).fill(origin));
console.log(JSON.stringify(reply.data.result));
