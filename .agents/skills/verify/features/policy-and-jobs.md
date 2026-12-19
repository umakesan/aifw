# Policy and durable jobs

Run a denied send and see an approved, restarted statement finalize once.

## Sub-features

- Policy reports a clear reason and sends zero bytes for a denied route.
- A change from India to US rules uses settings alone.
- Durable jobs resume and save the approved result once.

## How to get to it (user POV)

Use the installation loader and the optional LangGraph kit with product-owned storage.

## Driving it with the fixture runner

Preconditions: Set `QUEST_TEST_PG_DSN` to a disposable synthetic PostgreSQL database with pgvector. Prepare the Knowledge, Usage, Cloudflare and LangGraph kit extras for the full commands below.

- Settings and policy: `python scripts/prove.py --require-all --pattern test_foundation.py`. Check the India and US decision and the observed send count.
- Restart and approval: `python scripts/prove.py --require-all --pattern test_local_postgres.py`. Check the approved statement writes once after restart and that each document type's dispatcher handles its own work.

## Gotchas

Use the synthetic database. The runner starts child processes to exercise restart behavior and passes the current test's schema to each one.
