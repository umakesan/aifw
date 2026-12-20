# Knowledge

Ask about the approved English and Tamil fixture guides, then ask a question they cannot answer.

## Sub-features

- A supported answer cites its approved passage.
- An unsupported question gets a refusal.
- Search stays within the product and case visibility rules.

## How to get to it (user POV)

Use the Python Knowledge entry point with a configured index and approved sources.

## Driving it with the fixture runner

Preconditions: Set `QUEST_TEST_PG_DSN` to a disposable synthetic PostgreSQL database with pgvector. Prepare the Knowledge, Usage and LangGraph kit extras.

- Guide retrieval and scope: `python scripts/prove.py --require-all --pattern test_local_postgres.py`. Find the result for `test_guide_retrieval_filters_product_case_and_revision`.
- Support verdict and remote send rules: `python scripts/prove.py --require-all --pattern test_knowledge.py`. Prepare the Cloudflare extra for its replay fixtures.

## Gotchas

The database fixture isolates each test in its own schema. An external endpoint is unnecessary.
