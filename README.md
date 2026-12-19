# aifw

Shared AI capabilities that run inside a product's own Python service. Documents and Vision attach source quotes or regions to extracted fields. Knowledge answers from approved passages. Voice uses Pipecat and returns timed notes. Policy checks the configured service, endpoint, processing countries and retention before each outside send. The separate `aifw-langgraph` package runs long jobs in product-owned storage.

## Architecture

![How the parts connect](docs/architecture/system-overview.png)

The product's service calls each part of aifw, and every outside send goes through one policy gate and one usage meter.

![A sealed model call under the spending cap](docs/architecture/sealed-model-call.png)

Each framework model call reserves its upper price first, runs out of sight of host tracers, and settles the real cost afterwards.

![A statement read that keeps its source positions](docs/architecture/statement-read.png)

A document job reads the file, lets a model pick cited locations, checks every value against its source, and saves once after review.

![Publishing an approved guide](docs/architecture/guide-publication.png)

Publishing a guide source embeds every passage, then replaces the older passages in one locked transaction.

![A Voice call](docs/architecture/voice-call.png)

A Voice call checks every route, reserves each paid service, talks in Live or step mode, and writes notes with call moments after the call.

## Full proof

Use the [isolated Linux runner](docs/linux-proof.md) to run the complete pre-check-in gate and the loopback TypeScript journey, locally or on GitHub Actions.

## Local examples

- Banking reads a synthetic digital statement with Docling, verifies its totals and opens a review. The kit uses local PostgreSQL to resume the job and save an approval once.
- Shop Invoice reads synthetic invoice photos using responses replayed through the Datalab adapter. The English and Tamil examples return source regions, including an unreadable field. A generated TypeScript client reads a fixture invoice through the loopback service.
- Volunteer Guide retrieves approved, case-scoped fixture guide passages from pgvector. A separate asset-backed check exercises the default local multilingual E5 model.
- Kannada Call sends made-up Kannada audio through the Pipecat and Exotel path. Linux fixture servers stand in for the outside speech and AI services.
- The purchase order adds fields and instructions in developer files and uses the same extraction API.

Use Python 3.11.5 or later and install only the needed project extras. For the main Python fixture suite, use `python scripts/prove.py` inside the project environment. The suite denies non-loopback sockets and reports unavailable checks as skips. `--require-all` makes skips fail the run. The [connector register](docs/direct-connectors.md) records why each direct integration is present.

Configure `AIFW_TEST_PG_DSN` for a disposable PostgreSQL database with pgvector enabled. Set `AIFW_DOCLING_ASSETS` to the staged layout and OCR model directory for the photo reader check, and set `AIFW_E5_MODEL_DIR` and `AIFW_E5_REVISION` to the local E5 snapshot for the embedding check. The base Docling reader uses its native PDF text pipeline when no model assets are provided. The voice timing checks use `AIFW_RUN_VOICE=1` in a compatible Linux runner with Pipecat and `espeak-ng`.

For the TypeScript proof, start the example service on loopback and run the generated client in `clients/typescript/` with Node 24. Its `generate` script reads the OpenAPI description emitted by `examples.shop_invoice.http_service:app`. The fixture headers in that service are test identities. Real products supply their own authentication and job storage.

Prepare any dependencies and model weights separately from the tests. The examples use made-up records and audio and contact no paid providers. Live routes require product-owned configuration and explicit policy settings.

A product loads its installation from one TOML settings file with `aifw.core.settings.load_installation`. The file holds the data rules, service routes, model choices, prices, monthly limit, reader choice and voice settings. It names each secret, and the product passes the values in. `examples/settings/india.toml` and `examples/settings/us.toml` show that moving from India to the US changes only rules and routes.

To meter calls and enforce the monthly limit, pass a usage sink to `load_installation`. `aifw.usage_postgres.PostgresUsageSink` keeps content-free usage rows in the product's own PostgreSQL database and needs only the `aifw[usage]` extra, not the LangGraph kit. Prices are keyed by service. Model calls and Voice services use the installation's meter, and `DatalabReader` uses it when the product passes `meter=installation.meter`. Each call reserves its price's upper charge and releases the reservation when the call ends, whatever the outcome.

The pre-check-in dependency scan reads the local OSV database and checks both the Python and TypeScript lockfiles. Stage the public database separately with `osv-scanner scan source --offline --offline-vulnerabilities --download-offline-databases -L uv.lock -L clients/typescript/package-lock.json`. Set `OSV_SCANNER_LOCAL_DB_CACHE_DIRECTORY` to a task-local cache when running in an isolated checkout.
