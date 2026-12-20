# Documents and Vision

Read a made-up statement or invoice and locate the exact source for each field.

## Sub-features

- Statement fields and transaction rows carry page quotes.
- Printed invoice photos carry source regions and report unreadable fields.
- When staged weights are present, the same photo can be read through two configured readers.

## How to get to it (user POV)

Use the Python extraction and photo inspection entry points.

## Driving it with the fixture runner

Preconditions: Prepare the Documents extra and stage the Docling weights for the reader-switch check.

- Statement proof: `python scripts/prove.py --require-all --pattern test_banking_statement.py`. The fixture verifies each raw amount and transaction location.
- Photo proof: `python scripts/prove.py --require-all --pattern test_documents_vision.py`. Inspect the reported region for each readable value and the unreadable status for the obscured field.
- Staged Docling and E5: set `QUEST_DOCLING_ASSETS`, `QUEST_E5_MODEL_DIR` and `QUEST_E5_REVISION`, then run `python scripts/prove.py --require-all --pattern test_staged_models.py`.

## Gotchas

Datalab replays the response at the connector boundary. It exercises response mapping and proof checks without measuring live OCR accuracy.
