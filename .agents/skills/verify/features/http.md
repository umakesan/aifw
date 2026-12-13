# HTTP and signed results

Submit a made-up invoice from TypeScript and read the same field, source quote and proof returned by Python.

## Sub-features

- Invoice submission returns a job ID.
- Status shows the invoice and proof to the submitting case.
- Signed callbacks bind the timestamp and original body.

## How to get to it (user POV)

Submit to `POST /documents/extract` and read `GET /jobs/{job_id}` through the generated client. The receiving product verifies callbacks before applying the result.

## Driving it with the fixture runner

Preconditions: Prepare the service extra, Node 24 and the locked Node dependencies for `clients/typescript`.

- Start the fixture server with `python -m uvicorn examples.retailsync_invoice.http_service:app --host 127.0.0.1 --port 0`. Use the ephemeral port printed by this process.
- Run `AIFW_TEST_HTTP_URL=http://127.0.0.1:PORT npm --prefix clients/typescript test` with that port. Capture the returned total and 404 for the other case.
- Check the callback with `python scripts/prove.py --require-all --pattern test_access_examples.py`. The test verifies the original callback and refuses stale or modified bytes.

## Gotchas

The example headers are synthetic case identities. Receivers use their product store to handle duplicate callback deliveries within the signed timestamp window.
