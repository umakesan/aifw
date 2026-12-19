# Full Linux proof

Run the complete pre-check-in gate and the separate loopback TypeScript journey on a disposable Linux runner. This does not replace the gate in `scripts/precheckin` or permit skipped fixtures. The proof uses only synthetic data.

## Prove a local commit without pushing it

Use a working local Docker engine with Linux AMD64 support, enough space for the locked ML packages and model files, and a full, clean Git checkout. Native AMD64 is recommended for the Voice timing checks. The checkout must include the runner's support for staged Semgrep rules and check logs. If the change being proved was developed before the runner, rebase it on the runner change first.

From a checkout that has the runner:

```sh
bash scripts/linux-proof/run "$PWD" "$(mktemp -d)"
```

Replace `"$PWD"` with a different local checkout to prove its committed HEAD. You can choose another existing, empty directory outside the checkout for the results. The runner includes only that commit and its ancestry in a local Git bundle. It does not push, mount your home directory or pass credentials into the containers.

The staging container uses the network to install the locked Python workspace and TypeScript dependencies, download the Docling layout, table and OCR assets and pinned multilingual E5 snapshot, and stage `p/default` Semgrep rules and the offline OSV database for both lockfiles. The proof container has no external network. It starts PostgreSQL with pgvector and the invoice service on loopback, runs Kannada Voice with eSpeak NG, and executes the full `scripts/precheckin` gate. That gate includes gitleaks, the offline OSV and Semgrep scans, style and type checks, licenses, `scripts/prove.py --require-all`, and both wheel builds. The runner also executes the locked Node 24 client test against the local invoice service. Either command failing makes the run fail. The containers, staged inputs and database are discarded when the run exits.

Check `commit.txt`, `exits.txt` and `precheckin.json` for the version and outcomes. `checks/test.log` records the fixture results, including the blocked outside connection count; `checks/build.log` shows the wheel builds. `invoice.log` records the invoice total, source evidence and cross-case `404`. A setup failure leaves setup logs but no passing proof.

## GitHub Actions

The **Full Linux proof** workflow runs this same command on a fresh hosted runner for each pull request that changes the proof runner or gate. It can also be started manually once the workflow is on the default branch. Its logs and uploaded synthetic results are public in a public repository. Use the local command for unpublished commits.

A hosted synthetic run can show that the Linux environment and technical journeys work; it is not release acceptance. Do not give a hosted run private review notes, design records or developer receipts. The unchanged full gate treats required skips as failures, including design cases that still need an owner’s review. Those cases need evidence for the release being reviewed, not a prior release’s sign-off.

## Targeted database proof

A storage migration can need additional negative and repeat evidence beyond the full gate. Run its exact unittest ID with `scripts/prove.py --require-all --test` against a fresh PostgreSQL instance. Make the owned behavior fail in a disposable copy first, record the expected assertion failure, restore the change, then record ten clean, consecutive runs. Never use a production or shared database.
