"""Crash a worker just after a product transaction to test reattachment."""

import os
import sys
from contextlib import nullcontext
from pathlib import Path

# The subprocess loads the checkout, including its fixture examples.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aifw_langgraph import (
    PostgresReviewStore,
    checkpointer,
    document_job,
    finalize_job,
    run_job,
)
from test_local_postgres import append_to_ledger, build_draft


class CrashAfterDraft(PostgresReviewStore):
    def save_draft(self, job_id, draft):
        super().save_draft(job_id, draft)
        os._exit(71)


class CrashAfterFinalize(PostgresReviewStore):
    def finalize(self, decision_id, finalizer):
        super().finalize(decision_id, finalizer)
        os._exit(72)


def main() -> None:
    action, key = sys.argv[1:]
    dsn = os.environ["AIFW_TEST_PG_DSN"]
    with checkpointer(dsn) as saver:
        saver.setup()
        if action == "draft":
            graph = document_job(lambda _: build_draft(), CrashAfterDraft(dsn), saver)
        else:
            graph = finalize_job(CrashAfterFinalize(dsn), append_to_ledger, saver)
        run_job(graph, key)


if __name__ == "__main__":
    from zero_egress import zero_egress

    with zero_egress() if os.getenv("AIFW_ZERO_EGRESS") else nullcontext():
        main()
