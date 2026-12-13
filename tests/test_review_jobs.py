"""Run the kit's review jobs against an in-memory product store."""

import datetime
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec

from aifw.core.contracts import PageQuote
from aifw.core.settings import load_installation
from aifw.documents import Draft, SourceRef
from examples.banking_statement import (
    STATEMENT_LINES,
    Statement,
    Transaction,
    statement_models,
    statement_source,
    statement_type,
)
from examples.replay import SETTINGS

KIT = find_spec("aifw_langgraph") is not None
if KIT:
    from aifw_langgraph import (
        Decision,
        SaveOnceKey,
        dispatch_pending,
        document_job,
        finalize_job,
        run_job,
    )
    from langgraph.checkpoint.memory import InMemorySaver
    from memory_review import Entry, MemoryReviewStore

STATEMENT = Statement(
    opening=100000,
    debits=15000,
    credits=20000,
    closing=105000,
    transactions=[
        Transaction(
            date=datetime.date(2026, 11, 3),
            description="Groceries",
            kind="debit",
            amount=10000,
        ),
        Transaction(
            date=datetime.date(2026, 11, 9),
            description="Pharmacy",
            kind="debit",
            amount=5000,
        ),
        Transaction(
            date=datetime.date(2026, 11, 15),
            description="Salary",
            kind="credit",
            amount=20000,
        ),
    ],
)


class CountingReader:
    def __init__(self) -> None:
        self.calls = 0

    def read(self, source: SourceRef) -> tuple[PageQuote, ...]:
        self.calls += 1
        return tuple(
            PageQuote(document_id=source.reference, page=1, quote=line)
            for line in STATEMENT_LINES
        )


class DecisionLog:
    """A product finalizer that records each decision with its typed data."""

    document_type = statement_type()

    def finalize(
        self,
        tx: list["Entry"],
        draft: Draft[Statement],
        decision: "Decision",
        key: "SaveOnceKey",
    ) -> None:
        tx.append((key, decision, draft.data))


def _outage():
    raise RuntimeError("Synthetic model outage")


@unittest.skipUnless(KIT, "Install aifw-langgraph for the review jobs")
class ReviewJobsTest(unittest.TestCase):
    def document_job(self, store, reader, models, saver):
        return document_job(
            lambda job_id: statement_source(),
            statement_type(),
            reader,
            models,
            store,
            store,
            saver,
        )

    def test_review_jobs_save_each_decision_once_through_the_protocol(self):
        store = MemoryReviewStore()
        saver = InMemorySaver()
        graph = self.document_job(store, CountingReader(), statement_models(), saver)
        states = {job: run_job(graph, job) for job in ("approved", "rejected")}
        reviews = {review.job_id: review for review in store.open_reviews()}
        self.assertEqual(set(reviews), {"approved", "rejected"})
        for job, state in states.items():
            self.assertEqual(state["draft_revision"], reviews[job].revision)
            with self.assertRaises(LookupError):
                store.staged(job, "check")

        approved = reviews["approved"]
        with ThreadPoolExecutor(max_workers=2) as team:
            approvals = list(
                team.map(
                    lambda by: store.record_decision(
                        approved.review_id, approved.revision, "approve", by
                    ),
                    ("synthetic-reviewer-1", "synthetic-reviewer-2"),
                )
            )
        self.assertEqual(approvals[0], approvals[1])
        rejected = reviews["rejected"]
        rejection = store.record_decision(
            rejected.review_id, rejected.revision, "reject", "synthetic-reviewer-1"
        )

        finalize = finalize_job(store, DecisionLog(), saver)
        with ThreadPoolExecutor(max_workers=2) as team:
            list(team.map(lambda _: dispatch_pending(store, finalize), range(2)))
        self.assertCountEqual(
            store.ledger,
            [
                (approvals[0], "approve", STATEMENT),
                (rejection, "reject", STATEMENT),
            ],
        )
        self.assertEqual(store.pending_decisions(), [])

    def test_retry_after_a_failed_selection_does_not_read_again(self):
        store = MemoryReviewStore()
        saver = InMemorySaver()
        reader = CountingReader()
        failing = load_installation(
            SETTINGS / "replay.toml",
            secrets={},
            replay={"documents.extract": _outage},
        ).models
        with self.assertRaises(RuntimeError):
            run_job(self.document_job(store, reader, failing, saver), "job")
        state = run_job(
            self.document_job(store, reader, statement_models(), saver), "job"
        )
        self.assertEqual(reader.calls, 1)
        self.assertEqual(state["draft_revision"], store.open_reviews()[0].revision)


if __name__ == "__main__":
    unittest.main()
