"""Run the kit's review jobs against an in-memory product store."""

import datetime
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib.util import find_spec
from typing import Any
from unittest.mock import patch

from examples.banking_statement import (
    STATEMENT_LINES,
    Statement,
    Transaction,
    statement_models,
    statement_source,
    statement_type,
)
from examples.kannada_call import CALLER, Feedback, note_models, plan
from examples.replay import SETTINGS
from quest_framework.core.contracts import PageQuote
from quest_framework.core.settings import load_installation
from quest_framework.documents import DocumentType, Draft, SourceRef
from quest_framework.documents.extraction import Candidates
from quest_framework.voice import CallRecord, Turn

KIT = find_spec("quest_framework_langgraph") is not None
if KIT:
    from langgraph.checkpoint.memory import InMemorySaver
    from memory_review import Entry, MemoryReviewStore
    from quest_framework_langgraph import (
        Decision,
        SaveOnceKey,
        call_notes_job,
        dispatch_pending,
        document_job,
        finalize_job,
        run_job,
    )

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


STATEMENTS = statement_type().name
NOTES = plan().goals.name
CALL = CallRecord(
    session_id="synthetic-session",
    mode="step",
    ended="caller_hung_up",
    turns=(Turn(speaker="caller", start_ms=400, end_ms=900, text=CALLER),),
)


@dataclass(frozen=True)
class DecisionLog:
    """A product finalizer that records each decision with its typed data."""

    document_type: DocumentType[Any] = field(default_factory=statement_type)

    def finalize(
        self,
        tx: list["Entry"],
        draft: Draft[Any],
        decision: "Decision",
        key: "SaveOnceKey",
    ) -> None:
        tx.append((key, decision, draft.data))


def _outage():
    raise RuntimeError("Synthetic model outage")


@unittest.skipUnless(KIT, "Install quest-framework-langgraph for the review jobs")
class ReviewJobsTest(unittest.TestCase):
    def document_job(self, store, reader, models, saver, mode="all"):
        return document_job(
            lambda job_id: statement_source(),
            statement_type(mode),
            reader,
            models,
            store,
            store,
            saver,
        )

    def dispatch_twice(self, store, log: DecisionLog, saver) -> None:
        """Run two dispatchers of the log's document type at once."""
        graph = finalize_job(store, log, saver)
        with ThreadPoolExecutor(max_workers=2) as team:
            list(
                team.map(
                    lambda _: dispatch_pending(store, graph, log.document_type),
                    range(2),
                )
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

        self.dispatch_twice(store, DecisionLog(), saver)
        self.assertCountEqual(
            store.ledger,
            [
                (approvals[0], "approve", STATEMENT),
                (rejection, "reject", STATEMENT),
            ],
        )
        self.assertEqual(store.pending_decisions(STATEMENTS), [])

    def test_auto_approved_statement_reaches_the_ledger_once(self):
        store = MemoryReviewStore()
        saver = InMemorySaver()

        def save(job_id: str, mode: str, saver=saver) -> None:
            graph = self.document_job(
                store, CountingReader(), statement_models(), saver, mode
            )
            run_job(graph, job_id)

        def dispatch() -> None:
            self.dispatch_twice(store, DecisionLog(), saver)

        save("clean", "flagged_only")
        save("checked", "all")
        self.assertEqual(
            [review.job_id for review in store.open_reviews()], ["checked"]
        )
        self.assertEqual(list(store.actors.values()), ["system"])
        dispatch()
        save("clean", "flagged_only", InMemorySaver())
        self.assertEqual(store.pending_decisions(STATEMENTS), [])
        self.assertEqual(
            [entry[1:] for entry in store.ledger], [("approve", STATEMENT)]
        )

        [checked] = store.open_reviews()
        decision = store.record_decision(
            checked.review_id, checked.revision, "approve", "synthetic-reviewer-1"
        )
        self.assertEqual(store.actors[decision], "synthetic-reviewer-1")
        dispatch()
        self.assertEqual(store.ledger[1:], [(decision, "approve", STATEMENT)])

    def test_statement_and_call_note_dispatchers_share_one_store(self):
        store = MemoryReviewStore()
        saver = InMemorySaver()
        statements = DecisionLog()
        notes = DecisionLog(plan().goals)

        def save_statement(job_id: str) -> None:
            graph = self.document_job(
                store, CountingReader(), statement_models(), saver, "flagged_only"
            )
            run_job(graph, job_id)

        def save_note(job_id: str) -> None:
            graph = call_notes_job(
                lambda job_id: CALL, plan(), note_models(), store, store, saver
            )
            run_job(graph, job_id)

        def dispatch(log: DecisionLog) -> int:
            graph = finalize_job(store, log, saver)
            return dispatch_pending(store, graph, log.document_type)

        def ledger() -> list[Any]:
            return [entry[1:] for entry in store.ledger]

        save_statement("statement-1")
        save_note("call-1")
        self.assertEqual(dispatch(statements), 1)
        self.assertEqual(ledger(), [("approve", STATEMENT)])
        self.assertEqual(len(store.pending_decisions(NOTES)), 1)

        save_statement("statement-2")
        self.assertEqual(dispatch(notes), 1)
        self.assertEqual(
            ledger(),
            [("approve", STATEMENT), ("approve", Feedback(teacher="ಕಿರಣ"))],
        )
        self.assertEqual(len(store.pending_decisions(STATEMENTS)), 1)
        self.assertEqual(store.pending_decisions(NOTES), [])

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

    def test_a_source_changed_between_steps_is_refused_before_the_model(self):
        from dataclasses import replace

        from quest_framework_langgraph import StepFailed

        from examples.replay import recorded

        original = statement_source()
        failure = StepFailed("Groceries 100.00")  # type: ignore[arg-type]
        self.assertEqual((failure.kind, str(failure)), ("failed", "failed"))
        changes = {
            "data class": replace(original, data_class="medical_record"),
            "payload": replace(original, payload=original.payload + b" "),
            "media type": replace(original, media_type="image/png"),
        }
        for label, changed in changes.items():
            with self.subTest(label):
                loads = iter([original, changed, changed])
                calls: list[str] = []

                def build(calls=calls):
                    calls.append("model")
                    return recorded(Candidates, {"fields": {}})()

                models = load_installation(
                    SETTINGS / "replay.toml",
                    secrets={},
                    replay={"documents.extract": build},
                ).models
                graph = document_job(
                    lambda job_id, loads=loads: next(loads),
                    statement_type(),
                    CountingReader(),
                    models,
                    MemoryReviewStore(),
                    MemoryReviewStore(),
                    InMemorySaver(),
                )
                with self.assertRaises(StepFailed) as failure:
                    run_job(graph, "job")
                self.assertEqual(failure.exception.kind, "source_changed")
                self.assertEqual(calls, [])

    def test_a_source_changed_before_the_save_is_refused(self):
        from dataclasses import replace

        from quest_framework_langgraph import StepFailed

        original = statement_source()
        changed = replace(original, payload=original.payload + b" ")
        loads = iter([original, original, original, changed])
        store = MemoryReviewStore()
        graph = document_job(
            lambda job_id: next(loads),
            statement_type(),
            CountingReader(),
            statement_models(),
            store,
            store,
            InMemorySaver(),
        )
        with self.assertRaises(StepFailed) as failure:
            run_job(graph, "job")
        self.assertEqual(failure.exception.kind, "source_changed")
        self.assertEqual(store.open_reviews(), [])

    def test_a_draft_staged_for_an_older_read_is_not_saved(self):
        from dataclasses import replace

        from quest_framework_langgraph import StepFailed

        original = statement_source()
        current = [original]
        store = MemoryReviewStore()

        def job(saver):
            return document_job(
                lambda job_id: current[0],
                statement_type(),
                CountingReader(),
                statement_models(),
                store,
                staging,
                saver,
            )

        class SecondWorker(MemoryReviewStore):
            """After the first worker stages its draft, a second worker for the
            same job reads the source, which has changed meanwhile."""

            def stage(self, job_id: str, step: str, payload: str) -> None:
                super().stage(job_id, step, payload)
                if step == "check" and current[0] is original:
                    current[0] = replace(original, payload=original.payload + b" ")
                    job(InMemorySaver()).invoke(
                        {"job_id": job_id},
                        {"configurable": {"thread_id": job_id}},
                        interrupt_after=["read"],
                    )

        staging = SecondWorker()
        with self.assertRaises(StepFailed) as failure:
            run_job(job(InMemorySaver()), "job")
        self.assertEqual(failure.exception.kind, "source_changed")
        self.assertEqual(store.open_reviews(), [])

    def test_a_transient_reader_failure_is_retried_and_a_rejection_is_not(self):
        from quest_framework_langgraph import StepFailed

        from quest_framework.documents.readers import ReaderError

        class FailsOnce(CountingReader):
            def __init__(self, transient: bool) -> None:
                super().__init__()
                self.transient = transient

            def read(self, source):
                if self.calls == 0:
                    self.calls += 1
                    raise ReaderError("Datalab failed", transient=self.transient)
                return super().read(source)

        retried = FailsOnce(transient=True)
        store = MemoryReviewStore()
        graph = self.document_job(store, retried, statement_models(), InMemorySaver())
        with patch("time.sleep"):
            state = run_job(graph, "job")
        self.assertEqual(retried.calls, 2)
        self.assertEqual(state["draft_revision"], store.open_reviews()[0].revision)

        rejected = FailsOnce(transient=False)
        graph = self.document_job(
            MemoryReviewStore(), rejected, statement_models(), InMemorySaver()
        )
        with self.assertRaises(StepFailed) as failure:
            run_job(graph, "job")
        self.assertEqual(failure.exception.kind, "reader_failed")
        self.assertEqual(rejected.calls, 1)


if __name__ == "__main__":
    unittest.main()
