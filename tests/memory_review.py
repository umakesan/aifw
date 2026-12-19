"""A product's review list and step staging kept in memory."""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, TypeVar

from pydantic import BaseModel
from quest_framework_langgraph import (
    Decision,
    DecisionId,
    DraftRevision,
    Finalizer,
    ReviewId,
    ReviewItem,
    SaveOnceKey,
    load_draft,
)

from quest_framework.documents import Draft

F = TypeVar("F", bound=BaseModel)
Entry = tuple[SaveOnceKey, Decision, Any]


@dataclass
class _Saved:
    item: ReviewItem
    document_type: str
    payload: str
    status: str


class MemoryReviewStore:
    """`ReviewStore[list[Entry]]` and `Staging`; the transaction is a list
    of ledger entries that joins the ledger when the finalizer returns."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.drafts: dict[str, _Saved] = {}
        self.decisions: dict[DecisionId, tuple[str, Decision]] = {}
        self.actors: dict[DecisionId, str] = {}
        self.outbox: dict[DecisionId, bool] = {}
        self.finalized: set[SaveOnceKey] = set()
        self.claimed: set[DecisionId] = set()
        self.steps: dict[tuple[str, str], str] = {}
        self.ledger: list[Entry] = []

    def save_draft(self, job_id: str, draft: Draft[Any]) -> DraftRevision:
        payload = draft.model_dump_json()
        revision = DraftRevision(sha256(payload.encode()).hexdigest())
        item = ReviewItem(ReviewId("review-" + job_id), revision, job_id)
        with self.lock:
            saved = self.drafts.setdefault(
                job_id, _Saved(item, draft.document_type, payload, draft.mark.status)
            )
            if saved.item.revision != revision:
                raise ValueError("Job already has a different draft revision")
            if draft.mark.status == "approved_automatically":
                key = DecisionId(f"{item.review_id}:{revision}")
                self.decisions.setdefault(key, (job_id, "approve"))
                self.actors.setdefault(key, "system")
                self.outbox.setdefault(key, False)
        return revision

    def open_reviews(self) -> list[ReviewItem]:
        with self.lock:
            return [
                saved.item
                for saved in self.drafts.values()
                if saved.status == "needs_check"
            ]

    def record_decision(
        self, review_id: ReviewId, revision: DraftRevision, decision: Decision, by: str
    ) -> DecisionId:
        key = DecisionId(f"{review_id}:{revision}")
        with self.lock:
            saved = next(
                (s for s in self.drafts.values() if s.item.review_id == review_id),
                None,
            )
            if saved is None or saved.item.revision != revision:
                raise LookupError("Unknown draft revision")
            if key in self.decisions:
                if self.decisions[key][1] != decision:
                    raise ValueError("This draft already has the opposite decision")
                return key
            if saved.status != "needs_check":
                raise ValueError("Draft is not waiting for review")
            self.decisions[key] = (saved.item.job_id, decision)
            self.actors[key] = by
            self.outbox[key] = False
            saved.status = decision
        return key

    def pending_decisions(self, document_type: str) -> list[DecisionId]:
        with self.lock:
            return [
                key
                for key, done in self.outbox.items()
                if not done
                and self.drafts[self.decisions[key][0]].document_type == document_type
            ]

    @contextmanager
    def claim(self, decision_id: DecisionId) -> Iterator[bool]:
        with self.lock:
            held = decision_id not in self.claimed and not self.outbox[decision_id]
            if held:
                self.claimed.add(decision_id)
        try:
            yield held
        finally:
            if held:
                with self.lock:
                    self.claimed.discard(decision_id)

    def finalize(
        self, decision_id: DecisionId, finalizer: Finalizer[F, list[Entry]]
    ) -> bool:
        key = SaveOnceKey(decision_id)
        with self.lock:
            job_id, decision = self.decisions[decision_id]
            if self.outbox[decision_id] or key in self.finalized:
                return False
            draft = load_draft(finalizer.document_type, self.drafts[job_id].payload)
            tx: list[Entry] = []
            finalizer.finalize(tx, draft, decision, key)
            self.ledger.extend(tx)
            self.finalized.add(key)
        return True

    def mark_dispatched(self, decision_id: DecisionId) -> None:
        with self.lock:
            self.outbox[decision_id] = True

    def stage(self, job_id: str, step: str, payload: str) -> None:
        with self.lock:
            self.steps[job_id, step] = payload

    def staged(self, job_id: str, step: str) -> str:
        with self.lock:
            if (job_id, step) not in self.steps:
                raise LookupError("No staged output for this job step")
            return self.steps[job_id, step]

    def drop_staged(self, job_id: str) -> None:
        with self.lock:
            for key in [key for key in self.steps if key[0] == job_id]:
                del self.steps[key]
