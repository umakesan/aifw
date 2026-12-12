"""Reference product-owned review store with transactional finalization."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, Protocol

from psycopg import Connection, connect
from psycopg.types.json import Jsonb

from aifw.documents import Draft

Decision = Literal["approve", "reject"]


@dataclass(frozen=True)
class ReviewItem:
    review_id: str
    revision: str
    job_id: str
    status: str


class ReviewStore(Protocol):
    def save_draft(self, job_id: str, draft: Draft) -> str: ...

    def open_reviews(self) -> list[ReviewItem]: ...

    def record_decision(
        self, review_id: str, revision: str, decision: Decision, by: str
    ) -> str: ...


Finalizer = Callable[[Connection, dict, str], None]


class PostgresReviewStore:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def setup(self) -> None:
        with connect(self.dsn) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS aifw_product_drafts (
                    job_id text PRIMARY KEY,
                    review_id text UNIQUE NOT NULL,
                    revision text NOT NULL,
                    payload jsonb NOT NULL,
                    review_status text NOT NULL
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS aifw_product_decisions (
                    decision_id text PRIMARY KEY,
                    review_id text UNIQUE NOT NULL REFERENCES aifw_product_drafts(review_id),
                    revision text NOT NULL,
                    outcome text NOT NULL,
                    reviewer text NOT NULL
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS aifw_product_outbox (
                    decision_id text PRIMARY KEY REFERENCES aifw_product_decisions(decision_id),
                    done boolean NOT NULL DEFAULT false
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS aifw_product_finalized (
                    save_once_key text PRIMARY KEY
                )
                """)

    def save_draft(self, job_id: str, draft: Draft) -> str:
        review_id = sha256(job_id.encode()).hexdigest()
        revision = sha256(draft.model_dump_json().encode()).hexdigest()
        with connect(self.dsn) as db:
            db.execute(
                """
                INSERT INTO aifw_product_drafts (job_id, review_id, revision, payload, review_status)
                VALUES (%s, %s, %s, %s, %s) ON CONFLICT (job_id) DO NOTHING
                """,
                (
                    job_id,
                    review_id,
                    revision,
                    Jsonb(draft.model_dump(mode="json")),
                    draft.mark.status,
                ),
            )
            current = db.execute(
                "SELECT revision FROM aifw_product_drafts WHERE job_id = %s", (job_id,)
            ).fetchone()
            if current is None or current[0] != revision:
                raise ValueError("Job already has a different draft revision")
        return revision

    def open_reviews(self) -> list[ReviewItem]:
        with connect(self.dsn) as db:
            rows = db.execute("""
                SELECT review_id, revision, job_id, review_status
                FROM aifw_product_drafts
                WHERE review_status = 'needs_check'
                ORDER BY job_id
                """).fetchall()
        return [ReviewItem(*row) for row in rows]

    def record_decision(
        self, review_id: str, revision: str, decision: Decision, by: str
    ) -> str:
        if decision not in {"approve", "reject"} or not by.strip():
            raise ValueError("Approval or rejection and a reviewer are required")
        key = sha256(f"{review_id}:{revision}".encode()).hexdigest()
        with connect(self.dsn) as db:
            draft = db.execute(
                """
                SELECT revision, review_status FROM aifw_product_drafts
                WHERE review_id = %s FOR UPDATE
                """,
                (review_id,),
            ).fetchone()
            if draft is None or draft[0] != revision:
                raise LookupError("Unknown draft revision")
            previous = db.execute(
                "SELECT outcome FROM aifw_product_decisions WHERE decision_id = %s",
                (key,),
            ).fetchone()
            if previous:
                if previous[0] != decision:
                    raise ValueError("This draft already has the opposite decision")
                return key
            if draft[1] != "needs_check":
                raise ValueError("Draft is not waiting for review")
            db.execute(
                "INSERT INTO aifw_product_decisions VALUES (%s, %s, %s, %s, %s)",
                (key, review_id, revision, decision, by),
            )
            db.execute(
                "INSERT INTO aifw_product_outbox (decision_id) VALUES (%s)", (key,)
            )
            db.execute(
                "UPDATE aifw_product_drafts SET review_status = %s WHERE review_id = %s",
                (decision, review_id),
            )
        return key

    def pending_decisions(self) -> list[str]:
        with connect(self.dsn) as db:
            rows = db.execute(
                "SELECT decision_id FROM aifw_product_outbox WHERE NOT done ORDER BY decision_id"
            ).fetchall()
        return [row[0] for row in rows]

    def finalize(self, decision_id: str, finalizer: Finalizer) -> bool:
        with connect(self.dsn) as db:
            row = db.execute(
                """
                SELECT outbox.done, decision.outcome, draft.payload
                FROM aifw_product_outbox outbox
                JOIN aifw_product_decisions decision USING (decision_id)
                JOIN aifw_product_drafts draft USING (review_id)
                WHERE decision_id = %s FOR UPDATE OF outbox
                """,
                (decision_id,),
            ).fetchone()
            if row is None:
                raise LookupError("Unknown decision")
            done, decision, payload = row
            if done:
                return False
            inserted = db.execute(
                """
                INSERT INTO aifw_product_finalized (save_once_key) VALUES (%s)
                ON CONFLICT DO NOTHING RETURNING save_once_key
                """,
                (decision_id,),
            ).fetchone()
            if inserted and decision == "approve":
                finalizer(db, payload, decision_id)
        return bool(inserted and decision == "approve")

    def mark_dispatched(self, decision_id: str) -> None:
        with connect(self.dsn) as db:
            db.execute(
                "UPDATE aifw_product_outbox SET done = true WHERE decision_id = %s",
                (decision_id,),
            )
