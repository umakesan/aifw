"""The product's review list, its step staging and a Postgres reference store."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from hashlib import blake2b, sha256
from typing import Any, Literal, NewType, Protocol, TypeVar

from psycopg import Connection, connect
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb
from pydantic import BaseModel, TypeAdapter

from quest_framework._migration import require_renamed_tables
from quest_framework.documents import DocumentType, Draft
from quest_framework.documents.readers import Conversion

F = TypeVar("F", bound=BaseModel)
Tx_co = TypeVar("Tx_co", covariant=True)
Tx_contra = TypeVar("Tx_contra", contravariant=True)

ReviewId = NewType("ReviewId", str)
DraftRevision = NewType("DraftRevision", str)
DecisionId = NewType("DecisionId", str)
SaveOnceKey = NewType("SaveOnceKey", str)
Decision = Literal["approve", "reject"]
PostgresTx = Connection[TupleRow]

_DECISION: TypeAdapter[Decision] = TypeAdapter(Decision)


@dataclass(frozen=True)
class ReviewItem:
    review_id: ReviewId
    revision: DraftRevision
    job_id: str


class Finalizer(Protocol[F, Tx_contra]):
    """The product's last step for one document type, e.g. a ledger write.

    It runs once per decision, inside the store's transaction `tx`, which also
    holds the save-once key.
    """

    @property
    def document_type(self) -> DocumentType[F]: ...

    def finalize(
        self, tx: Tx_contra, draft: Draft[F], decision: Decision, key: SaveOnceKey
    ) -> None: ...


class ReviewStore(Protocol[Tx_co]):
    """The product's review list and decision outbox.

    `Tx_co` is the transaction handle the store gives its finalizers.
    """

    def save_draft(self, job_id: str, draft: Draft[Any]) -> DraftRevision:
        """Save the job's draft; saving the same draft again changes nothing.

        A draft marked `approved_automatically` gets an `approve` decision by
        `system` and its outbox row in the same transaction, so it reaches the
        finalizer without a person. Raise ValueError when the job already has
        a different draft.
        """

    def open_reviews(self) -> list[ReviewItem]:
        """List the drafts that wait for a person."""

    def record_decision(
        self, review_id: ReviewId, revision: DraftRevision, decision: Decision, by: str
    ) -> DecisionId:
        """Save the decision and its outbox row in one transaction."""

    def pending_decisions(self, document_type: str) -> list[DecisionId]:
        """List the undispatched decisions on drafts of this document type."""

    def claim(self, decision_id: DecisionId) -> AbstractContextManager[bool]:
        """Hold a pending decision for one dispatcher; yield False if not held."""

    def finalize(self, decision_id: DecisionId, finalizer: Finalizer[F, Tx_co]) -> bool:
        """Run the finalizer once per decision; False when it already ran."""

    def mark_dispatched(self, decision_id: DecisionId) -> None: ...


class Staging(Protocol):
    """Product-owned storage for a job's intermediate step output.

    Step output is customer content, so it stays here and never in a
    checkpoint. `stage` replaces the output of a step that runs again.
    """

    def stage(self, job_id: str, step: str, payload: str) -> None: ...

    def staged(self, job_id: str, step: str) -> str:
        """Return the step's output, or raise LookupError."""

    def drop_staged(self, job_id: str) -> None: ...


def _decision_id(review_id: ReviewId, revision: DraftRevision) -> DecisionId:
    return DecisionId(sha256(f"{review_id}:{revision}".encode()).hexdigest())


def _add_decision(
    db: PostgresTx,
    key: DecisionId,
    review_id: ReviewId,
    revision: DraftRevision,
    decision: Decision,
    by: str,
) -> None:
    db.execute(
        """
        INSERT INTO quest_product_decisions VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (decision_id) DO NOTHING
        """,
        (key, review_id, revision, decision, by),
    )
    db.execute(
        """
        INSERT INTO quest_product_outbox (decision_id) VALUES (%s)
        ON CONFLICT (decision_id) DO NOTHING
        """,
        (key,),
    )


def load_draft(document_type: DocumentType[F], payload: str) -> Draft[F]:
    """Parse a stored draft as the given document type."""
    schema: type[Draft[F]] = Draft[document_type.fields]  # type: ignore[name-defined]
    draft = schema.model_validate_json(payload)
    if draft.document_type != document_type.name:
        raise ValueError("Draft belongs to a different document type")
    return draft


class PostgresReviewStore(ReviewStore[PostgresTx]):
    """Reference `ReviewStore[PostgresTx]`, `Staging` and Datalab `Conversions`
    in the product database."""

    def __init__(self, dsn: str):
        self.dsn = dsn

    def setup(self) -> None:
        with connect(self.dsn) as db:
            require_renamed_tables(
                db,
                (
                    "product_drafts",
                    "product_decisions",
                    "product_outbox",
                    "product_finalized",
                    "product_conversions",
                    "product_staging",
                ),
            )
            db.execute("""
                CREATE TABLE IF NOT EXISTS quest_product_drafts (
                    job_id text PRIMARY KEY,
                    review_id text UNIQUE NOT NULL,
                    revision text NOT NULL,
                    payload jsonb NOT NULL,
                    review_status text NOT NULL
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS quest_product_decisions (
                    decision_id text PRIMARY KEY,
                    review_id text UNIQUE NOT NULL REFERENCES quest_product_drafts(review_id),
                    revision text NOT NULL,
                    outcome text NOT NULL,
                    reviewer text NOT NULL
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS quest_product_outbox (
                    decision_id text PRIMARY KEY REFERENCES quest_product_decisions(decision_id),
                    done boolean NOT NULL DEFAULT false
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS quest_product_finalized (
                    save_once_key text PRIMARY KEY
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS quest_product_conversions (
                    conversion_key text PRIMARY KEY,
                    status_link text
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS quest_product_staging (
                    job_id text NOT NULL,
                    step text NOT NULL,
                    payload text NOT NULL,
                    PRIMARY KEY (job_id, step)
                )
                """)

    def save_draft(self, job_id: str, draft: Draft[Any]) -> DraftRevision:
        review_id = ReviewId(sha256(job_id.encode()).hexdigest())
        revision = DraftRevision(sha256(draft.model_dump_json().encode()).hexdigest())
        with connect(self.dsn) as db:
            db.execute(
                """
                INSERT INTO quest_product_drafts (job_id, review_id, revision, payload, review_status)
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
                "SELECT revision FROM quest_product_drafts WHERE job_id = %s", (job_id,)
            ).fetchone()
            if current is None or current[0] != revision:
                raise ValueError("Job already has a different draft revision")
            if draft.mark.status == "approved_automatically":
                key = _decision_id(review_id, revision)
                _add_decision(db, key, review_id, revision, "approve", "system")
        return revision

    def open_reviews(self) -> list[ReviewItem]:
        with connect(self.dsn) as db:
            rows = db.execute("""
                SELECT review_id, revision, job_id
                FROM quest_product_drafts
                WHERE review_status = 'needs_check'
                ORDER BY job_id
                """).fetchall()
        return [
            ReviewItem(ReviewId(review_id), DraftRevision(revision), job_id)
            for review_id, revision, job_id in rows
        ]

    def record_decision(
        self, review_id: ReviewId, revision: DraftRevision, decision: Decision, by: str
    ) -> DecisionId:
        if decision not in {"approve", "reject"} or not by.strip():
            raise ValueError("Approval or rejection and a reviewer are required")
        key = _decision_id(review_id, revision)
        with connect(self.dsn) as db:
            draft = db.execute(
                """
                SELECT revision, review_status FROM quest_product_drafts
                WHERE review_id = %s FOR UPDATE
                """,
                (review_id,),
            ).fetchone()
            if draft is None or draft[0] != revision:
                raise LookupError("Unknown draft revision")
            previous = db.execute(
                "SELECT outcome FROM quest_product_decisions WHERE decision_id = %s",
                (key,),
            ).fetchone()
            if previous:
                if previous[0] != decision:
                    raise ValueError("This draft already has the opposite decision")
                return key
            if draft[1] != "needs_check":
                raise ValueError("Draft is not waiting for review")
            _add_decision(db, key, review_id, revision, decision, by)
            db.execute(
                "UPDATE quest_product_drafts SET review_status = %s WHERE review_id = %s",
                (decision, review_id),
            )
        return key

    def pending_decisions(self, document_type: str) -> list[DecisionId]:
        with connect(self.dsn) as db:
            rows = db.execute(
                """
                SELECT decision_id
                FROM quest_product_outbox outbox
                JOIN quest_product_decisions decision USING (decision_id)
                JOIN quest_product_drafts draft USING (review_id)
                WHERE NOT outbox.done AND draft.payload->>'document_type' = %s
                ORDER BY decision_id
                """,
                (document_type,),
            ).fetchall()
        return [DecisionId(row[0]) for row in rows]

    @contextmanager
    def claim(self, decision_id: DecisionId) -> Iterator[bool]:
        """Hold a session advisory lock; closing the connection releases it."""
        lock = int.from_bytes(
            blake2b(decision_id.encode(), digest_size=8).digest(), "big", signed=True
        )
        with connect(self.dsn, autocommit=True) as db:
            held = db.execute("SELECT pg_try_advisory_lock(%s)", (lock,)).fetchone()
            pending = db.execute(
                "SELECT NOT done FROM quest_product_outbox WHERE decision_id = %s",
                (decision_id,),
            ).fetchone()
            yield bool(held and held[0] and pending and pending[0])

    def finalize(
        self, decision_id: DecisionId, finalizer: Finalizer[F, PostgresTx]
    ) -> bool:
        with connect(self.dsn) as db:
            row = db.execute(
                """
                SELECT outbox.done, decision.outcome, draft.payload::text
                FROM quest_product_outbox outbox
                JOIN quest_product_decisions decision USING (decision_id)
                JOIN quest_product_drafts draft USING (review_id)
                WHERE decision_id = %s FOR UPDATE OF outbox
                """,
                (decision_id,),
            ).fetchone()
            if row is None:
                raise LookupError("Unknown decision")
            done, outcome, payload = row
            if done:
                return False
            key = SaveOnceKey(decision_id)
            inserted = db.execute(
                """
                INSERT INTO quest_product_finalized (save_once_key) VALUES (%s)
                ON CONFLICT DO NOTHING RETURNING save_once_key
                """,
                (key,),
            ).fetchone()
            if inserted is None:
                return False
            finalizer.finalize(
                db,
                load_draft(finalizer.document_type, payload),
                _DECISION.validate_python(outcome),
                key,
            )
        return True

    def mark_dispatched(self, decision_id: DecisionId) -> None:
        with connect(self.dsn) as db:
            db.execute(
                "UPDATE quest_product_outbox SET done = true WHERE decision_id = %s",
                (decision_id,),
            )

    def stage(self, job_id: str, step: str, payload: str) -> None:
        with connect(self.dsn) as db:
            db.execute(
                """
                INSERT INTO quest_product_staging (job_id, step, payload) VALUES (%s, %s, %s)
                ON CONFLICT (job_id, step) DO UPDATE SET payload = excluded.payload
                """,
                (job_id, step, payload),
            )

    def staged(self, job_id: str, step: str) -> str:
        with connect(self.dsn) as db:
            row = db.execute(
                "SELECT payload FROM quest_product_staging WHERE job_id = %s AND step = %s",
                (job_id, step),
            ).fetchone()
        if row is None:
            raise LookupError("No staged output for this job step")
        return str(row[0])

    def drop_staged(self, job_id: str) -> None:
        with connect(self.dsn) as db:
            db.execute("DELETE FROM quest_product_staging WHERE job_id = %s", (job_id,))

    def begin_conversion(self, key: str) -> Conversion:
        with connect(self.dsn) as db:
            created = db.execute(
                """
                INSERT INTO quest_product_conversions (conversion_key) VALUES (%s)
                ON CONFLICT DO NOTHING RETURNING conversion_key
                """,
                (key,),
            ).fetchone()
            if created is not None:
                return Conversion(new=True, link=None)
            row = db.execute(
                "SELECT status_link FROM quest_product_conversions"
                " WHERE conversion_key = %s",
                (key,),
            ).fetchone()
        # A key forgotten between the two statements is claimed again.
        if row is None:
            return self.begin_conversion(key)
        return Conversion(new=False, link=row[0])

    def record_conversion(self, key: str, link: str) -> None:
        with connect(self.dsn) as db:
            db.execute(
                "UPDATE quest_product_conversions SET status_link = %s"
                " WHERE conversion_key = %s",
                (link, key),
            )

    def forget_conversion(self, key: str) -> None:
        with connect(self.dsn) as db:
            db.execute(
                "DELETE FROM quest_product_conversions WHERE conversion_key = %s",
                (key,),
            )
