"""Optional durable work for applications that use the framework.

Job state holds only the job id and the draft revision. Customer content
stays in the product's own storage: sources and call records are loaded by
job id, and step output goes to the product's `Staging`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, TypedDict, TypeVar, cast

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy
from pydantic import BaseModel, ConfigDict, TypeAdapter

from quest_framework.core.contracts import Proof, Scope
from quest_framework.core.failures import ModelOutputInvalid, StepFailed, StepFailure
from quest_framework.core.models import ModelRouter
from quest_framework.core.usage import LimitReached
from quest_framework.documents import DocumentType, Reader, SourceRef
from quest_framework.documents.extraction import Candidates, form_draft, select_fields
from quest_framework.documents.readers import ReaderError
from quest_framework.knowledge import ApprovedSource, Knowledge
from quest_framework.policy import PolicyDenied
from quest_framework.voice import CallPlan, CallRecord, call_notes
from quest_framework_langgraph.store import (
    Decision,
    DecisionId,
    DraftRevision,
    Finalizer,
    PostgresReviewStore,
    PostgresTx,
    ReviewId,
    ReviewItem,
    ReviewStore,
    SaveOnceKey,
    Staging,
    load_draft,
)

__all__ = [
    "Decision",
    "DecisionId",
    "DraftRevision",
    "Finalizer",
    "IndexSource",
    "JobState",
    "PostgresReviewStore",
    "PostgresTx",
    "ReviewId",
    "ReviewItem",
    "ReviewStore",
    "SaveOnceKey",
    "Staging",
    "StepFailed",
    "call_notes_job",
    "checkpointer",
    "dispatch_pending",
    "document_job",
    "finalize_job",
    "load_draft",
    "reindex_job",
    "retrying_job",
    "run_job",
]

F = TypeVar("F", bound=BaseModel)
Tx = TypeVar("Tx")


class JobState(TypedDict, total=False):
    job_id: str
    draft_revision: DraftRevision


Step = Callable[[str], JobState | None]
Job = CompiledStateGraph[JobState, None, JobState, JobState]


class _SourceBinding(BaseModel):
    """The identity of the source a job read: reference, type, class and bytes."""

    model_config = ConfigDict(frozen=True)

    reference: str
    media_type: str
    data_class: str
    sha256: str

    @classmethod
    def of(cls, source: SourceRef) -> "_SourceBinding":
        return cls(
            reference=source.reference,
            media_type=source.media_type,
            data_class=source.data_class,
            sha256=sha256(source.payload).hexdigest(),
        )


class _Bound(BaseModel):
    """A step's staged output with the binding of the source it came from."""

    binding: _SourceBinding
    payload: str


_LOCATIONS: TypeAdapter[tuple[Proof, ...]] = TypeAdapter(tuple[Proof, ...])


@dataclass(frozen=True)
class IndexSource:
    source: SourceRef
    approval: ApprovedSource
    scope: Scope


def checkpointer(dsn: str):
    """Open a PostgresSaver on the product's own connection string."""
    return PostgresSaver.from_conn_string(dsn)


def _retryable(error: Exception) -> bool:
    return isinstance(error, StepFailed) and error.retryable


def _failure(error: Exception) -> StepFailed:
    """A content-free stand-in for any step error.

    LangGraph writes a failed task's error into the checkpoint, so the
    original error, which may quote customer text, never leaves the step.
    """
    if isinstance(error, StepFailed):
        return StepFailed(error.kind, retryable=error.retryable)
    kind: StepFailure
    if isinstance(error, PolicyDenied):
        kind = "policy_denied"
    elif isinstance(error, LimitReached):
        kind = "limit_reached"
    elif isinstance(error, ModelOutputInvalid):
        kind = "model_output_invalid"
    elif isinstance(error, (ConnectionError, TimeoutError, httpx.TransportError)):
        return StepFailed("transient", retryable=True)
    elif isinstance(error, ReaderError):
        if error.transient:
            return StepFailed("transient", retryable=True)
        kind = "reader_failed"
    else:
        kind = "failed"
    return StepFailed(kind)


def _content_free(operation: Step, job_id: str) -> JobState:
    failure: StepFailed
    try:
        return operation(job_id) or {}
    except Exception as error:  # noqa: BLE001 - every error is translated
        failure = _failure(error)
    # Raised outside the handler, so it carries no cause or context.
    raise failure


def retrying_job(steps: Sequence[tuple[str, Step]], saver: BaseCheckpointSaver) -> Job:
    """Run steps in order, each retried and checkpointed by job id.

    A failing step raises `StepFailed`, with a fixed code and no source text.
    """
    if not steps:
        raise ValueError("A long job needs at least one step")
    graph = StateGraph(JobState)
    previous = START
    for name, step in steps:

        def run(state: JobState, operation: Step = step) -> JobState:
            return _content_free(operation, state["job_id"])

        graph.add_node(
            name, run, retry_policy=RetryPolicy(max_attempts=3, retry_on=_retryable)
        )
        graph.add_edge(previous, name)
        previous = name
    graph.add_edge(previous, END)
    return graph.compile(checkpointer=saver)


def _save_steps(
    doc_type: DocumentType[F],
    store: ReviewStore[Any],
    staging: Staging,
    staged_draft: Callable[[str], str],
) -> list[tuple[str, Step]]:
    """Clear staging in its own step, so a restart of `save` still finds the draft.

    `staged_draft` loads the draft to save, and checks it on every save
    attempt, including a restart.
    """

    def save(job_id: str) -> JobState:
        draft = load_draft(doc_type, staged_draft(job_id))
        return {"draft_revision": store.save_draft(job_id, draft)}

    return [("save", save), ("clear", staging.drop_staged)]


def document_job(
    sources: Callable[[str], SourceRef],
    doc_type: DocumentType[F],
    reader: Reader,
    models: ModelRouter,
    store: ReviewStore[Any],
    staging: Staging,
    saver: BaseCheckpointSaver,
) -> Job:
    """Read, select, check and save a job's document for review.

    `sources` loads the job's document from the product's storage. Each step
    stages its output with the binding of the source it came from. A step
    that loads a different source, or staged output from another, fails with
    `source_changed` before any model call or save, so a draft is saved only
    for the source its locations and candidates were read from.
    """

    def stage(job_id: str, step: str, source: SourceRef, payload: str) -> None:
        bound = _Bound(binding=_SourceBinding.of(source), payload=payload)
        staging.stage(job_id, step, bound.model_dump_json())

    def staged(job_id: str, step: str, source: SourceRef) -> str:
        """A step's output, only while it came from the job's current source."""
        bound = _Bound.model_validate_json(staging.staged(job_id, step))
        if bound.binding != _SourceBinding.of(source):
            raise StepFailed("source_changed")
        return bound.payload

    def located(job_id: str, source: SourceRef) -> tuple[Proof, ...]:
        return _LOCATIONS.validate_json(staged(job_id, "read", source))

    def read(job_id: str) -> None:
        source = sources(job_id)
        locations = tuple(reader.read(source))
        stage(job_id, "read", source, _LOCATIONS.dump_json(locations).decode())

    def select(job_id: str) -> None:
        source = sources(job_id)
        candidates = select_fields(
            source, doc_type, located(job_id, source), models, "documents.extract"
        )
        stage(job_id, "select", source, candidates.model_dump_json())

    def check(job_id: str) -> None:
        source = sources(job_id)
        locations = located(job_id, source)
        candidates = Candidates.model_validate_json(staged(job_id, "select", source))
        draft = form_draft(source, doc_type, locations, candidates)
        stage(job_id, "check", source, draft.model_dump_json())

    return retrying_job(
        [
            ("read", read),
            ("select", select),
            ("check", check),
            *_save_steps(
                doc_type,
                store,
                staging,
                lambda job_id: staged(job_id, "check", sources(job_id)),
            ),
        ],
        saver,
    )


def call_notes_job(
    records: Callable[[str], CallRecord],
    plan: CallPlan[F],
    models: ModelRouter,
    store: ReviewStore[Any],
    staging: Staging,
    saver: BaseCheckpointSaver,
) -> Job:
    """Turn a finished call into notes and save them for review.

    `records` loads the job's call record from the product's storage.
    """

    def notes(job_id: str) -> None:
        draft = call_notes(records(job_id), plan, models)
        staging.stage(job_id, "notes", draft.model_dump_json())

    return retrying_job(
        [
            ("notes", notes),
            *_save_steps(
                plan.goals,
                store,
                staging,
                lambda job_id: staging.staged(job_id, "notes"),
            ),
        ],
        saver,
    )


def reindex_job(
    knowledge: Knowledge,
    sources: Sequence[IndexSource],
    reader: Reader,
    saver: BaseCheckpointSaver,
) -> Job:
    """Add each approved source to the index under its model and revision."""

    def add(entry: IndexSource) -> Step:
        def run(job_id: str) -> None:
            knowledge.add_source(entry.source, entry.approval, entry.scope, reader)

        return run

    return retrying_job(
        [(f"source_{number}", add(entry)) for number, entry in enumerate(sources, 1)],
        saver,
    )


def finalize_job(
    store: ReviewStore[Tx], finalizer: Finalizer[F, Tx], saver: BaseCheckpointSaver
) -> Job:
    def finalize(job_id: str) -> None:
        store.finalize(DecisionId(job_id), finalizer)

    return retrying_job([("finalize", finalize)], saver)


def run_job(graph: Job, job_id: str) -> JobState:
    """Start the job, carry on from its last step, or return its result."""
    config: RunnableConfig = {"configurable": {"thread_id": job_id}}
    current = graph.get_state(config)
    if current.next:
        result = graph.invoke(None, config=config, durability="sync")
    elif current.values:
        result = current.values
    else:
        result = graph.invoke({"job_id": job_id}, config=config, durability="sync")
    return cast(JobState, result)


def dispatch_pending(
    store: ReviewStore[Any], graph: Job, document_type: DocumentType[Any]
) -> int:
    """Run the finalize job for each pending decision this dispatcher holds.

    `document_type` is the finalizer's document type; decisions on drafts of
    another type wait for that type's dispatcher.
    """
    dispatched = 0
    for decision_id in store.pending_decisions(document_type.name):
        with store.claim(decision_id) as held:
            if not held:
                continue
            run_job(graph, decision_id)
            store.mark_dispatched(decision_id)
            dispatched += 1
    return dispatched
