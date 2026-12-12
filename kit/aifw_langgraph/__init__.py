"""Optional durable work for applications that use the framework."""

from collections.abc import Callable, Sequence
from hashlib import blake2b
from typing import TypedDict

import httpx
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from psycopg import connect

from aifw.documents import Draft
from aifw_langgraph.store import Finalizer, PostgresReviewStore, ReviewStore

__all__ = [
    "PostgresReviewStore",
    "checkpointer",
    "dispatch_pending",
    "document_job",
    "finalize_job",
    "retrying_job",
    "run_job",
]


class JobState(TypedDict, total=False):
    job_id: str
    draft_revision: str


def checkpointer(dsn: str):
    """Open a PostgresSaver on the product's own connection string."""
    return PostgresSaver.from_conn_string(dsn)


def _retryable(error: Exception) -> bool:
    return isinstance(error, (ConnectionError, TimeoutError, httpx.TransportError))


def retrying_job(
    steps: Sequence[tuple[str, Callable[[str], None]]],
    saver: PostgresSaver,
):
    if not steps:
        raise ValueError("A long job needs at least one step")
    graph = StateGraph(JobState)
    last = START
    for name, step in steps:

        def run(state: JobState, operation=step) -> JobState:
            operation(state["job_id"])
            return {}

        graph.add_node(
            name, run, retry_policy=RetryPolicy(max_attempts=3, retry_on=_retryable)
        )
        graph.add_edge(last, name)
        last = name
    graph.add_edge(last, END)
    return graph.compile(checkpointer=saver)


def document_job(
    prepare_draft: Callable[[str], Draft],
    store: ReviewStore,
    saver: PostgresSaver,
):
    def prepare_and_save(state: JobState) -> JobState:
        job_id = state["job_id"]
        revision = store.save_draft(job_id, prepare_draft(job_id))
        return {"draft_revision": revision}

    graph = StateGraph(JobState)
    graph.add_node(
        "prepare_and_save",
        prepare_and_save,
        retry_policy=RetryPolicy(max_attempts=3, retry_on=_retryable),
    )
    graph.add_edge(START, "prepare_and_save")
    graph.add_edge("prepare_and_save", END)
    return graph.compile(checkpointer=saver)


def finalize_job(
    store: PostgresReviewStore, finalizer: Finalizer, saver: PostgresSaver
):
    def finalize(decision_id: str) -> None:
        store.finalize(decision_id, finalizer)

    return retrying_job([("finalize", finalize)], saver)


def run_job(graph, job_id: str):
    config = {"configurable": {"thread_id": job_id}}
    current = graph.get_state(config)
    if current.next:
        return graph.invoke(None, config=config, durability="sync")
    if current.values:
        return current.values
    return graph.invoke({"job_id": job_id}, config=config, durability="sync")


def dispatch_pending(store: PostgresReviewStore, graph) -> int:
    dispatched = 0
    with connect(store.dsn, autocommit=True) as lock:
        for decision_id in store.pending_decisions():
            key = int.from_bytes(
                blake2b(decision_id.encode(), digest_size=8).digest(),
                "big",
                signed=True,
            )
            acquired = lock.execute(
                "SELECT pg_try_advisory_lock(%s)", (key,)
            ).fetchone()
            if acquired is None or not acquired[0]:
                continue
            try:
                run_job(graph, decision_id)
                store.mark_dispatched(decision_id)
                dispatched += 1
            finally:
                lock.execute("SELECT pg_advisory_unlock(%s)", (key,))
    return dispatched
