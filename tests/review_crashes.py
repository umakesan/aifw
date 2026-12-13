"""Crash a worker at a chosen job step to test that a restart carries on."""

import os
import sys
from contextlib import nullcontext
from pathlib import Path

# The subprocess loads the checkout, including its fixture examples.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aifw_langgraph import (
    PostgresReviewStore,
    call_notes_job,
    checkpointer,
    finalize_job,
    reindex_job,
    run_job,
)
from test_local_postgres import (
    RecordingReader,
    SyntheticLedger,
    call_records,
    guide_knowledge,
    guide_sources,
    statement_job,
)

from aifw.core.settings import load_installation
from examples.doctornet_guide import FixtureGuideReader
from examples.replay import SETTINGS
from examples.vismaye_call import note_models, plan


class CrashAfterDraft(PostgresReviewStore):
    def save_draft(self, job_id, draft):
        super().save_draft(job_id, draft)
        os._exit(71)


class CrashAfterFinalize(PostgresReviewStore):
    def finalize(self, decision_id, finalizer):
        super().finalize(decision_id, finalizer)
        os._exit(72)


class CrashOnSource(RecordingReader):
    def __init__(self, log: Path, inner, crash_on: str):
        super().__init__(log, inner)
        self.crash_on = crash_on

    def read(self, source):
        if source.reference == self.crash_on:
            os._exit(74)
        return super().read(source)


def _crash():
    os._exit(73)


def main() -> None:
    action, key, *rest = sys.argv[1:]
    dsn = os.environ["AIFW_TEST_PG_DSN"]
    with checkpointer(dsn) as saver:
        saver.setup()
        if action == "draft":
            log, mode = rest
            store = CrashAfterDraft(dsn)
            graph = statement_job(store, RecordingReader(Path(log)), saver, mode=mode)
        elif action == "read":
            crash = load_installation(
                SETTINGS / "replay.toml",
                secrets={},
                replay={"documents.extract": _crash},
            ).models
            store = PostgresReviewStore(dsn)
            graph = statement_job(store, RecordingReader(Path(rest[0])), saver, crash)
        elif action == "finalize":
            graph = finalize_job(CrashAfterFinalize(dsn), SyntheticLedger(), saver)
        elif action == "reindex":
            collection, log = rest
            sources = guide_sources()
            reader = CrashOnSource(
                Path(log), FixtureGuideReader(), sources[1].source.reference
            )
            graph = reindex_job(guide_knowledge(collection), sources, reader, saver)
        else:
            store = CrashAfterDraft(dsn)
            records = call_records(Path(rest[0]))
            graph = call_notes_job(records, plan(), note_models(), store, store, saver)
        run_job(graph, key)


if __name__ == "__main__":
    from zero_egress import zero_egress

    with zero_egress() if os.getenv("AIFW_ZERO_EGRESS") else nullcontext():
        main()
