import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from aifw.core.contracts import PageQuote, Scope
from aifw.documents import SourceRef, extract
from aifw.knowledge import ApprovedSource, IndexModel, Knowledge, PostgresIndex
from aifw.tools import tools_for
from aifw.vision import ScopedAssets
from examples.banking_statement import (
    STATEMENT_LINES,
    statement_models,
    statement_source,
    statement_type,
)
from examples.doctornet_guide import (
    ENGLISH,
    OTHER_CASE,
    TAMIL,
    FixtureGuideEmbeddings,
    FixtureGuideReader,
    guide_model,
)

DSN = os.environ.get("AIFW_TEST_PG_DSN")


class StatementReader:
    def read(self, source: SourceRef) -> tuple[PageQuote, ...]:
        return tuple(
            PageQuote(document_id=source.reference, page=1, quote=line)
            for line in STATEMENT_LINES
        )


def build_draft():
    return extract(
        statement_source(), statement_type(), StatementReader(), statement_models()
    )


@unittest.skipUnless(
    DSN, "Set AIFW_TEST_PG_DSN to the isolated synthetic Postgres database"
)
class LocalPostgresTest(unittest.TestCase):
    def test_guide_retrieval_filters_product_case_and_revision(self):
        model = IndexModel("synthetic-e5", "fixture-v1")
        index = PostgresIndex(
            "postgresql+psycopg://" + DSN.removeprefix("postgresql://"),
            "guide-" + uuid4().hex,
            FixtureGuideEmbeddings(),
            model,
            embedding_length=3,
        )
        scope = Scope(product_id="doctornet", case_id="own")
        private = Scope(product_id="doctornet", case_id="another")
        knowledge = Knowledge(index, model, guide_model(ENGLISH))
        for source_id, quote, case, shared in (
            ("volunteer-guide-en", ENGLISH, scope, True),
            ("volunteer-guide-ta", TAMIL, scope, True),
            ("private-guide", OTHER_CASE, private, False),
        ):
            knowledge.add_source(
                SourceRef(source_id, "text/plain", "knowledge", quote.encode()),
                ApprovedSource(approved_by="fixture-owner", shared=shared),
                case,
                FixtureGuideReader(),
            )
        answer = knowledge.ask(scope, "How do I add a case update?")
        self.assertEqual(answer.text, ENGLISH)
        self.assertEqual(answer.proofs[0].source_id, "volunteer-guide-en")
        tamil = Knowledge(index, model, guide_model(TAMIL, "volunteer-guide-ta:1"))
        self.assertEqual(tamil.ask(scope, "வழக்குப் புதுப்பிப்பு எப்படி?").text, TAMIL)
        unknown = Knowledge(index, model, guide_model(None))
        for question in (
            "case update does not explain billing",
            "Where is the medical lab?",
        ):
            self.assertEqual(unknown.ask(scope, question).status, "do_not_know")
        fabricated = Knowledge(index, model, guide_model(OTHER_CASE, "private-guide:1"))
        self.assertEqual(fabricated.ask(scope, "case update").status, "do_not_know")
        with self.assertRaisesRegex(ValueError, "Index must be rebuilt"):
            Knowledge(
                index, IndexModel("synthetic-e5", "fixture-v2"), guide_model(ENGLISH)
            ).ask(scope, "case update")
        scoped = ScopedAssets({("doctornet", "another", "secret"): statement_source()})
        tools = {
            tool.name: tool
            for tool in tools_for(scope, knowledge, scoped.resolve, scoped.resolve)
        }
        self.assertEqual(
            tools["ask"].invoke({"question": "case update"})["status"], "answered"
        )
        with self.assertRaises(LookupError):
            tools["inspect"].invoke({"asset_id": "secret"})

    def test_review_survives_process_loss_and_approves_once(self):
        from aifw_langgraph import (
            PostgresReviewStore,
            checkpointer,
            dispatch_pending,
            document_job,
            finalize_job,
            run_job,
        )
        from psycopg import connect

        job_id = "synthetic-job-" + uuid4().hex
        store = PostgresReviewStore(DSN)
        store.setup()
        child = subprocess.run(
            [sys.executable, "tests/review_crashes.py", "draft", job_id],
            check=False,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(child.returncode, 71, child.stderr.decode())
        with checkpointer(DSN) as saver:
            saver.setup()
            state = run_job(
                document_job(lambda key: build_draft(), store, saver), job_id
            )
        review = next(
            review for review in store.open_reviews() if review.job_id == job_id
        )
        self.assertEqual(state["draft_revision"], review.revision)
        with checkpointer(DSN) as saver:
            saved = list(saver.list({"configurable": {"thread_id": job_id}}))
        self.assertTrue(saved)
        for item in saved:
            self.assertNotIn("Closing 1050.00", repr(item.checkpoint))

        with ThreadPoolExecutor(max_workers=2) as team:
            decisions = list(
                team.map(
                    lambda reviewer: store.record_decision(
                        review.review_id, review.revision, "approve", reviewer
                    ),
                    ("synthetic-reviewer-1", "synthetic-reviewer-2"),
                )
            )
        self.assertEqual(decisions[0], decisions[1])
        self.assertIn(decisions[0], store.pending_decisions())
        child = subprocess.run(
            [sys.executable, "tests/review_crashes.py", "finalize", decisions[0]],
            check=False,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(child.returncode, 72, child.stderr.decode())
        self.assertIn(decisions[0], store.pending_decisions())

        with checkpointer(DSN) as saver:
            graph = finalize_job(store, append_to_ledger, saver)
            dispatch_pending(store, graph)
            self.assertEqual(run_job(graph, decisions[0])["job_id"], decisions[0])
        with connect(DSN) as db:
            count = db.execute(
                "SELECT count(*) FROM aifw_synthetic_ledger WHERE save_once_key = %s",
                (decisions[0],),
            ).fetchone()[0]
        self.assertEqual(count, 1)
        self.assertNotIn(decisions[0], store.pending_decisions())

    def test_statement_carries_quotes_and_review_setting(self):
        for rule, expected in (
            ("all", "needs_check"),
            ("flagged_only", "approved_automatically"),
        ):
            result = extract(
                statement_source(),
                statement_type(rule),
                StatementReader(),
                statement_models(),
            )
            self.assertEqual(result.mark.status, expected)
            self.assertEqual(result.fields["closing"].value, 105000)
            self.assertEqual(
                result.fields["closing"].proofs[0].quote, "Closing 1050.00"
            )


def append_to_ledger(db, payload: dict, key: str) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS aifw_synthetic_ledger (
            save_once_key text PRIMARY KEY, closing_amount integer NOT NULL
        )
        """)
    db.execute(
        "INSERT INTO aifw_synthetic_ledger VALUES (%s, %s)",
        (key, payload["fields"]["closing"]["value"]),
    )
