import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qsl, urlencode
from uuid import uuid4

from examples.banking_statement import (
    STATEMENT_LINES,
    Statement,
    statement_models,
    statement_source,
    statement_type,
)
from examples.kannada_call import CALLER, Feedback, note_models, plan
from examples.volunteer_guide import (
    ENGLISH,
    OTHER_CASE,
    TAMIL,
    FixtureGuideEmbeddings,
    FixtureGuideReader,
    guide_model,
)
from quest_framework.core.contracts import PageQuote, Scope
from quest_framework.documents import Draft, SourceRef, extract
from quest_framework.knowledge import (
    ApprovedSource,
    IndexModel,
    Knowledge,
    PostgresIndex,
)
from quest_framework.tools import tools_for
from quest_framework.vision import ScopedAssets, inspect
from quest_framework.voice import CallRecord, Turn

DSN = os.environ.get("QUEST_TEST_PG_DSN")
CRASHES = Path(__file__).with_name("review_crashes.py")
GUIDE_SCOPE = Scope(product_id="volunteer-guide", case_id="own")
STATEMENT_CONTENT = (
    *STATEMENT_LINES,
    *(line.split()[-1] for line in STATEMENT_LINES),
    "Groceries",
    "Pharmacy",
    "Salary",
)


def _index_url() -> str:
    return "postgresql+psycopg://" + (DSN or "").removeprefix("postgresql://")


class StatementReader:
    def read(self, source: SourceRef) -> tuple[PageQuote, ...]:
        return tuple(
            PageQuote(document_id=source.reference, page=1, quote=line)
            for line in STATEMENT_LINES
        )


class RecordingReader:
    """Log each read to a file that a crashed worker and its restart share."""

    def __init__(self, log: Path, inner=None):
        self.log = log
        self.inner = StatementReader() if inner is None else inner

    def read(self, source: SourceRef):
        with self.log.open("a", encoding="utf-8") as out:
            out.write(source.reference + "\n")
        return self.inner.read(source)


def logged(log: Path) -> list[str]:
    return log.read_text(encoding="utf-8").split() if log.exists() else []


def statement_job(store, reader, saver, models=None, mode="all"):
    from quest_framework_langgraph import document_job

    return document_job(
        lambda job_id: statement_source(),
        statement_type(mode),
        reader,
        statement_models() if models is None else models,
        store,
        store,
        saver,
    )


class SyntheticLedger:
    """The made-up product's ledger write for an approved statement."""

    document_type = statement_type()

    def finalize(self, tx, draft: Draft[Statement], decision, key) -> None:
        tx.execute("""
            CREATE TABLE IF NOT EXISTS quest_framework_synthetic_ledger (
                save_once_key text PRIMARY KEY, closing_amount integer NOT NULL
            )
            """)
        if decision == "approve" and draft.data is not None:
            tx.execute(
                "INSERT INTO quest_framework_synthetic_ledger VALUES (%s, %s)",
                (key, draft.data.closing),
            )


class SyntheticNotes:
    """The made-up product's notes write for an approved call."""

    document_type = plan().goals

    def finalize(self, tx, draft: Draft[Feedback], decision, key) -> None:
        tx.execute("""
            CREATE TABLE IF NOT EXISTS quest_framework_synthetic_notes (
                save_once_key text PRIMARY KEY, teacher text NOT NULL
            )
            """)
        if decision == "approve" and draft.data is not None:
            tx.execute(
                "INSERT INTO quest_framework_synthetic_notes VALUES (%s, %s)",
                (key, draft.data.teacher),
            )


def decisions_for(job_id: str) -> list[tuple[str, str, str]]:
    from psycopg import connect

    with connect(DSN) as db:
        return db.execute(
            """
            SELECT decision_id, outcome, reviewer FROM quest_product_decisions
            JOIN quest_product_drafts USING (review_id) WHERE job_id = %s
            """,
            (job_id,),
        ).fetchall()


def finalized(table: str, column: str, key: str) -> list[tuple[object, ...]]:
    from psycopg import connect

    with connect(DSN) as db:
        return db.execute(
            f"SELECT {column} FROM {table} WHERE save_once_key = %s", (key,)
        ).fetchall()


def guide_knowledge(collection: str) -> Knowledge:
    model = IndexModel("synthetic-e5", "fixture-v1")
    index = PostgresIndex(
        _index_url(), collection, FixtureGuideEmbeddings(), model, embedding_length=3
    )
    return Knowledge(index, model, guide_model(ENGLISH))


def guide_sources():
    from quest_framework_langgraph import IndexSource

    approval = ApprovedSource(approved_by="fixture-owner", shared=True)
    return [
        IndexSource(
            SourceRef(source_id, "text/plain", "knowledge", quote.encode()),
            approval,
            GUIDE_SCOPE,
        )
        for source_id, quote in (
            ("volunteer-guide-en", ENGLISH),
            ("volunteer-guide-ta", TAMIL),
        )
    ]


def call_records(log: Path):
    """Load the job's finished call from product storage, logging each load."""

    def load(job_id: str) -> CallRecord:
        with log.open("a", encoding="utf-8") as out:
            out.write(job_id + "\n")
        return CallRecord(
            session_id="synthetic-session",
            mode="step",
            ended="caller_hung_up",
            turns=(Turn(speaker="caller", start_ms=400, end_ms=900, text=CALLER),),
        )

    return load


def _bytes(value) -> bytes:
    if isinstance(value, bytes | memoryview):
        return bytes(value)
    if isinstance(value, str):
        return value.encode()
    return json.dumps(value, ensure_ascii=False, default=str).encode()


@unittest.skipUnless(
    DSN, "Set QUEST_TEST_PG_DSN to the isolated synthetic Postgres database"
)
@unittest.skipUnless(
    find_spec("psycopg")
    and find_spec("langchain_postgres")
    and find_spec("quest_framework_langgraph"),
    "Requires the usage, knowledge and LangGraph kit extras",
)
class LocalPostgresTest(unittest.TestCase):
    def setUp(self):
        from psycopg import connect, sql

        dsn = DSN
        name = f"proof_{uuid4().hex}"
        schema = sql.Identifier(name)
        with connect(dsn) as db:
            db.execute(sql.SQL("CREATE SCHEMA {}").format(schema))

        def clean_schema():
            with connect(dsn) as db:
                db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))

        self.addCleanup(clean_schema)
        target, _, parameters = dsn.partition("?")
        query = dict(parse_qsl(parameters))
        setting = f"-csearch_path={name},public"
        query["options"] = f"{query.get('options', '')} {setting}".strip()
        scoped = f"{target}?{urlencode(query)}"
        self.enterContext(patch(f"{__name__}.DSN", scoped))
        self.enterContext(patch.dict(os.environ, {"QUEST_TEST_PG_DSN": scoped}))

    def test_rename_guard_preserves_legacy_tables(self):
        """The approved migration refuses to create empty tables beside old ones."""
        from psycopg import connect, sql
        from quest_framework_langgraph import PostgresReviewStore

        from quest_framework.usage_postgres import PostgresUsageSink

        later_schema = f"later_{uuid4().hex}"
        with connect(DSN) as db:
            schema = db.execute("SELECT current_schema()").fetchone()[0]
            if isinstance(schema, bytes):
                schema = schema.decode("utf-8")
            db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(later_schema)))
        self.addCleanup(lambda: self._drop_guard_schema(later_schema))
        target, _, parameters = DSN.partition("?")
        query = dict(parse_qsl(parameters))
        query["options"] = f"-csearch_path={schema},{later_schema},public"
        self.enterContext(patch(f"{__name__}.DSN", f"{target}?{urlencode(query)}"))

        groups = (
            (PostgresUsageSink(DSN), ("usage_month", "usage_calls")),
            (
                PostgresReviewStore(DSN),
                (
                    "product_drafts",
                    "product_decisions",
                    "product_outbox",
                    "product_finalized",
                    "product_conversions",
                    "product_staging",
                ),
            ),
        )
        with connect(DSN) as db:
            for _, suffixes in groups:
                for suffix in suffixes:
                    db.execute(f"CREATE TABLE aifw_{suffix} (id text)")
                    db.execute(
                        sql.SQL("CREATE TABLE {}.{} (id text)").format(
                            sql.Identifier(later_schema),
                            sql.Identifier(f"quest_{suffix}"),
                        )
                    )
        for store, suffixes in groups:
            with self.subTest(store=type(store).__name__):
                with self.assertRaises(RuntimeError) as failure:
                    store.setup()
                with connect(DSN) as db:
                    for suffix in suffixes:
                        old, new = f"aifw_{suffix}", f"quest_{suffix}"
                        self.assertIn(
                            f'ALTER TABLE "{schema}".{old} RENAME TO {new};',
                            str(failure.exception),
                        )
                        self.assertIsNone(
                            db.execute(
                                "SELECT to_regclass(format('%%I.%%I', %s::text, %s::text))",
                                (schema, new),
                            ).fetchone()[0]
                        )
                        self.assertIsNotNone(
                            db.execute(
                                "SELECT to_regclass(format('%%I.%%I', %s::text, %s::text))",
                                (schema, old),
                            ).fetchone()[0]
                        )

    def _drop_guard_schema(self, name):
        from psycopg import connect, sql

        with connect(DSN) as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(name)))

    def crash(self, code: int, *args: str) -> None:
        child = subprocess.run(
            [sys.executable, str(CRASHES), *args],
            check=False,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(child.returncode, code, child.stderr.decode())

    def review_store(self):
        from quest_framework_langgraph import PostgresReviewStore

        store = PostgresReviewStore(DSN)
        store.setup()
        return store

    def assertNoContentInCheckpoints(self, threads, content):
        """Scan the raw LangGraph tables, which also hold each thread id."""
        from psycopg import connect

        rows: list[tuple[str, bytes]] = []
        with connect(DSN) as db:
            for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                rows += [
                    (table, b"\0".join(map(_bytes, row)))
                    for row in db.execute(
                        f"SELECT * FROM {table} WHERE thread_id = ANY(%s)",
                        (list(threads),),
                    )
                ]
        for thread in threads:
            self.assertTrue(any(thread.encode() in row for _, row in rows), thread)
        hits = {
            (table, text)
            for table, row in rows
            for text in content
            if text.encode() in row
        }
        self.assertEqual(hits, set())

    def test_the_reference_store_keeps_one_datalab_conversion_per_key(self):
        from quest_framework.documents.readers import Conversion, Conversions

        store = self.review_store()
        conversions: Conversions = store
        key = uuid4().hex
        with ThreadPoolExecutor(4) as pool:
            claims = list(
                pool.map(lambda _: conversions.begin_conversion(key), range(4))
            )
        self.assertEqual(sum(claim.new for claim in claims), 1)
        conversions.record_conversion(
            key, "https://synthetic-datalab.invalid/api/v1/convert/1"
        )
        self.assertEqual(
            self.review_store().begin_conversion(key),
            Conversion(
                new=False, link="https://synthetic-datalab.invalid/api/v1/convert/1"
            ),
        )
        conversions.forget_conversion(key)
        self.assertEqual(
            conversions.begin_conversion(key), Conversion(new=True, link=None)
        )
        conversions.forget_conversion(key)

    def test_guide_retrieval_filters_product_case_and_revision(self):
        model = IndexModel("synthetic-e5", "fixture-v1")
        index = PostgresIndex(
            _index_url(),
            "guide-" + uuid4().hex,
            FixtureGuideEmbeddings(),
            model,
            embedding_length=3,
        )
        scope = GUIDE_SCOPE
        private = Scope(product_id="volunteer-guide", case_id="another")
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
        overclaimed = Knowledge(index, model, guide_model(ENGLISH, supported=False))
        refusal = overclaimed.ask(scope, "How do I delete a case update?")
        self.assertEqual(
            (refusal.status, refusal.reason, refusal.text),
            ("do_not_know", "unsupported_claim", None),
        )
        with self.assertRaisesRegex(ValueError, "Index must be rebuilt"):
            Knowledge(
                index, IndexModel("synthetic-e5", "fixture-v2"), guide_model(ENGLISH)
            ).ask(scope, "case update")
        scoped = ScopedAssets(
            {("volunteer-guide", "another", "secret"): statement_source()}
        )

        def read(scope: Scope, asset_id: str) -> Draft[Statement]:
            return inspect(
                asset_id,
                scope,
                scoped,
                statement_type(),
                StatementReader(),
                statement_models(),
            )

        tools = {tool.name: tool for tool in tools_for(scope, knowledge, read, read)}
        self.assertEqual(
            tools["ask"].invoke({"question": "case update"})["status"], "answered"
        )
        with self.assertRaises(LookupError):
            tools["inspect"].invoke({"asset_id": "secret"})

    def test_review_survives_process_loss_and_approves_once(self):
        from psycopg import connect
        from quest_framework_langgraph import (
            checkpointer,
            dispatch_pending,
            finalize_job,
            run_job,
        )

        job_id = "synthetic-job-" + uuid4().hex
        store = self.review_store()
        with TemporaryDirectory() as folder:
            log = Path(folder) / "reads"
            self.crash(71, "draft", job_id, str(log), "all")
            with checkpointer(DSN) as saver:
                saver.setup()
                state = run_job(
                    statement_job(store, RecordingReader(log), saver), job_id
                )
            self.assertEqual(logged(log), ["synthetic-banking-statement"])
        review = next(
            review for review in store.open_reviews() if review.job_id == job_id
        )
        self.assertEqual(state["draft_revision"], review.revision)
        with self.assertRaises(LookupError):
            store.staged(job_id, "check")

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
        statements = SyntheticLedger.document_type
        self.assertIn(decisions[0], store.pending_decisions(statements.name))
        self.crash(72, "finalize", decisions[0])
        self.assertIn(decisions[0], store.pending_decisions(statements.name))

        with checkpointer(DSN) as saver:
            graph = finalize_job(store, SyntheticLedger(), saver)
            with ThreadPoolExecutor(max_workers=2) as team:
                list(
                    team.map(
                        lambda _: dispatch_pending(store, graph, statements), range(2)
                    )
                )
            self.assertEqual(run_job(graph, decisions[0])["job_id"], decisions[0])
        with connect(DSN) as db:
            ledger = db.execute(
                "SELECT closing_amount FROM quest_framework_synthetic_ledger WHERE save_once_key = %s",
                (decisions[0],),
            ).fetchall()
        self.assertEqual(ledger, [(105000,)])
        self.assertNotIn(decisions[0], store.pending_decisions(statements.name))
        self.assertNoContentInCheckpoints((job_id, decisions[0]), STATEMENT_CONTENT)

    def test_auto_approved_statement_survives_process_loss_and_saves_once(self):
        from quest_framework_langgraph import (
            checkpointer,
            dispatch_pending,
            finalize_job,
            run_job,
        )

        job_id = "synthetic-job-" + uuid4().hex
        store = self.review_store()
        statements = SyntheticLedger.document_type
        with TemporaryDirectory() as folder:
            log = Path(folder) / "reads"
            self.crash(71, "draft", job_id, str(log), "flagged_only")
            with checkpointer(DSN) as saver:
                saver.setup()
                run_job(
                    statement_job(
                        store, RecordingReader(log), saver, mode="flagged_only"
                    ),
                    job_id,
                )
            self.assertEqual(logged(log), ["synthetic-banking-statement"])
        self.assertNotIn(job_id, [review.job_id for review in store.open_reviews()])
        decisions = decisions_for(job_id)
        self.assertEqual([row[1:] for row in decisions], [("approve", "system")])
        decision_id = decisions[0][0]

        with checkpointer(DSN) as saver:
            graph = finalize_job(store, SyntheticLedger(), saver)
            with ThreadPoolExecutor(max_workers=2) as team:
                list(
                    team.map(
                        lambda _: dispatch_pending(store, graph, statements), range(2)
                    )
                )
        self.assertEqual(
            finalized(
                "quest_framework_synthetic_ledger", "closing_amount", decision_id
            ),
            [(105000,)],
        )
        self.assertNotIn(decision_id, store.pending_decisions(statements.name))
        self.assertNoContentInCheckpoints((job_id, decision_id), STATEMENT_CONTENT)

    def test_statement_and_call_note_dispatchers_share_one_store(self):
        from quest_framework_langgraph import (
            call_notes_job,
            checkpointer,
            dispatch_pending,
            finalize_job,
            run_job,
        )

        store = self.review_store()
        ledger, notes = SyntheticLedger(), SyntheticNotes()
        with TemporaryDirectory() as folder, checkpointer(DSN) as saver:
            saver.setup()

            def save_statement() -> str:
                job_id = "synthetic-job-" + uuid4().hex
                graph = statement_job(
                    store, StatementReader(), saver, mode="flagged_only"
                )
                run_job(graph, job_id)
                [(decision_id, *_)] = decisions_for(job_id)
                return decision_id

            def save_note() -> str:
                job_id = "synthetic-call-" + uuid4().hex
                records = call_records(Path(folder) / "loads")
                graph = call_notes_job(
                    records, plan(), note_models(), store, store, saver
                )
                run_job(graph, job_id)
                [(decision_id, *_)] = decisions_for(job_id)
                return decision_id

            def dispatch(finalizer) -> None:
                graph = finalize_job(store, finalizer, saver)
                dispatch_pending(store, graph, finalizer.document_type)

            def pending(finalizer) -> list[str]:
                return store.pending_decisions(finalizer.document_type.name)

            first_statement, first_note = save_statement(), save_note()
            dispatch(ledger)
            self.assertEqual(
                finalized(
                    "quest_framework_synthetic_ledger",
                    "closing_amount",
                    first_statement,
                ),
                [(105000,)],
            )
            self.assertIn(first_note, pending(notes))
            self.assertNotIn(first_note, pending(ledger))

            second_statement = save_statement()
            dispatch(notes)
            self.assertEqual(
                finalized("quest_framework_synthetic_notes", "teacher", first_note),
                [("ಕಿರಣ",)],
            )
            self.assertIn(second_statement, pending(ledger))
            self.assertNotIn(second_statement, pending(notes))

            dispatch(ledger)
            self.assertEqual(
                finalized(
                    "quest_framework_synthetic_ledger",
                    "closing_amount",
                    second_statement,
                ),
                [(105000,)],
            )

    def test_document_job_restart_after_read_does_not_read_again(self):
        from quest_framework_langgraph import checkpointer, run_job

        job_id = "synthetic-job-" + uuid4().hex
        store = self.review_store()
        with TemporaryDirectory() as folder:
            log = Path(folder) / "reads"
            self.crash(73, "read", job_id, str(log))
            self.assertEqual(logged(log), ["synthetic-banking-statement"])
            with checkpointer(DSN) as saver:
                saver.setup()
                state = run_job(
                    statement_job(store, RecordingReader(log), saver), job_id
                )
            self.assertEqual(logged(log), ["synthetic-banking-statement"])
        review = next(
            review for review in store.open_reviews() if review.job_id == job_id
        )
        self.assertEqual(state["draft_revision"], review.revision)
        self.assertNoContentInCheckpoints((job_id,), STATEMENT_CONTENT)

    def test_failed_steps_leave_no_content_in_checkpoints(self):
        from quest_framework_langgraph import StepFailed, checkpointer, run_job

        class LeakyReader:
            def read(self, source):
                raise ValueError(STATEMENT_LINES[0])

        malformed = statement_models({"closing": STATEMENT_LINES[-1]})
        cases = (
            ("model_output_invalid", StatementReader(), malformed),
            ("failed", LeakyReader(), None),
        )
        for kind, reader, models in cases:
            with self.subTest(kind=kind):
                job_id = "synthetic-failed-" + uuid4().hex
                with checkpointer(DSN) as saver:
                    saver.setup()
                    job = statement_job(self.review_store(), reader, saver, models)
                    with self.assertRaises(StepFailed) as failure:
                        run_job(job, job_id)
                self.assertEqual(failure.exception.kind, kind)
                self.assertIsNone(failure.exception.__context__)
                self.assertNoContentInCheckpoints((job_id,), STATEMENT_CONTENT)

    def test_one_source_published_for_two_cases_keeps_both(self):
        collection = "guide-" + uuid4().hex
        model = IndexModel("synthetic-e5", "fixture-v1")
        index = PostgresIndex(
            _index_url(),
            collection,
            FixtureGuideEmbeddings(),
            model,
            embedding_length=3,
        )
        knowledge = Knowledge(index, model, guide_model(ENGLISH))
        source = guide_sources()[0].source
        cases = [
            Scope(product_id="volunteer-guide", case_id=case) for case in ("a", "b")
        ]
        for scope in cases:
            knowledge.add_source(
                source,
                ApprovedSource(approved_by="fixture-owner", shared=False),
                scope,
                FixtureGuideReader(),
            )
        for scope in cases:
            hits = index.search(scope, "x", 10, data_class="knowledge")
            self.assertEqual(len(hits), 1, scope.case_id)

    def test_republishing_retires_old_passages_and_visibility(self):
        collection = "guide-" + uuid4().hex
        knowledge = guide_knowledge(collection)
        appendix = "Old appendix. " + "Withdrawn appendix line. " * 40
        other_case = Scope(product_id="volunteer-guide", case_id="other")

        def publish(text: str, *, shared: bool) -> None:
            knowledge.add_source(
                SourceRef(
                    "volunteer-guide-en", "text/plain", "knowledge", text.encode()
                ),
                ApprovedSource(approved_by="fixture-owner", shared=shared),
                GUIDE_SCOPE,
                FixtureGuideReader(),
            )

        def quotes(scope: Scope, question: str) -> list[str]:
            return [
                hit.passage.quote
                for hit in knowledge.index.search(
                    scope, question, 10, data_class="knowledge"
                )
            ]

        publish(ENGLISH + "\n" + appendix, shared=True)
        self.assertTrue(any("appendix" in quote for quote in quotes(GUIDE_SCOPE, "x")))
        publish(ENGLISH, shared=True)
        self.assertEqual(quotes(GUIDE_SCOPE, "x"), [ENGLISH])
        self.assertEqual(quotes(other_case, "x"), [ENGLISH])
        publish(ENGLISH, shared=False)
        self.assertEqual(quotes(GUIDE_SCOPE, "x"), [ENGLISH])
        self.assertEqual(quotes(other_case, "x"), [])

    def test_publication_replays_races_and_short_embeddings_keep_a_guide(self):
        from langchain_core.embeddings import Embeddings

        class Short(Embeddings):
            def embed_documents(self, texts):
                return FixtureGuideEmbeddings().embed_documents(texts)[:-1]

            def embed_query(self, text):
                return FixtureGuideEmbeddings().embed_query(text)

        collection = "guide-" + uuid4().hex
        knowledge = guide_knowledge(collection)
        appendix = "Old appendix. " + "Withdrawn appendix line. " * 40

        def publish(target: Knowledge, text: str) -> None:
            target.add_source(
                SourceRef(
                    "volunteer-guide-en", "text/plain", "knowledge", text.encode()
                ),
                ApprovedSource(approved_by="fixture-owner", shared=True),
                GUIDE_SCOPE,
                FixtureGuideReader(),
            )

        def quotes() -> list[str]:
            return sorted(
                hit.passage.quote
                for hit in knowledge.index.search(
                    GUIDE_SCOPE, "x", 10, data_class="knowledge"
                )
            )

        publish(knowledge, ENGLISH)
        with patch.object(
            knowledge.index.store, "add_texts", side_effect=AssertionError("rewrote")
        ):
            publish(knowledge, ENGLISH)
        self.assertEqual(quotes(), [ENGLISH])

        model = knowledge.model
        short = Knowledge(
            PostgresIndex(_index_url(), collection, Short(), model, embedding_length=3),
            model,
            guide_model(ENGLISH),
        )
        with self.assertRaises(ValueError):
            publish(short, ENGLISH + "\n" + appendix)
        self.assertEqual(quotes(), [ENGLISH])

        with ThreadPoolExecutor(max_workers=2) as team:
            list(
                team.map(
                    lambda text: publish(guide_knowledge(collection), text),
                    (ENGLISH + "\n" + appendix, ENGLISH),
                )
            )
        # Exactly one complete generation survives: the short guide, or every
        # passage of the long one, as a lone publication of it gives.
        reference = guide_knowledge("guide-" + uuid4().hex)
        publish(reference, ENGLISH + "\n" + appendix)
        long_guide = sorted(
            hit.passage.quote
            for hit in reference.index.search(
                GUIDE_SCOPE, "x", 10, data_class="knowledge"
            )
        )
        self.assertIn(quotes(), ([ENGLISH], long_guide))

    def test_pending_rows_are_repaired_and_an_active_guide_is_not_embedded_again(
        self,
    ):
        from langchain_core.embeddings import Embeddings
        from sqlalchemy import text

        class Counted(Embeddings):
            def __init__(self) -> None:
                self.documents = 0

            def embed_documents(self, texts):
                self.documents += len(texts)
                return FixtureGuideEmbeddings().embed_documents(texts)

            def embed_query(self, text):
                return FixtureGuideEmbeddings().embed_query(text)

        collection = "guide-" + uuid4().hex
        counted = Counted()
        model = IndexModel("synthetic-e5", "fixture-v1")
        index = PostgresIndex(
            _index_url(), collection, counted, model, embedding_length=3
        )
        knowledge = Knowledge(index, model, guide_model(ENGLISH))

        def publish() -> None:
            knowledge.add_source(
                guide_sources()[0].source,
                ApprovedSource(approved_by="fixture-owner", shared=True),
                GUIDE_SCOPE,
                FixtureGuideReader(),
            )

        def quotes() -> list[str]:
            return [
                hit.passage.quote
                for hit in index.search(GUIDE_SCOPE, "x", 10, data_class="knowledge")
            ]

        publish()
        embedded = counted.documents
        publish()
        self.assertEqual(counted.documents, embedded)
        self.assertEqual(quotes(), [ENGLISH])

        # The earlier publisher left a complete generation pending when cut off.
        with index.store.session_maker() as session, session.begin():
            session.execute(
                text(
                    "UPDATE langchain_pg_embedding SET cmetadata = jsonb_set("
                    "cmetadata, '{state}', '\"pending\"') WHERE collection_id = "
                    "(SELECT uuid FROM langchain_pg_collection WHERE name = :c)"
                ),
                {"c": collection},
            )
        self.assertEqual(quotes(), [])
        publish()
        self.assertEqual(quotes(), [ENGLISH])

    def test_index_refuses_a_changed_embedding_revision_before_embedding(self):
        from langchain_core.embeddings import Embeddings

        class Counted(Embeddings):
            def __init__(self) -> None:
                self.calls = 0

            def embed_documents(self, texts):
                self.calls += len(texts)
                return FixtureGuideEmbeddings().embed_documents(texts)

            def embed_query(self, text):
                self.calls += 1
                return FixtureGuideEmbeddings().embed_query(text)

        collection = "guide-" + uuid4().hex
        first = IndexModel("synthetic-e5", "fixture-v1")
        index = PostgresIndex(
            _index_url(),
            collection,
            FixtureGuideEmbeddings(),
            first,
            embedding_length=3,
        )
        Knowledge(index, first, guide_model(ENGLISH)).add_source(
            guide_sources()[0].source,
            ApprovedSource(approved_by="fixture-owner", shared=True),
            GUIDE_SCOPE,
            FixtureGuideReader(),
        )
        changed = IndexModel("synthetic-e5", "fixture-v2")
        counted = Counted()
        reopened = PostgresIndex(
            _index_url(), collection, counted, changed, embedding_length=3
        )
        knowledge = Knowledge(reopened, changed, guide_model(ENGLISH))
        with self.assertRaisesRegex(ValueError, "rebuilt"):
            knowledge.ask(GUIDE_SCOPE, "How do I add a case update?")
        self.assertEqual(counted.calls, 0)

    def test_reindex_job_restart_adds_each_source_once(self):
        from psycopg import connect
        from quest_framework_langgraph import checkpointer, reindex_job, run_job

        def passages() -> int:
            with connect(DSN) as db:
                return db.execute(
                    """
                    SELECT count(*) FROM langchain_pg_embedding passage
                    JOIN langchain_pg_collection collection
                      ON passage.collection_id = collection.uuid
                    WHERE collection.name = %s
                    """,
                    (collection,),
                ).fetchone()[0]

        collection = "guide-" + uuid4().hex
        job_id = "synthetic-reindex-" + uuid4().hex
        knowledge = guide_knowledge(collection)
        sources = guide_sources()
        with TemporaryDirectory() as folder:
            log = Path(folder) / "reads"
            self.crash(74, "reindex", job_id, collection, str(log))
            self.assertEqual(logged(log), ["volunteer-guide-en"])
            reader = RecordingReader(log, FixtureGuideReader())
            with checkpointer(DSN) as saver:
                saver.setup()
                run_job(reindex_job(knowledge, sources, reader, saver), job_id)
                self.assertEqual(
                    logged(log), ["volunteer-guide-en", "volunteer-guide-ta"]
                )
                self.assertEqual(passages(), 2)
                again = job_id + "-again"
                run_job(reindex_job(knowledge, sources, reader, saver), again)
        self.assertEqual(passages(), 2)
        answer = knowledge.ask(GUIDE_SCOPE, "How do I add a case update?")
        self.assertEqual(answer.text, ENGLISH)
        self.assertNoContentInCheckpoints((job_id, again), (ENGLISH, TAMIL))

    def test_call_notes_job_restart_saves_the_notes_once(self):
        from psycopg import connect
        from quest_framework_langgraph import call_notes_job, checkpointer, run_job

        job_id = "synthetic-call-" + uuid4().hex
        store = self.review_store()
        with TemporaryDirectory() as folder:
            log = Path(folder) / "loads"
            self.crash(71, "notes", job_id, str(log))
            with checkpointer(DSN) as saver:
                saver.setup()
                state = run_job(
                    call_notes_job(
                        call_records(log), plan(), note_models(), store, store, saver
                    ),
                    job_id,
                )
            self.assertEqual(logged(log), [job_id])
        with connect(DSN) as db:
            saved = db.execute(
                """
                SELECT revision, payload->'fields'->'teacher'->>'value'
                FROM quest_product_drafts WHERE job_id = %s
                """,
                (job_id,),
            ).fetchall()
        self.assertEqual(saved, [(state["draft_revision"], "ಕಿರಣ")])
        with self.assertRaises(LookupError):
            store.staged(job_id, "notes")
        self.assertNoContentInCheckpoints((job_id,), (CALLER, "ಕಿರಣ"))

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
