"""Business scenarios with real isolated pgvector, product storage and checkpoints."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from uuid import uuid4

import test_local_postgres as pg

from examples.shop_invoice import (
    invoice_models,
    invoice_pdf,
    invoice_photo,
    invoice_reader,
    invoice_type,
)
from examples.volunteer_guide import ENGLISH, TAMIL, FixtureGuideReader, guide_model
from quest_framework.core.contracts import Scope
from quest_framework.core.usage import LimitReached, Price, UsageMeter
from quest_framework.documents import extract
from quest_framework.knowledge import Knowledge
from quest_framework.tools import tools_for
from quest_framework.vision import ScopedAssets, inspect


@unittest.skipUnless(
    os.environ.get("QUEST_TEST_PG_DSN"),
    "Set QUEST_TEST_PG_DSN to the isolated synthetic Postgres database",
)
@unittest.skipUnless(
    find_spec("psycopg")
    and find_spec("langchain_postgres")
    and find_spec("quest_framework_langgraph"),
    "Requires the usage, knowledge and LangGraph kit extras",
)
class Postgres(unittest.TestCase):
    def setUp(self):
        pg.LocalPostgresTest.setUp(self)
        from .records import collect_schema

        self.addCleanup(collect_schema, pg.DSN)

    def guides(self):
        indexed = pg.guide_knowledge("uat-guide-" + uuid4().hex)
        for item in pg.guide_sources():
            indexed.add_source(
                item.source, item.approval, pg.GUIDE_SCOPE, FixtureGuideReader()
            )
        return indexed

    def test_uat_8_1(self):
        """UAT-8.1 Given a made-up volunteer guide, when a volunteer asks a question that the guide answers (once in English, once in Tamil), then the answer names the guide and the passage."""
        indexed = self.guides()
        for lang, words, question in (
            ("en", ENGLISH, "How do I add a case update?"),
            ("ta", TAMIL, "வழக்குப் புதுப்பிப்பு எப்படி?"),
        ):
            with self.subTest(language=lang):
                name = "volunteer-guide-" + lang
                helper = Knowledge(
                    indexed.index, indexed.model, guide_model(words, name + ":1")
                )

                answer = helper.ask(pg.GUIDE_SCOPE, question)

                self.assertEqual(answer.text, words)
                self.assertEqual(len(answer.proofs), 1)
                self.assertEqual(answer.proofs[0].source_id, name)
                self.assertEqual(answer.proofs[0].passage_id, name + ":1")
                self.assertEqual(answer.proofs[0].quote, words)

    def test_uat_8_2(self):
        """UAT-8.2 Given the same guide, when a volunteer asks a question the guide does not answer, then the answer is "I do not know", with no invented answer."""
        indexed = self.guides()
        for question, model in (
            ("Where is the medical lab?", guide_model(None)),
            ("How do I delete a case update?", guide_model(ENGLISH, supported=False)),
        ):
            with self.subTest(question=question):
                helper = Knowledge(indexed.index, indexed.model, model)

                answer = helper.ask(pg.GUIDE_SCOPE, question)

                self.assertEqual(answer.status, "do_not_know")
                self.assertIsNone(answer.text)
                self.assertFalse(answer.proofs)
                if "delete" in question:
                    self.assertEqual(answer.reason, "unsupported_claim")

    def test_uat_16_1(self):
        """UAT-16.1 Given a simple Volunteer Guide agent working on one case, when it uses Knowledge and Vision as tools and then asks for a document from another case, then it gets the answers for its own case and is refused the other case's document."""
        knowledge = self.guides()
        scope = pg.GUIDE_SCOPE
        own = invoice_photo("en")
        foreign = invoice_photo("ta")
        document = invoice_pdf()
        other_document = replace(document, reference="synthetic-other-case-pdf")
        assets = ScopedAssets(
            {
                (scope.product_id, scope.case_id, own.reference): own,
                (scope.product_id, "other", foreign.reference): foreign,
                (scope.product_id, scope.case_id, document.reference): document,
                (scope.product_id, "other", other_document.reference): other_document,
            }
        )

        def read(bound: Scope, asset_id: str):
            reader, _ = invoice_reader()
            return inspect(
                asset_id, bound, assets, invoice_type(), reader, invoice_models()
            )

        def read_document(bound: Scope, document_id: str):
            reader, _ = invoice_reader()
            return extract(
                assets.resolve(bound, document_id),
                invoice_type(),
                reader,
                invoice_models(),
            )

        tools = {t.name: t for t in tools_for(scope, knowledge, read, read_document)}
        guide = tools["ask"].invoke({"question": "How do I add a case update?"})
        photo = tools["inspect"].invoke({"asset_id": own.reference})

        self.assertEqual(guide["text"], ENGLISH)
        self.assertEqual(guide["proofs"][0]["source_id"], "volunteer-guide-en")
        self.assertEqual(photo["data"]["total"], 840)
        self.assertEqual(
            photo["fields"]["total"]["proofs"][0]["asset_id"], own.reference
        )
        own_doc = tools["extract"].invoke({"document_id": document.reference})
        self.assertEqual(own_doc["data"]["total"], 840)
        for name, argument, denied in (
            ("extract", "document_id", other_document.reference),
            ("inspect", "asset_id", foreign.reference),
        ):
            with self.subTest(tool=name), self.assertRaises(LookupError):
                tools[name].invoke({argument: denied})

    def test_uat_12_1(self):
        """UAT-12.1 Given a statement waiting for a person, when the computer restarts and the person then approves twice, then the job carries on and the approved statement is saved exactly once."""
        from quest_framework_langgraph import (
            PostgresReviewStore,
            checkpointer,
            dispatch_pending,
            finalize_job,
            run_job,
        )

        store = PostgresReviewStore(pg.DSN)
        store.setup()
        job_id = "uat-statement-" + uuid4().hex
        barrier = Barrier(2)

        with TemporaryDirectory() as directory:
            reads = Path(directory) / "reads"
            pg.LocalPostgresTest.crash(self, 71, "draft", job_id, str(reads), "all")
            (review,) = [r for r in store.open_reviews() if r.job_id == job_id]

            with checkpointer(pg.DSN) as saver:
                state = run_job(
                    pg.statement_job(store, pg.RecordingReader(reads), saver), job_id
                )

            def approve(reviewer):
                barrier.wait(timeout=10)
                return store.record_decision(
                    review.review_id, review.revision, "approve", reviewer
                )

            with ThreadPoolExecutor(2) as workers:
                decisions = list(workers.map(approve, ("synthetic-1", "synthetic-2")))
            with checkpointer(pg.DSN) as saver:
                dispatch_pending(
                    store,
                    finalize_job(store, pg.SyntheticLedger(), saver),
                    pg.SyntheticLedger.document_type,
                )

            self.assertEqual(state["draft_revision"], review.revision)
            self.assertEqual(pg.logged(reads), ["synthetic-banking-statement"])
        self.assertEqual(decisions[0], decisions[1])
        from psycopg import connect

        with connect(pg.DSN) as db:
            self.assertEqual(
                db.execute(
                    "SELECT save_once_key, closing_amount FROM quest_framework_synthetic_ledger"
                ).fetchall(),
                [(decisions[0], 105000)],
            )

    @unittest.skipUnless(
        find_spec("langchain_cloudflare"), "Requires the Cloudflare extra"
    )
    def test_uat_24_1(self):
        """UAT-24.1 Given test prices and a monthly limit for Banking, when the scenarios run, then Banking's cost for the month is shown, and after the limit is reached the next paid call gets "limit reached"."""
        from datetime import UTC, datetime

        from psycopg import connect

        from quest_framework.usage_postgres import PostgresUsageSink

        sink = PostgresUsageSink(pg.DSN)
        sink.setup()
        bank = "synthetic-banking"
        month = datetime.now(UTC).strftime("%Y-%m")
        import json
        from unittest.mock import patch

        import httpx
        from pydantic import SecretStr

        from examples.banking_statement import (
            statement_answer,
            statement_source,
            statement_type,
        )
        from examples.replay import replay_installation
        from quest_framework.core.models import ModelRoute, ModelRouter, Selection
        from quest_framework.documents import extract

        meter = UsageMeter(bank, sink, 100, {"replay": Price(0, 1000, 100)})
        route = ModelRoute(
            "cloudflare",
            "replay",
            "@cf/openai/gpt-oss-20b",
            SecretStr("made-up"),
            "synthetic-account",
        )
        router = ModelRouter(
            replay_installation().policy,
            {"priced": route},
            {"documents.extract": Selection("priced")},
            meter=meter,
        )
        delivered = []

        def billed(request):
            delivered.append(request.method)
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "result": {
                        "response": json.dumps({"fields": statement_answer()}),
                        "usage": {
                            "prompt_tokens": 32,
                            "completion_tokens": 100,
                            "total_tokens": 132,
                        },
                    },
                },
            )

        with patch("httpx.HTTPTransport", return_value=httpx.MockTransport(billed)):
            draft = extract(
                statement_source(), statement_type(), pg.StatementReader(), router
            )
            with self.assertRaises(LimitReached) as stopped:
                extract(
                    statement_source(), statement_type(), pg.StatementReader(), router
                )

        self.assertEqual(draft.data.closing, 105000)
        with connect(pg.DSN) as db:
            cost = db.execute(
                "SELECT spend_paise, reserved_paise FROM quest_usage_month WHERE product=%s AND month=%s",
                (bank, month),
            ).fetchall()
        self.assertEqual(cost, [(100, 0)])
        self.assertEqual(stopped.exception.reason, "limit_reached")
        self.assertEqual(delivered, ["POST"])
        with connect(pg.DSN) as db:
            self.assertEqual(
                db.execute(
                    "SELECT cost_paise FROM quest_usage_calls WHERE product=%s AND outcome='ok'",
                    (bank,),
                ).fetchall(),
                [(100,)],
            )
