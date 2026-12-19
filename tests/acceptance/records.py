"""Capture the synthetic run's framework records before its test schemas close."""

import base64
import json
import re
from contextvars import ContextVar
from dataclasses import dataclass, field

from examples.banking_statement import STATEMENT_LINES
from examples.kannada_call import CALLER
from examples.volunteer_guide import ENGLISH, TAMIL

ACTIVE = ContextVar("uat_framework_records", default=None)
PRODUCT_TABLES = {
    "quest_product_drafts",
    "quest_product_decisions",
    "quest_product_outbox",
    "quest_product_finalized",
    "quest_product_staging",
    "quest_framework_synthetic_ledger",
    "langchain_pg_embedding",
    "langchain_pg_collection",
}
COLUMNS = {
    "quest_product_conversions": "conversion_key status_link",
    "checkpoint_migrations": "v",
    "checkpoints": "thread_id checkpoint_ns checkpoint_id parent_checkpoint_id type checkpoint metadata",
    "checkpoint_blobs": "thread_id checkpoint_ns channel version type blob",
    "checkpoint_writes": "thread_id checkpoint_ns checkpoint_id task_id idx channel type blob task_path",
    "quest_usage_month": "product month spend_paise reserved_paise",
    "quest_usage_calls": "key product month reservation at part service input_tokens output_tokens cost_paise outcome charge_basis reserved_at audio_seconds characters",
}
MARKERS = (
    *STATEMENT_LINES,
    "Groceries",
    "Pharmacy",
    "Salary",
    "1000.00",
    "1050.00",
    "RS001",
    "Total 840",
    ENGLISH,
    TAMIL,
    CALLER,
    "ಕಿರಣ",
    "DR-027",
    "Delivered 12",
    "PO009",
    "விலைப்பட்டியல்",
    "ಒಂದು ನಿಮಿಷ ದಯವಿಟ್ಟು",
    "ಇದು ಕೇವಲ ಒಂದು ಕಲ್ಪಿತ ಉತ್ತರ",
    "SYNTHETIC-PIPECAT-AFTER-CALL",
)


@dataclass
class Records:
    counts: dict = field(default_factory=dict)
    unexpected: set = field(default_factory=set)
    content: set = field(default_factory=set)
    media: list = field(default_factory=list)

    def inspect(self, stream, value):
        if isinstance(value, (bytes, memoryview)):
            raw = bytes(value)
        elif isinstance(value, str):
            raw = value.encode()
        else:
            raw = json.dumps(value, ensure_ascii=False, default=str).encode()
        self.counts[stream] = self.counts.get(stream, 0) + 1
        markers = [(m, m.encode()) for m in MARKERS]
        markers += [("PNG", b"\x89PNG\r\n"), ("WAV", b"RIFF"), ("PDF", b"%PDF-")]
        markers += [("fixture media", m) for m in self.media]
        for name, needle in markers:
            if needle in raw or base64.b64encode(needle).rstrip(b"=") in raw:
                self.content.add((stream, name))


def collect_schema(dsn):
    audit = ACTIVE.get()
    if audit is None:
        return
    from psycopg import connect, sql

    with connect(dsn) as db:
        tables = db.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname=current_schema()"
        ).fetchall()
        if ("checkpoints",) in tables:
            from quest_framework_langgraph import checkpointer

            threads = db.execute(
                "SELECT DISTINCT thread_id FROM checkpoints"
            ).fetchall()
            with checkpointer(dsn) as saver:
                for (thread,) in threads:
                    for item in saver.list({"configurable": {"thread_id": thread}}):
                        channels = item.checkpoint["channel_values"]
                        for key, value in channels.items():
                            if key == "__start__":
                                if value != {"job_id": thread}:
                                    audit.unexpected.add("checkpoint input")
                            elif key == "job_id":
                                if value != thread:
                                    audit.unexpected.add("checkpoint job ID")
                            elif key == "draft_revision":
                                if not re.fullmatch(r"[a-f0-9]{64}", str(value)):
                                    audit.unexpected.add("checkpoint draft revision")
                            elif not key.startswith("branch:to:"):
                                audit.unexpected.add(f"checkpoint channel {key}")
                            audit.inspect("decoded checkpoint", value)
        for (name,) in tables:
            if name in PRODUCT_TABLES:
                continue
            if name not in COLUMNS:
                audit.unexpected.add(name)
            cursor = db.execute(
                sql.SQL("SELECT * FROM {}").format(sql.Identifier(name))
            )
            columns = [c.name for c in cursor.description]
            audit.unexpected.update(
                f"{name}.{c}" for c in columns if c not in COLUMNS.get(name, "").split()
            )
            for row in cursor:
                for value in row:
                    audit.inspect(name, value)
