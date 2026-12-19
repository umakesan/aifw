"""Product-owned PostgreSQL usage rows and monthly cap. Install `quest_framework[usage]`."""

from datetime import datetime

from psycopg import connect

from quest_framework._migration import require_renamed_tables
from quest_framework.core.usage import Usage, reconcile


class PostgresUsageSink:
    """A `UsageSink` that keeps content-free usage rows in the product's database.

    Each call row records its reservation and, once finished, `charge_basis`:
    `cost` when the known cost was booked, `bound` when a call that may have
    been billed (a success, a failure after a send that was not rejected, or
    an abandoned call) had no reported cost and booked its reservation, and
    `none` when nothing was booked.
    """

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def setup(self) -> None:
        with connect(self.dsn) as db:
            require_renamed_tables(db, ("usage_month", "usage_calls"))
            db.execute("""
                CREATE TABLE IF NOT EXISTS quest_usage_month (
                    product text NOT NULL, month text NOT NULL,
                    spend_paise bigint NOT NULL DEFAULT 0,
                    reserved_paise bigint NOT NULL DEFAULT 0,
                    PRIMARY KEY (product, month)
                )
                """)
            db.execute("""
                DO $$ BEGIN
                    ALTER TABLE quest_usage_month ADD CONSTRAINT nonnegative_totals
                        CHECK (spend_paise >= 0 AND reserved_paise >= 0);
                EXCEPTION WHEN duplicate_object THEN NULL;
                END $$;
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS quest_usage_calls (
                    key text PRIMARY KEY, product text NOT NULL, month text NOT NULL,
                    reservation bigint NOT NULL DEFAULT 0, at timestamptz, part text,
                    service text, input_tokens bigint, output_tokens bigint,
                    cost_paise bigint, outcome text
                )
                """)
            db.execute("""
                ALTER TABLE quest_usage_calls
                    ADD COLUMN IF NOT EXISTS charge_basis text,
                    ADD COLUMN IF NOT EXISTS reserved_at timestamptz,
                    ADD COLUMN IF NOT EXISTS audio_seconds double precision,
                    ADD COLUMN IF NOT EXISTS characters bigint
                """)
            db.execute("""
                DO $$ BEGIN
                    ALTER TABLE quest_usage_calls ADD CONSTRAINT nonnegative_usage
                        CHECK (reservation >= 0 AND input_tokens >= 0 AND output_tokens >= 0
                            AND cost_paise >= 0 AND characters >= 0
                            AND audio_seconds >= 0 AND audio_seconds < 'Infinity'::float8);
                EXCEPTION WHEN duplicate_object THEN NULL;
                END $$;
                """)

    def reserve(
        self,
        key: str,
        product: str,
        month: str,
        upper_paise: int,
        limit_paise: int | None,
    ) -> bool:
        if upper_paise < 0 or (limit_paise is not None and limit_paise < 0):
            raise ValueError("Negative spending limit or reservation")
        with connect(self.dsn) as db:
            db.execute(
                "INSERT INTO quest_usage_month (product, month) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (product, month),
            )
            row = db.execute(
                """
                SELECT spend_paise, reserved_paise FROM quest_usage_month
                WHERE product = %s AND month = %s FOR UPDATE
                """,
                (product, month),
            ).fetchone()
            assert row is not None
            if limit_paise is not None and (
                row[0] + row[1] >= limit_paise
                or row[0] + row[1] + upper_paise > limit_paise
            ):
                return False
            db.execute(
                """
                INSERT INTO quest_usage_calls (key, product, month, reservation, reserved_at)
                VALUES (%s, %s, %s, %s, clock_timestamp())
                """,
                (key, product, month, upper_paise),
            )
            db.execute(
                """
                UPDATE quest_usage_month SET reserved_paise = reserved_paise + %s
                WHERE product = %s AND month = %s
                """,
                (upper_paise, product, month),
            )
        return True

    def recover(self, product: str, month: str, *, before: datetime) -> int:
        """Book the bound for open calls older than a product-chosen cutoff.

        Use a cutoff earlier than any still-running call. Return the number
        settled. The product-month lock serializes recovery with reserve and finish.
        """
        if before.utcoffset() is None:
            raise ValueError("Recovery requires a timezone-aware cutoff")
        with connect(self.dsn) as db:
            locked = db.execute(
                "SELECT 1 FROM quest_usage_month WHERE product = %s AND month = %s FOR UPDATE",
                (product, month),
            ).fetchone()
            if locked is None:
                return 0
            row = db.execute(
                """
                WITH closed AS (
                    UPDATE quest_usage_calls
                    SET outcome = 'abandoned', charge_basis = 'bound', at = reserved_at
                    WHERE product = %s AND month = %s AND outcome IS NULL AND reserved_at < %s
                    RETURNING reservation
                ), totals AS (
                    SELECT count(*) AS calls, sum(reservation) AS charge FROM closed
                )
                UPDATE quest_usage_month
                SET reserved_paise = reserved_paise - totals.charge,
                    spend_paise = spend_paise + totals.charge
                FROM totals WHERE product = %s AND month = %s AND totals.calls > 0
                RETURNING totals.calls
                """,
                (product, month, before, product, month),
            ).fetchone()
            return row[0] if row else 0

    def finish(self, key: str, month: str, usage: Usage) -> None:
        with connect(self.dsn) as db:
            db.execute(
                "SELECT 1 FROM quest_usage_month WHERE product = %s AND month = %s FOR UPDATE",
                (usage.product, month),
            )
            row = db.execute(
                """
                SELECT reservation, outcome FROM quest_usage_calls
                WHERE key = %s AND product = %s AND month = %s
                """,
                (key, usage.product, month),
            ).fetchone()
            if row is None and usage.outcome == "limit_reached":
                db.execute(
                    """
                    INSERT INTO quest_usage_calls
                        (key, product, month, part, service, at, outcome, charge_basis)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING
                    """,
                    (
                        key,
                        usage.product,
                        month,
                        usage.part,
                        usage.service,
                        usage.at,
                        usage.outcome,
                        "none",
                    ),
                )
            if row is None:
                return
            reservation, outcome = row
            charged, basis = reconcile(usage, reservation)
            if outcome is not None:
                if outcome != "abandoned" or charged <= reservation:
                    return
                charged -= reservation
                reservation = 0
            db.execute(
                """
                UPDATE quest_usage_calls
                SET at = %s, part = %s, service = %s, input_tokens = %s,
                    output_tokens = %s, cost_paise = %s, outcome = %s, charge_basis = %s,
                    audio_seconds = %s, characters = %s
                WHERE key = %s
                """,
                (
                    usage.at,
                    usage.part,
                    usage.service,
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.cost_paise,
                    usage.outcome,
                    basis,
                    usage.audio_seconds,
                    usage.characters,
                    key,
                ),
            )
            db.execute(
                """
                UPDATE quest_usage_month
                SET reserved_paise = reserved_paise - %s, spend_paise = spend_paise + %s
                WHERE product = %s AND month = %s
                """,
                (reservation, charged, usage.product, month),
            )
