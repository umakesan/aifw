"""Product-owned PostgreSQL usage rows and monthly cap. Install `aifw[usage]`."""

from psycopg import connect

from aifw.core.usage import Usage, reconcile


class PostgresUsageSink:
    """A `UsageSink` that keeps content-free usage rows in the product's database.

    Each call row records its reservation and, once finished, `charge_basis`:
    `cost` when the known cost was booked, `bound` when a successful call with
    no reported cost booked its reservation, and `none` when nothing was booked.
    """

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def setup(self) -> None:
        with connect(self.dsn) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS aifw_usage_month (
                    product text NOT NULL, month text NOT NULL,
                    spend_paise bigint NOT NULL DEFAULT 0,
                    reserved_paise bigint NOT NULL DEFAULT 0,
                    PRIMARY KEY (product, month)
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS aifw_usage_calls (
                    key text PRIMARY KEY, product text NOT NULL, month text NOT NULL,
                    reservation bigint NOT NULL DEFAULT 0, at timestamptz, part text,
                    service text, input_tokens bigint, output_tokens bigint,
                    cost_paise bigint, outcome text
                )
                """)
            db.execute(
                "ALTER TABLE aifw_usage_calls ADD COLUMN IF NOT EXISTS charge_basis text"
            )

    def reserve(
        self,
        key: str,
        product: str,
        month: str,
        upper_paise: int,
        limit_paise: int | None,
    ) -> bool:
        with connect(self.dsn) as db:
            db.execute(
                "INSERT INTO aifw_usage_month (product, month) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (product, month),
            )
            row = db.execute(
                """
                SELECT spend_paise, reserved_paise FROM aifw_usage_month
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
                "INSERT INTO aifw_usage_calls (key, product, month, reservation) VALUES (%s,%s,%s,%s)",
                (key, product, month, upper_paise),
            )
            db.execute(
                """
                UPDATE aifw_usage_month SET reserved_paise = reserved_paise + %s
                WHERE product = %s AND month = %s
                """,
                (upper_paise, product, month),
            )
        return True

    def finish(self, key: str, month: str, usage: Usage) -> None:
        with connect(self.dsn) as db:
            if usage.outcome == "limit_reached":
                db.execute(
                    """
                    INSERT INTO aifw_usage_calls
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
                return
            db.execute(
                "SELECT 1 FROM aifw_usage_month WHERE product = %s AND month = %s FOR UPDATE",
                (usage.product, month),
            )
            row = db.execute(
                """
                SELECT reservation FROM aifw_usage_calls
                WHERE key = %s AND product = %s AND month = %s AND outcome IS NULL
                """,
                (key, usage.product, month),
            ).fetchone()
            if row is None:
                return
            reservation = row[0]
            charged, basis = reconcile(usage, reservation)
            db.execute(
                """
                UPDATE aifw_usage_calls
                SET at = %s, part = %s, service = %s, input_tokens = %s,
                    output_tokens = %s, cost_paise = %s, outcome = %s, charge_basis = %s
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
                    key,
                ),
            )
            db.execute(
                """
                UPDATE aifw_usage_month
                SET reserved_paise = reserved_paise - %s, spend_paise = spend_paise + %s
                WHERE product = %s AND month = %s
                """,
                (reservation, charged, usage.product, month),
            )
