"""Product-owned PostgreSQL usage accounting."""

from psycopg import connect

from aifw.core.usage import Usage


class PostgresUsageSink:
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
                    INSERT INTO aifw_usage_calls (key, product, month, part, service, at, outcome)
                    VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING
                    """,
                    (
                        key,
                        usage.product,
                        month,
                        usage.part,
                        usage.service,
                        usage.at,
                        usage.outcome,
                    ),
                )
                return
            db.execute(
                "SELECT 1 FROM aifw_usage_month WHERE product = %s AND month = %s FOR UPDATE",
                (usage.product, month),
            )
            row = db.execute(
                """
                UPDATE aifw_usage_calls
                SET at = %s, part = %s, service = %s, input_tokens = %s,
                    output_tokens = %s, cost_paise = %s, outcome = %s
                WHERE key = %s AND product = %s AND month = %s AND outcome IS NULL
                RETURNING reservation
                """,
                (
                    usage.at,
                    usage.part,
                    usage.service,
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.cost_paise,
                    usage.outcome,
                    key,
                    usage.product,
                    month,
                ),
            ).fetchone()
            if row is not None and usage.cost_paise is not None:
                db.execute(
                    """
                    UPDATE aifw_usage_month
                    SET reserved_paise = reserved_paise - %s, spend_paise = spend_paise + %s
                    WHERE product = %s AND month = %s
                    """,
                    (row[0], usage.cost_paise, usage.product, month),
                )
