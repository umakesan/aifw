"""Guard stored data before creating renamed tables."""


def require_renamed_tables(db, suffixes: tuple[str, ...]) -> None:
    schema = db.execute("SELECT current_schema()").fetchone()[0]
    if isinstance(schema, bytes):
        schema = schema.decode("utf-8")
    quoted_schema = '"' + schema.replace('"', '""') + '"'
    statements = []
    for suffix in suffixes:
        old, new = f"aifw_{suffix}", f"quest_{suffix}"
        row = db.execute(
            "SELECT to_regclass(format('%%I.%%I', %s::text, %s::text)), "
            "to_regclass(format('%%I.%%I', %s::text, %s::text))",
            (schema, old, schema, new),
        ).fetchone()
        if row[0] is not None and row[1] is None:
            statements.append(f"ALTER TABLE {quoted_schema}.{old} RENAME TO {new};")
    if statements:
        raise RuntimeError(
            "Rename existing tables before starting:\n" + "\n".join(statements)
        )
