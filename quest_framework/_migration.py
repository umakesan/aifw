"""Guard stored data before creating renamed tables."""


def require_renamed_tables(db, suffixes: tuple[str, ...]) -> None:
    statements = []
    for suffix in suffixes:
        old, new = f"aifw_{suffix}", f"quest_{suffix}"
        row = db.execute(
            "SELECT to_regclass(%s), to_regclass(%s)", (old, new)
        ).fetchone()
        if row[0] is not None and row[1] is None:
            statements.append(f"ALTER TABLE {old} RENAME TO {new};")
    if statements:
        raise RuntimeError(
            "Rename existing tables before starting:\n" + "\n".join(statements)
        )
