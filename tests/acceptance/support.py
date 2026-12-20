"""Shared observations for the independent synthetic scenarios."""

import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = Path(
    os.environ.get(
        "QUEST_SDLC_STATE",
        Path.home() / "stack-eval/firstmate/data/aifw-framework-sdlc/state",
    )
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def framework_files():
    """Include tracked framework files, deletions and new non-ignored files."""
    paths = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                "quest_framework",
                "aifw",
                "kit",
                "examples",
                "scripts",
                "clients",
                "pyproject.toml",
                "uv.lock",
            ],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    return {p: digest(ROOT / p) if (ROOT / p).is_file() else None for p in paths if p}
