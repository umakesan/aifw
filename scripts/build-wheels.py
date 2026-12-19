"""Build the framework and optional kit in a temporary directory."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="quest_framework-wheels-") as output:
        for package in (root, root / "kit"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "build",
                    "--wheel",
                    "--no-isolation",
                    "--outdir",
                    output,
                    str(package),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
