"""Run synthetic Python tests with non-loopback connections blocked."""

import argparse
import os
import sys
import unittest
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pattern", default="test*.py")
    selection.add_argument("--test", action="append", help="Run an exact unittest ID")
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "tests")]
    os.environ["AIFW_ZERO_EGRESS"] = "1"
    from zero_egress import zero_egress

    with zero_egress() as attempts:
        loader = unittest.defaultTestLoader
        if options.test:
            suite = loader.loadTestsFromNames(options.test)
        else:
            suite = loader.discover(str(root / "tests"), pattern=options.pattern)
        outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"Blocked outside connection attempts: {len(attempts)}")
    if options.require_all and outcome.skipped:
        print(f"Required proof incomplete: {len(outcome.skipped)} tests skipped")
    return int(
        not outcome.wasSuccessful()
        or bool(attempts)
        or (options.require_all and bool(outcome.skipped))
    )


if __name__ == "__main__":
    raise SystemExit(main())
