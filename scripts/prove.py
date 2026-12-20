"""Run synthetic Python tests with non-loopback connections blocked.

The block stays in place until the process ends, so work that libraries do
at exit, such as a tracer's final flush, is blocked and counted as well.
The count and the exit status are given only after that exit work.
"""

import argparse
import atexit
import os
import sys
import unittest
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pattern", default="test*.py")
    selection.add_argument("--test", action="append", help="Run an exact unittest ID")
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "tests")]
    os.environ["QUEST_ZERO_EGRESS"] = "1"
    from zero_egress import guard_until_exit

    attempts = guard_until_exit()
    failed = [True]

    def report() -> None:
        # Registered first, so it runs after every other exit handler.
        print(f"Blocked outside connection attempts: {len(attempts)}")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(int(failed[0] or bool(attempts)))

    atexit.register(report)
    loader = unittest.defaultTestLoader
    if options.test:
        suite = loader.loadTestsFromNames(options.test)
    else:
        suite = loader.discover(str(root / "tests"), pattern=options.pattern)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    incomplete = options.require_all and bool(outcome.skipped)
    if incomplete:
        print(f"Required proof incomplete: {len(outcome.skipped)} tests skipped")
    failed[0] = not outcome.wasSuccessful() or incomplete


if __name__ == "__main__":
    main()
