"""The proof runner blocks and counts outside connections until its process ends."""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ProofRunnerTest(unittest.TestCase):
    def test_a_send_from_an_exit_handler_is_blocked_and_counted(self):
        result = subprocess.run(
            [sys.executable, "scripts/prove.py", "--test", "exit_send_fixture"],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        output = result.stdout + result.stderr
        self.assertIn("Blocked outside connection attempts: 1", output)
        self.assertEqual(result.returncode, 1, output)
