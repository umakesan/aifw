"""A test whose library work sends at interpreter exit, as a tracer's flush does.

It is run only by `test_proof_runner`, in its own proof process.
"""

import atexit
import socket
import unittest


def _send_at_exit() -> None:
    # 192.0.2.1 is a documentation address (RFC 5737): nothing answers there.
    with socket.socket() as sock:
        sock.settimeout(0.2)
        try:
            sock.connect(("192.0.2.1", 9))
        except (AssertionError, OSError):
            pass


class SendsAtExit(unittest.TestCase):
    def test_registers_a_send_for_exit(self):
        atexit.register(_send_at_exit)
