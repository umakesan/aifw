"""Fixture tests may communicate only inside the developer's own machine."""

import socket
from contextlib import contextmanager
from ipaddress import ip_address
from socket import AF_INET, AF_INET6
from unittest.mock import patch


def _local_host(host: str | bytes | None) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii")
    if host is None or host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _guards(attempts: list[str]) -> dict[str, object]:
    resolve = socket.getaddrinfo
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    sendto = socket.socket.sendto

    def check(host):
        if not _local_host(host):
            attempts.append("external_endpoint")
            raise AssertionError("External network is disabled in the framework proof")

    def guarded_resolve(host, *args, **kwargs):
        check(host)
        return resolve(host, *args, **kwargs)

    def guarded_connect(sock, address):
        if sock.family in {AF_INET, AF_INET6}:
            check(address[0])
        return connect(sock, address)

    def guarded_connect_ex(sock, address):
        if sock.family in {AF_INET, AF_INET6}:
            check(address[0])
        return connect_ex(sock, address)

    def guarded_sendto(sock, *args, **kwargs):
        if sock.family in {AF_INET, AF_INET6}:
            check(args[-1][0])
        return sendto(sock, *args, **kwargs)

    return {
        "getaddrinfo": guarded_resolve,
        "connect": guarded_connect,
        "connect_ex": guarded_connect_ex,
        "sendto": guarded_sendto,
    }


def guard_until_exit() -> list[str]:
    """Block outside connections for the rest of the process, exit work included.

    Nothing restores the socket functions, so a library thread or exit handler
    that sends after the tests is blocked and counted too.
    """
    attempts: list[str] = []
    guards = _guards(attempts)
    socket.getaddrinfo = guards.pop("getaddrinfo")  # type: ignore[assignment]
    for name, guard in guards.items():
        setattr(socket.socket, name, guard)
    return attempts


@contextmanager
def zero_egress():
    """Block outside connections inside the block, for a nested check."""
    attempts: list[str] = []
    guards = _guards(attempts)
    with (
        patch.object(socket, "getaddrinfo", guards["getaddrinfo"]),
        patch.object(socket.socket, "connect", guards["connect"]),
        patch.object(socket.socket, "connect_ex", guards["connect_ex"]),
        patch.object(socket.socket, "sendto", guards["sendto"]),
    ):
        yield attempts
