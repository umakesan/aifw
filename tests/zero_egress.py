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


@contextmanager
def zero_egress():
    attempts: list[str] = []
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

    with (
        patch.object(socket, "getaddrinfo", guarded_resolve),
        patch.object(socket.socket, "connect", guarded_connect),
        patch.object(socket.socket, "connect_ex", guarded_connect_ex),
        patch.object(socket.socket, "sendto", guarded_sendto),
    ):
        yield attempts
