"""Single-connection media ingress pinned to an explicitly enrolled network endpoint."""

from __future__ import annotations

import base64
from http.client import HTTPConnection, HTTPSConnection, HTTPException
from ipaddress import ip_address, ip_network
import os
import secrets
import socket
from threading import Event, Thread
from typing import BinaryIO
from urllib.parse import SplitResult, unquote, urlsplit, urlunsplit


def validate_endpoint(locator: str) -> SplitResult:
    """Require a literal camera address in an explicit operator CIDR."""
    try:
        url = urlsplit(locator)
        host = url.hostname
        if host is None or "%" in host or url.fragment:
            raise ValueError
        address = ip_address(host)
        if address.is_unspecified or address.is_multicast or address.is_link_local or address.is_reserved:
            raise ValueError
        if getattr(address, "ipv4_mapped", None) is not None:
            raise ValueError
        configured = os.environ.get("CROWDDNA_LIVE_NETWORKS", "")
        allowed = [ip_network(value.strip()) for value in configured.split(",") if value.strip()]
        if not any(address in network for network in allowed):
            raise ValueError
        if url.port == 0 or url.scheme not in {"http", "https", "rtsp"}:
            raise ValueError
        return url
    except ValueError:
        raise ValueError("Camera address falls outside the configured network policy.") from None


def _close(socket_: socket.socket) -> None:
    try:
        socket_.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    socket_.close()


class NetworkInlet:
    """Relay one enrolled stream through an ephemeral loopback socket."""

    def __init__(self, locator: str) -> None:
        self.upstream = validate_endpoint(locator)
        self._stop = Event()
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(1)
        self._listener.settimeout(2)
        self._peer: socket.socket | None = None
        self._remote: socket.socket | None = None
        self._worker = Thread(target=self._serve, name="live-network-inlet", daemon=True)
        host = f"127.0.0.1:{self._listener.getsockname()[1]}"
        if self.upstream.scheme == "rtsp":
            credentials = self.upstream.netloc.rsplit("@", 1)[0] + "@" if self.upstream.username is not None else ""
            self.locator = urlunsplit(("rtsp", credentials + host, self.upstream.path, self.upstream.query, ""))
            self.path = ""
        else:
            self.path = "/" + secrets.token_urlsafe(18)
            self.locator = "http://" + host + self.path

    def start(self) -> None:
        """Start accepting the single decoder connection."""
        self._worker.start()

    def close(self) -> None:
        """Interrupt both relay directions and wait for the ingress worker."""
        self._stop.set()
        for sock in (self._listener, self._peer, self._remote):
            if sock is not None:
                _close(sock)
        if self._worker.is_alive():
            self._worker.join(timeout=6)

    def _serve(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    peer, _ = self._listener.accept()
                    break
                except TimeoutError:
                    continue
            else:
                return
            self._peer = peer
            _close(self._listener)
            with peer:
                peer.settimeout(5)
                if self.upstream.scheme == "rtsp":
                    self._rtsp(peer)
                else:
                    self._http(peer)
        except (OSError, HTTPException, ValueError):
            pass

    def _http(self, peer: socket.socket) -> None:
        with peer.makefile("rb") as request:
            line = request.readline(8192)
            if line.split()[:2] != [b"GET", self.path.encode()]:
                return
            consumed = 0
            while True:
                line = request.readline(8192)
                consumed += len(line)
                if not line or consumed > 32768:
                    return
                if line == b"\r\n":
                    break
        connection_type = HTTPSConnection if self.upstream.scheme == "https" else HTTPConnection
        connection = connection_type(str(self.upstream.hostname), self.upstream.port, timeout=5)
        try:
            connection.connect()
            self._remote = connection.sock
            path = self.upstream.path or "/"
            if self.upstream.query:
                path += "?" + self.upstream.query
            headers = {}
            if self.upstream.username is not None:
                pair = unquote(self.upstream.username) + ":" + unquote(self.upstream.password or "")
                headers["Authorization"] = "Basic " + base64.b64encode(pair.encode()).decode("ascii")
            connection.request("GET", path, headers=headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    return
                peer.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n")
                while not self._stop.is_set():
                    block = response.read1(65536)
                    if not block:
                        return
                    peer.sendall(block)
        finally:
            connection.close()

    def _rtsp(self, peer: socket.socket) -> None:
        with socket.create_connection((str(self.upstream.hostname), self.upstream.port or 554), timeout=5) as upstream:
            self._remote = upstream
            sender = Thread(target=self._forward_requests, args=(peer, upstream), name="live-rtsp-control", daemon=True)
            sender.start()
            try:
                with upstream.makefile("rb") as message:
                    while not self._stop.is_set() and self._forward_rtsp_message(message, peer):
                        pass
            finally:
                _close(upstream)
                _close(peer)
                sender.join(timeout=5)

    def _forward_requests(self, peer: socket.socket, upstream: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                try:
                    block = peer.recv(65536)
                except TimeoutError:
                    continue
                if not block:
                    return
                upstream.sendall(block)
        except OSError:
            return

    @staticmethod
    def _forward_rtsp_message(source: BinaryIO, destination: socket.socket) -> bool:
        first = source.read(1)
        if first == b"$":
            header = source.read(3)
            if len(header) != 3:
                return False
            size = int.from_bytes(header[1:], "big")
            data = source.read(size)
            if len(data) != size:
                return False
            destination.sendall(first + header + data)
            return True
        if first != b"R":
            return False
        status = first + source.readline(8192)
        values = status.split()
        if len(values) < 2 or values[0] != b"RTSP/1.0" or not values[1].isdigit() or 300 <= int(values[1]) < 400:
            return False
        headers = bytearray(status)
        size = None
        while len(headers) < 32768:
            line = source.readline(8192)
            if not line:
                return False
            headers.extend(line)
            if line == b"\r\n":
                break
            key, _, value = line.partition(b":")
            if key.lower() == b"content-length":
                if size is not None or not value.strip().isdigit():
                    return False
                size = int(value)
                if size > 1024**2:
                    return False
        else:
            return False
        data = source.read(size or 0)
        if len(data) != (size or 0):
            return False
        destination.sendall(headers + data)
        return True
