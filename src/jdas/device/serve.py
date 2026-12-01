"""Running a device session: the address, the link and QR code, and the server (ADR 0036, ADR 0047).

`jdas annotate --remote` (jdas.annotate_web.serve) and `jdas split-label --remote`
(jdas.label_split_web.serve) each make their app (on jdas.device.app) and run it with serve_session.
"""

from __future__ import annotations

import ipaddress
import secrets
import socket
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, TextIO

from jdas.errors import JdasError

if TYPE_CHECKING:
    from fastapi import FastAPI

DEFAULT_PORT = 8360  # one above jdas serve's 8359
# What a device session prints before its link, so the Dashboard can find it in the command's output.
LINK_PREFIX = "Open on your device: "
MAX_PORT = 65535
# Tailscale and other VPNs hand out these; like a home network, only the owner's devices are on it.
_SHARED = ipaddress.ip_network("100.64.0.0/10")


class AddressRefused(JdasError):
    """The address to listen on is not one of this computer's addresses on a home network."""


class PortInUse(JdasError):
    """Another socket listens on the port."""


def lan_address() -> str | None:
    """This computer's address on the network its default route goes through, or None without one."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # a UDP connect sends nothing: it only picks the route
            address = probe.getsockname()[0]
        except OSError:
            return None
    return None if ipaddress.ip_address(address).is_loopback else address


def choose_host(host: str | None, find: Callable[[], str | None] = lan_address) -> str:
    """The address to listen on: `host`, or else the one on the home network. Never every address at once."""
    if host is None:
        host = find()
        if host is None:
            raise AddressRefused("this computer is on no network; connect it to the Wi-Fi the device is on, "
                                 "or pass --host with one of its addresses")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise AddressRefused(f"--host {host} is not an IPv4 address such as 192.168.1.20") from None
    if address.version != 4:
        raise AddressRefused(f"--host {host}: only IPv4 addresses, such as 192.168.1.20")
    if address.is_unspecified:
        raise AddressRefused(f"--host {host} would listen on every network at once; pass the address on the "
                             "home network, such as 192.168.1.20")
    if not (address.is_private or address.is_loopback or address in _SHARED):
        raise AddressRefused(f"{host} is a public address: --remote only listens on a home network "
                             "(such as 192.168.x.x or 10.x.x.x)")
    return host


def listen(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
        sock.listen(16)
    except OSError as e:
        sock.close()
        if e.errno in (99, 49):  # EADDRNOTAVAIL on Linux and macOS: not one of this computer's addresses
            raise AddressRefused(f"{host} is not one of this computer's addresses") from e
        raise PortInUse(f"port {port} on {host} is in use; choose another with --port") from e
    return sock


def listen_from(host: str, port: int, warn: Callable[[str], None], command: str) -> socket.socket:
    """A socket on `port`, or else on the first free port after it, with a warning for each taken one."""
    while True:
        try:
            return listen(host, port)
        except PortInUse:
            if port == 0 or port >= MAX_PORT:
                raise
            warn(f"{command}: warning: port {port} is in use; trying {port + 1}")
            port += 1


def print_link(url: str, out: TextIO) -> None:
    """The link, with a QR code to scan with the device's camera (left out when segno is missing)."""
    print(f"{LINK_PREFIX}{url}", file=out)
    try:
        import segno
    except ImportError:
        pass
    else:
        segno.make(url, error="m").terminal(out=out, compact=True)
    print("Scan the code with the phone or tablet's camera, or type the link into its browser.\n"
          "It must be on the same network as this computer. Finish on the page, or Ctrl+C here, ends the session.",
          file=out, flush=True)


# Makes the app for one session from its token, address, port, and what ends it.
MakeApp = Callable[[str, str, int, Callable[[], None]], "FastAPI"]


def serve_session(make_app: MakeApp, host: str, port: int = DEFAULT_PORT, out: TextIO = sys.stdout,
                  command: str = "jdas annotate --remote") -> None:
    """Serve one session's app (annotate --remote, split-label --remote) until its page finishes it, or Ctrl+C."""
    import uvicorn

    sock = listen_from(host, port, lambda message: print(message, file=sys.stderr), command)
    port = sock.getsockname()[1]
    token = secrets.token_urlsafe(24)
    server: uvicorn.Server | None = None

    def finish() -> None:
        if server is not None:
            server.should_exit = True

    app = make_app(token, host, port, finish)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    url = f"http://{host}:{port}/signin?token={token}"
    print_link(url, out)
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        pass  # Ctrl+C, or Stop in the Dashboard: the ordinary way to end a session started here
    finally:
        sock.close()
