"""`jdas serve`: run the Dashboard for one Project on this machine only (ADR 0012)."""

from __future__ import annotations

import secrets
import socket
import sys
import webbrowser
from pathlib import Path

import uvicorn

from jdas.dashboard.app import create_app
from jdas.pool import JdasError
from jdas.project import PROJECT_FILENAME

DEFAULT_PORT = 8359


def serve(project: Path, port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    """Serve the Dashboard on 127.0.0.1 until Ctrl+C."""
    project = project.expanduser().resolve()
    if not (project / PROJECT_FILENAME).is_file():
        raise JdasError(f"{project} is not a Project (it has no {PROJECT_FILENAME}); start one with 'jdas init'")
    sock = listen(port)
    token = secrets.token_urlsafe(32)
    url = f"http://127.0.0.1:{port}/?token={token}"
    print(f"Dashboard for {project}:\n  {url}\nCtrl+C to stop.", file=sys.stderr)
    if open_browser:
        webbrowser.open(url)  # the socket already listens, so the browser's request waits for the server
    app = create_app(project, token, port)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    server.run(sockets=[sock])


def listen(port: int) -> socket.socket:
    """A socket listening on 127.0.0.1:`port`, never on other addresses; a taken port is an error."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # Lets a restarted server take its port back at once; a port another socket listens on stays refused.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
        sock.listen(128)
    except OSError as e:
        sock.close()
        raise JdasError(f"port {port} is in use (maybe by another 'jdas serve'); choose another with --port") from e
    return sock
