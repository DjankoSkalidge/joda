"""`jdas serve`: run the Dashboard for one Project on this machine only (ADR 0012)."""

from __future__ import annotations

import secrets
import socket
import sys
import webbrowser
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn

from jdas.dashboard.app import create_app
from jdas.dashboard.commands import Commands
from jdas.dashboard.annotating import Annotating
from jdas.dashboard.sorting import Sorting
from jdas.dashboard.train_queue import Queue
from jdas.errors import JdasError
from jdas.project_layout import PROJECT_FILENAME

DEFAULT_PORT = 8359
MAX_PORT = 65535


class PortInUse(JdasError):
    """Another socket listens on the port."""


def serve(
    project: Path, port: int = DEFAULT_PORT, open_browser: bool = True, dev_page: str | None = None,
    api_docs: bool = False,
) -> None:
    """Serve the Dashboard on 127.0.0.1 until Ctrl+C.

    `dev_page` is a Vite dev server's address (e.g. http://127.0.0.1:5173), which
    passes /api and /signin on to this server: the link then opens the page there.
    """
    project = project.expanduser().resolve()
    if not (project / PROJECT_FILENAME).is_file():
        raise JdasError(f"{project} is not a Project (it has no {PROJECT_FILENAME}); start one with 'jdas init'")
    page = check_dev_page(dev_page) if dev_page else None
    # The dev server passes requests on to one port (JDAS_PORT), so with it a taken port stays an error.
    sock = listen(port) if page else listen_from(port, lambda message: print(message, file=sys.stderr))
    port = sock.getsockname()[1]  # the port chosen, for --port 0
    token = secrets.token_urlsafe(32)
    url = f"{page or f'http://127.0.0.1:{port}'}/signin?token={token}"
    print(f"Dashboard for {project}:\n  {url}\nCtrl+C to stop.", file=sys.stderr)
    if open_browser:
        webbrowser.open(url)  # the socket already listens, so the browser's request waits for the server
    commands = Commands()
    sorting = Sorting()
    annotating = Annotating()
    queue = Queue(project, commands)
    if queue.state().paused:
        print("The Train queue has runs waiting; it is paused until you resume it on the Dashboard.", file=sys.stderr)
    app = create_app(project, token, port, commands=commands, api_docs=api_docs, dev_page=page,
                     sorting=sorting, annotating=annotating, queue=queue)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    try:
        server.run(sockets=[sock])
    finally:
        queue.close()  # no next run starts; the one running runs on, and the queue stays in its file
        commands.close()  # the commands it started keep running (ADR 0015)
        # Annotate and Sort Boxes write their log lines, and let go of the Pool (ADR 0047)
        annotating.close_all()
        sorting.close_all()


def check_dev_page(url: str) -> str:
    """A dev server address on this machine, without a trailing slash."""
    parts = urlsplit(url)
    if parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost") or parts.path not in ("", "/"):
        raise JdasError(f"--dev-page {url} must be a dev server on this machine, e.g. http://127.0.0.1:5173")
    return url.rstrip("/")


def listen_from(port: int, warn: Callable[[str], None]) -> socket.socket:
    """A socket listening on `port`, or else on the first free port after it, with a warning for each taken one."""
    while True:
        try:
            return listen(port)
        except PortInUse:
            if port == 0 or port >= MAX_PORT:
                raise
            warn(f"jdas serve: warning: port {port} is in use (maybe by another 'jdas serve'); trying {port + 1}")
            port += 1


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
        raise PortInUse(f"port {port} is in use (maybe by another 'jdas serve'); choose another with --port") from e
    return sock
