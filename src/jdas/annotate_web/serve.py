"""Running a `jdas annotate --remote` session: on a phone, tablet or another computer on this network (ADR 0036)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import TextIO

from fastapi import FastAPI

from jdas.annotate_web.app import COMMAND, create_remote_app
from jdas.annotation import AnnotationSession
from jdas.device.serve import DEFAULT_PORT, choose_host, serve_session


def run_remote_session(session: AnnotationSession, host: str | None = None, port: int | None = None,
                       project: str = "", out: TextIO = sys.stdout) -> None:
    """Serve `session` until Finish is tapped or Ctrl+C; like closing the window, it drops unsaved Boxes."""

    def make_app(token: str, host: str, port: int, finish: Callable[[], None]) -> FastAPI:
        return create_remote_app(session, token, host, port, project=project, finish=finish)

    serve_session(make_app, choose_host(host), DEFAULT_PORT if port is None else port, out, COMMAND)
