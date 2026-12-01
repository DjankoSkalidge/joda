"""Running a split-label --remote session: on a phone, tablet or another computer on this network (ADR 0046)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import TextIO

from fastapi import FastAPI

from jdas.device.serve import DEFAULT_PORT, choose_host, serve_session
from jdas.label_split import SplitSession
from jdas.label_split_web.app import COMMAND, create_split_app


def run_split_session(session: SplitSession, host: str | None = None, port: int | None = None, project: str = "",
                      out: TextIO = sys.stdout) -> None:
    """Serve `session` until Finish is tapped or Ctrl+C; every decision is saved already."""

    def make_app(token: str, host: str, port: int, finish: Callable[[], None]) -> FastAPI:
        return create_split_app(session, token, host, port, project=project, finish=finish)

    serve_session(make_app, choose_host(host), DEFAULT_PORT if port is None else port, out, COMMAND)
