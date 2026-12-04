"""Running a sort-boxes --remote session: on a phone, tablet or another computer on this network (ADR 0050)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import TextIO

from fastapi import FastAPI

from jdas.device.serve import DEFAULT_PORT, choose_host, serve_session
from jdas.sorting import SortSession
from jdas.sorting_web.app import COMMAND, create_sort_app


def run_sort_session(session: SortSession, host: str | None = None, port: int | None = None, project: str = "",
                      out: TextIO = sys.stdout) -> None:
    """Serve `session` until Finish is tapped or Ctrl+C; every decision is saved already."""

    def make_app(token: str, host: str, port: int, finish: Callable[[], None]) -> FastAPI:
        return create_sort_app(session, token, host, port, project=project, finish=finish)

    serve_session(make_app, choose_host(host), DEFAULT_PORT if port is None else port, out, COMMAND)
