"""What the servers that a phone or tablet reaches share: signing in, one device at a time, and the page (ADR 0036).

`annotate --remote` and `split-label` (ADR 0046) each serve one session to one device. Both
listen beyond this machine, so they trust less than the Dashboard does (ADR 0012), and can do less:
- a request needs the session's token, which only the printed link and QR code carry; it is
  swapped for a SameSite=Strict cookie on /signin, as in the Dashboard;
- the Host header must be the address it listens on (against DNS rebinding), and a change must
  come from its own page: JSON with the header X-Jdas: 1, from its own origin;
- one device at a time: signing in, or "Use it here", hands the session to that device, and
  the one before gets 423 from then on.
"""

from __future__ import annotations

import logging
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from jdas.dashboard.app import built_page, sends_nothing
from jdas.dashboard.models import ErrorDetail  # one model for every server's errors

log = logging.getLogger(__name__)

_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


ERRORS: dict[int | str, dict[str, Any]] = {code: {"model": ErrorDetail} for code in (400, 401, 409, 423, 500)}


class Stale(Exception):
    """The page asked for a position the session is not at (a second tap, or another tab)."""


@dataclass
class DeviceApp:
    app: FastAPI
    signed_in: Callable[[Request], None]  # a dependency: the request has the session's token
    this_device: Callable[[Request], None]  # a dependency: and it comes from the device that has the session
    lock: threading.Lock  # one request at a time changes or reads the session


def placeholder(title: str, command: str) -> str:
    """The page shown when the front end is not built."""
    return f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title}</title><body style="background:#000;color:#eee;font-family:system-ui;padding:2rem">
<h1>The page is not built</h1><p>Build it on the computer that runs jdas:
<code>cd frontend &amp;&amp; npm run build</code>, then start <code>{command}</code> again.</p>"""


def device_app(
    title: str, command: str, token: str, host: str, port: int, page_file: str,
    state: Callable[[], BaseModel], state_model: type[BaseModel], page: Path | None = None,
) -> DeviceApp:
    """The app for one session at http://`host`:`port`, showing `page_file` of the built front end.

    `state` is the session's state as the page gets it, answered by "Use it here" (/api/claim).
    The caller adds its own API under /api, then calls `finish_routes` for the catch-alls.
    """
    page = built_page() if page is None else page
    origin = f"http://{host}:{port}"
    token_cookie, device_cookie = f"jdas_device_token_{port}", f"jdas_device_{port}"
    lock = threading.Lock()
    device = {"id": ""}  # the device that has the session now; none until someone signs in
    app = FastAPI(
        title=title, version="see jdas", responses=ERRORS, docs_url=None, redoc_url=None,
        openapi_url=None, generate_unique_id_function=lambda route: route.name,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[host])

    def signed_in(request: Request) -> None:
        if not secrets.compare_digest(request.cookies.get(token_cookie, ""), token):
            raise HTTPException(401, f"open the link or scan the QR code that '{command}' printed")

    def this_device(request: Request) -> None:
        signed_in(request)
        if not device["id"] or not secrets.compare_digest(request.cookies.get(device_cookie, ""), device["id"]):
            raise HTTPException(423, "this session is open on another device now")

    def claim(response: Response) -> None:
        device["id"] = secrets.token_urlsafe(16)
        response.set_cookie(device_cookie, device["id"], httponly=True, samesite="strict")

    @app.middleware("http")
    async def only_this_page_changes_things(request: Request, call_next):
        # As in the Dashboard (ADR 0015): a form or another site's page cannot send JSON with a header of its own.
        if request.method not in _SAFE_METHODS:
            if request.headers.get("origin") != origin:
                return JSONResponse({"detail": "only the page itself may do this"}, status_code=403)
            is_json = request.headers.get("content-type", "").startswith("application/json")
            json_or_nothing = sends_nothing(request) or is_json
            if not json_or_nothing or request.headers.get("x-jdas") != "1":
                return JSONResponse({"detail": "send JSON with the header X-Jdas: 1"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(Stale)
    async def stale(request: Request, error: Stale) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(ValueError)
    async def bad_value(request: Request, error: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(OSError)
    async def not_written(request: Request, error: OSError) -> JSONResponse:
        log.exception("%s: %s %s failed", command, request.method, request.url.path)
        return JSONResponse({"detail": f"could not write to the Pool: {error}"}, status_code=500)

    @app.post("/api/claim", name="claim", dependencies=[Depends(signed_in)], response_model=state_model)
    def claim_session(response: Response) -> Any:
        """Take the session over from the device that has it ("Use it here")."""
        with lock:
            claim(response)
            return state()

    @app.get("/signin", include_in_schema=False)
    def signin(token_given: str = Query("", alias="token")) -> Response:
        if not secrets.compare_digest(token_given, token):
            raise HTTPException(401, "this link is from an earlier session; scan the QR code it printed now")
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(token_cookie, token, httponly=True, samesite="strict")
        with lock:
            claim(response)
        return response

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        target = page / page_file
        if not target.is_file():
            return HTMLResponse(placeholder(title, command))
        return FileResponse(target, headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{name}", include_in_schema=False)
    def asset(name: str) -> Response:
        root = (page / "assets").resolve()
        target = (root / name).resolve()
        if target.parent != root or not target.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(target, headers={"Cache-Control": "public, max-age=31536000, immutable"})

    return DeviceApp(app, signed_in, this_device, lock)


def finish_routes(app: FastAPI) -> None:
    """The catch-all for unknown API paths; added last, after the app's own API."""

    @app.get("/api/{rest:path}", include_in_schema=False)
    def no_such_api(rest: str) -> None:
        raise HTTPException(404, "no such API")
