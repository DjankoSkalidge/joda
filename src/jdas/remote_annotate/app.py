"""The remote annotate server's web app: one AnnotationSession, shown to one device on this network (ADR 0036).

It listens on the home network, not only on this machine, so it trusts less than the
Dashboard does (ADR 0012), and can do less:
- a request needs the session's token, which only the printed link and QR code carry; it is
  swapped for a SameSite=Strict cookie on /signin, as in the Dashboard;
- the Host header must be the address it listens on (against DNS rebinding), and a change must
  come from its own page: JSON with the header X-Jdas: 1, from its own origin;
- one device at a time: signing in, or "Use it here", hands the session to that device, and
  the one before gets 423 from then on;
- it only does what the annotate window does, on the session's own queue: images are asked for
  by their place in the queue, never by a name or a path.
"""

from __future__ import annotations

import io
import logging
import secrets
import threading
from collections.abc import Callable
from typing import Any
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from PIL import Image
from starlette.middleware.trustedhost import TrustedHostMiddleware

from jdas.annotation import AnnotationSession, read_upright
from jdas.box import Box
from jdas.dashboard.app import sends_nothing, built_page
from jdas.palette import label_color
from jdas.remote_annotate.models import (
    At,
    BoxModel,
    ErrorDetail,
    ImageInfo,
    LabelInfo,
    SaveRequest,
    State,
    SummaryModel,
)

log = logging.getLogger(__name__)

PAGE = "annotate.html"
MAX_SIDE = 2560  # the longest side an image is sent with: sharp when zoomed in, small enough for Wi-Fi
JPEG_QUALITY = 85
_KEPT_IMAGES = 4  # encoded images kept, so going back and forth or a prefetch costs no second encoding
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_ERRORS: dict[int | str, dict[str, Any]] = {code: {"model": ErrorDetail} for code in (400, 401, 409, 423, 500)}
_PLACEHOLDER = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>jdas annotate</title><body style="background:#000;color:#eee;font-family:system-ui;padding:2rem">
<h1>The annotate page is not built</h1><p>Build it on the computer that runs jdas:
<code>cd frontend &amp;&amp; npm run build</code>, then start <code>jdas annotate --remote</code> again.</p>"""


class Stale(Exception):
    """The page asked for a position the session is not at (a second tap, or another tab)."""


def create_remote_app(
    session: AnnotationSession, token: str, host: str, port: int, project: str = "",
    finish: Callable[[], None] = lambda: None, page: Path | None = None,
) -> FastAPI:
    """The app for one session, reached at http://`host`:`port`. `finish` ends the session (the Finish button)."""
    page = built_page() if page is None else page
    origin = f"http://{host}:{port}"
    token_cookie, device_cookie = f"jdas_annotate_{port}", f"jdas_device_{port}"
    lock = threading.Lock()  # one request at a time changes or reads the session
    device = {"id": ""}  # the device that has the session now; none until someone signs in
    images = _Images()
    app = FastAPI(
        title="jdas annotate --remote", version="see jdas", responses=_ERRORS, docs_url=None, redoc_url=None,
        openapi_url=None, generate_unique_id_function=lambda route: route.name,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[host])

    def signed_in(request: Request) -> None:
        if not secrets.compare_digest(request.cookies.get(token_cookie, ""), token):
            raise HTTPException(401, "open the link or scan the QR code that 'jdas annotate --remote' printed")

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
                return JSONResponse({"detail": "only the annotate page itself may do this"}, status_code=403)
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
        log.exception("jdas annotate --remote: %s %s failed", request.method, request.url.path)
        return JSONResponse({"detail": f"could not write to the Pool: {error}"}, status_code=500)

    def state() -> State:
        index, total = session.position
        image = None if session.done else ImageInfo(name=session.image_name, error=session.error)
        summary = session.summary
        return State(
            project=project,
            labels=[LabelInfo(name=label, number=i + 1, color=label_color(i), checking=label in session.checking)
                    for i, label in enumerate(session.pool.labels)],
            only=session.only, position=index, total=total, done=session.done, image=image,
            label=session.label, still_to_check=session.still_to_check,
            locked=[_model(box) for box in session.locked], boxes=[_model(box) for box in session.boxes],
            can_go_back=session.can_go_back,
            summary=SummaryModel(annotated=summary.annotated, negative=summary.negative,
                                 skipped=summary.skipped, discarded=summary.discarded),
        )

    def at(request: At) -> None:
        if request.position != session.position[0]:
            raise Stale(f"the session is at image {session.position[0]}, not {request.position}; it moved on")

    @app.get("/api/state", name="getState", dependencies=[Depends(this_device)])
    def get_state() -> State:
        """The current image and its Boxes."""
        with lock:
            return state()

    @app.get("/api/image/{position}", name="getImage", dependencies=[Depends(this_device)],
             responses={200: {"content": {"image/jpeg": {}}}, 404: {"model": ErrorDetail}})
    def get_image(position: int) -> Response:
        """The image at `position` in the queue, upright, as a JPEG at most MAX_SIDE pixels on its longest side."""
        path = session.path_at(position)  # the queue never changes, so this needs no lock
        if path is None:
            raise HTTPException(404, f"the queue has no image {position}")
        data = images.get(path)
        # Another session can be on this port later, with another image at this position.
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/save", name="saveNext", dependencies=[Depends(this_device)])
    def save(request: SaveRequest) -> State:
        """Save the image with these Boxes (none: a Negative sample), and show the next one."""
        with lock:
            at(request)
            if session.done:
                raise Stale("every image has been dealt with")
            if session.error is not None:
                raise ValueError(f"{session.image_name} cannot be read, so it cannot be saved; Skip or Discard it")
            session.set_boxes([Box(b.label, b.cx, b.cy, b.w, b.h) for b in request.boxes])
            session.save_next()
            return state()

    def action(name: str, act: Callable[[], None]) -> Callable[[At], State]:
        def run(request: At) -> State:
            with lock:
                at(request)
                if session.done:
                    raise Stale("every image has been dealt with")
                act()
                return state()
        run.__name__ = name
        return run

    app.post("/api/skip", name="skip", dependencies=[Depends(this_device)],
             description="Leave the image for later: it stays Unannotated.")(action("skip", session.skip))
    app.post("/api/discard", name="discard", dependencies=[Depends(this_device)],
             description="Never use the image in a Training set.")(action("discard", session.discard))

    @app.post("/api/previous", name="previous", dependencies=[Depends(this_device)])
    def previous(request: At) -> State:
        """Show the image before, with its Annotation as saved now; unsaved Boxes are dropped."""
        with lock:
            at(request)
            if not session.can_go_back:
                raise Stale("this is the session's first image")
            session.previous()
            return state()

    @app.post("/api/finish", name="finish", status_code=202, dependencies=[Depends(this_device)])
    def finish_session() -> None:
        """End the session, as closing the window does: unsaved Boxes are dropped."""
        finish()

    @app.post("/api/claim", name="claim", dependencies=[Depends(signed_in)])
    def claim_session(response: Response) -> State:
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

    @app.get("/api/{rest:path}", include_in_schema=False)
    def no_such_api(rest: str) -> None:
        raise HTTPException(404, "no such API")

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        target = page / PAGE
        if not target.is_file():
            return HTMLResponse(_PLACEHOLDER)
        return FileResponse(target, headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{name}", include_in_schema=False)
    def asset(name: str) -> Response:
        root = (page / "assets").resolve()
        target = (root / name).resolve()
        if target.parent != root or not target.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(target, headers={"Cache-Control": "public, max-age=31536000, immutable"})

    return app


def _model(box: Box) -> BoxModel:
    return BoxModel(label=box.label, cx=box.cx, cy=box.cy, w=box.w, h=box.h)


class _Images:
    """Encoded images by path, the last few only."""

    def __init__(self):
        self._lock = threading.Lock()
        self._kept: dict[Path, bytes] = {}

    def get(self, path: Path) -> bytes:
        with self._lock:
            if path in self._kept:
                return self._kept[path]
        data = encode(path)
        with self._lock:
            self._kept[path] = data
            while len(self._kept) > _KEPT_IMAGES:
                del self._kept[next(iter(self._kept))]
        return data


def encode(path: Path) -> bytes:
    """`path` upright, as a JPEG at most MAX_SIDE on its longest side; Boxes are relative, so any size fits them."""
    image, error = read_upright(path)
    if image is None:
        raise HTTPException(404, error or f"cannot read {path.name}")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()
