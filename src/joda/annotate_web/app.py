"""The remote annotate server's web app: one AnnotationSession, shown to one device on this network (ADR 0036).

Signing in, one device at a time and the checks on every request are the device servers' own
(joda.device.app). It only does what the annotate window does, on the session's own queue:
images are asked for by their place in the queue, never by a name or a path. `joda serve` holds
a session on this computer itself (joda.dashboard.annotating); this server is for a phone or tablet.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import Response

from joda.annotate_web.models import (
    AnnotateAt,
    AnnotateSaveRequest,
    AnnotateState,
    annotate_state,
    boxes_of,
    why_stale,
)
from joda.annotation import AnnotationSession
from joda.device.app import ErrorDetail, Stale, device_app, finish_routes
from joda.web_images import Images, Unreadable

PAGE = "annotate.html"
COMMAND = "joda annotate --remote"

__all__ = ["COMMAND", "PAGE", "Stale", "create_remote_app"]


def create_remote_app(
    session: AnnotationSession, token: str, host: str, port: int, project: str = "",
    finish: Callable[[], None] = lambda: None, page: Path | None = None,
) -> FastAPI:
    """The app for one session, reached at http://`host`:`port`. `finish` ends the session (the Finish button)."""
    images = Images()

    def state() -> AnnotateState:
        return annotate_state(session, project)

    served = device_app(COMMAND, COMMAND, token, host, port, PAGE, state, AnnotateState, page)
    app, this_device, lock = served.app, served.this_device, served.lock

    def at(request: AnnotateAt, previous: bool = False) -> None:
        if reason := why_stale(session, request.position, previous):
            raise Stale(reason)

    @app.get("/api/state", name="getState", dependencies=[Depends(this_device)])
    def get_state() -> AnnotateState:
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
        try:
            data = images.get(path)
        except Unreadable as e:
            raise HTTPException(404, str(e)) from None
        # Another session can be on this port later, with another image at this position.
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/save", name="saveNext", dependencies=[Depends(this_device)])
    def save(request: AnnotateSaveRequest) -> AnnotateState:
        """Save the image with these Boxes (none: a Background image), and show the next one."""
        with lock:
            at(request)
            session.save_with(boxes_of(request))
            return state()

    def action(name: str, act: Callable[[], None]) -> Callable[[AnnotateAt], AnnotateState]:
        def run(request: AnnotateAt) -> AnnotateState:
            with lock:
                at(request)
                act()
                return state()
        run.__name__ = name
        return run

    app.post("/api/skip", name="skip", dependencies=[Depends(this_device)],
             description="Leave the image for later: it stays Unannotated.")(action("skip", session.skip))
    app.post("/api/discard", name="discard", dependencies=[Depends(this_device)],
             description="Never use the image in a Training set.")(action("discard", session.discard))

    @app.post("/api/previous", name="previous", dependencies=[Depends(this_device)])
    def previous(request: AnnotateAt) -> AnnotateState:
        """Show the image before, with its Annotation as saved now; unsaved Boxes are dropped."""
        with lock:
            at(request, previous=True)
            session.previous()
            return state()

    @app.post("/api/finish", name="finish", status_code=202, dependencies=[Depends(this_device)])
    def finish_session() -> None:
        """End the session, as closing the window does: unsaved Boxes are dropped."""
        finish()

    finish_routes(app)
    return app

