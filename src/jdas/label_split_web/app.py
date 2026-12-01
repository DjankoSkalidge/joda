"""The split-label server's web app: one SplitSession, shown to one device (ADR 0046).

Signing in, one device at a time and the checks on every request are the device servers' own
(jdas.device.app), as for annotate --remote (ADR 0036). Images are asked for by their Box's
place in the queue, never by a name or a path. `jdas serve` holds a session on this computer
itself (jdas.dashboard.label_splitting, ADR 0047); this server is for a phone or tablet.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import Response

from jdas.device.app import ErrorDetail, Stale, device_app, finish_routes
from jdas.label_split_web.models import SplitAt, SplitSortRequest, SplitState, split_state, why_stale
from jdas.label_split import SplitSession
from jdas.web_images import Images, Unreadable

PAGE = "label_split.html"
COMMAND = "jdas split-label --remote"


def create_split_app(
    session: SplitSession, token: str, host: str, port: int, project: str = "",
    finish: Callable[[], None] = lambda: None, page: Path | None = None,
) -> FastAPI:
    """The app for one session, reached at http://`host`:`port`. `finish` ends the session (the Finish button)."""
    images = Images()

    def state() -> SplitState:
        return split_state(session, project)

    served = device_app(COMMAND, COMMAND, token, host, port, PAGE, state, SplitState, page)
    app, this_device, lock = served.app, served.this_device, served.lock

    def at(request: SplitAt, back: bool = False) -> None:
        if reason := why_stale(session, request.position, back):
            raise Stale(reason)

    @app.get("/api/state", name="getState", dependencies=[Depends(this_device)])
    def get_state() -> SplitState:
        """The Box to sort now, and its image's other Boxes."""
        with lock:
            return state()

    @app.get("/api/image/{position}", name="getImage", dependencies=[Depends(this_device)],
             responses={200: {"content": {"image/jpeg": {}}}, 404: {"model": ErrorDetail}})
    def get_image(position: int) -> Response:
        """The image of the Box at `position` in the queue, upright, as a JPEG at most MAX_SIDE on its longest side."""
        path = session.path_at(position)  # the queue never changes, so this needs no lock
        if path is None:
            raise HTTPException(404, f"the queue has no Box {position}")
        try:
            data = images.get(path)
        except Unreadable as e:
            raise HTTPException(404, str(e)) from None
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/sort", name="sort", dependencies=[Depends(this_device)])
    def sort(request: SplitSortRequest) -> SplitState:
        """Give the Box a new Label, saved at once, and show the next one."""
        with lock:
            at(request)
            session.sort(request.option)
            return state()

    def action(name: str, act: Callable[[], None]) -> Callable[[SplitAt], SplitState]:
        def run(request: SplitAt) -> SplitState:
            with lock:
                at(request)
                act()
                return state()
        run.__name__ = name
        return run

    app.post("/api/delete", name="deleteBox", dependencies=[Depends(this_device)],
             description="Delete the Box: it is not one of the old Label.")(action("deleteBox", session.delete))
    app.post("/api/skip", name="skip", dependencies=[Depends(this_device)],
             description="Leave the Box undecided, for a later session.")(action("skip", session.skip))

    @app.post("/api/back", name="back", dependencies=[Depends(this_device)])
    def back(request: SplitAt) -> SplitState:
        """Undo the last decision, and show its Box again."""
        with lock:
            at(request, back=True)
            session.back()
            return state()

    @app.post("/api/finish", name="finish", status_code=202, dependencies=[Depends(this_device)])
    def finish_session() -> None:
        """End the session; every decision is saved already."""
        finish()

    finish_routes(app)
    return app
