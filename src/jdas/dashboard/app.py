"""The Dashboard's web app: a JSON API under /api, and the page at / (ADR 0012).

Any website open in the browser can send requests to localhost, so the app only
answers a request that comes with the session's token, and checks the Host
header against DNS rebinding. The token arrives once, in the URL `jdas serve`
opens (`/signin?token=...`), and is swapped for a SameSite=Strict cookie, which the
browser never sends along with another site's requests.
"""

from __future__ import annotations

import logging
import secrets
import threading
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from jdas.dashboard.models import ErrorDetail, ProjectSummary, RunDetail, RunSummary, Session
from jdas.dashboard.reading import pool_version, project_summary, run_detail, run_folders, run_summary
from jdas.pool import JdasError

LOCAL_HOSTS = ["127.0.0.1", "localhost"]
log = logging.getLogger(__name__)

# The API has no version in its paths: the page and the API ship together in one wheel,
# so they never meet in different versions (ADR 0012).
_ERRORS = {code: {"model": ErrorDetail} for code in (401, 404, 500)}


def built_page() -> Path:
    """Where the built front end lands (Vite's output); it holds no index.html until built."""
    return Path(str(files("jdas.dashboard") / "static"))


def create_app(project: Path, token: str, port: int, page: Path | None = None) -> FastAPI:
    """The app for one Project. `page` is the built front end's folder (default: the bundled one)."""
    page = built_page() if page is None else page
    # Cookies are shared between ports, so each server's has its own name.
    cookie = f"jdas_token_{port}"
    started = datetime.now().isoformat(timespec="seconds")
    app = FastAPI(
        title="jdas Dashboard", version=_jdas_version(), docs_url="/docs", redoc_url=None, responses=_ERRORS,
        # The front end's client functions are named after these (getProject, listRuns, ...).
        generate_unique_id_function=lambda route: route.name,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
    pool_cache = _Cache()

    def signed_in(request: Request) -> None:
        if not secrets.compare_digest(request.cookies.get(cookie, ""), token):
            raise HTTPException(401, "open the link that 'jdas serve' printed")

    @app.exception_handler(JdasError)
    async def jdas_error(request: Request, error: JdasError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=500)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
        log.exception("jdas serve: %s %s failed", request.method, request.url.path)
        return JSONResponse({"detail": f"jdas could not answer: {type(error).__name__}: {error}"}, status_code=500)

    @app.get("/api/session", name="getSession", dependencies=[Depends(signed_in)])
    def get_session() -> Session:
        """This server's jdas version and start time."""
        return Session(jdas_version=_jdas_version(), started=started)

    @app.get("/api/project", name="getProject", dependencies=[Depends(signed_in)])
    def get_project(request: Request, response: Response) -> ProjectSummary:
        """The Project and its Pool: images by status, Boxes per Label, and the Test reserve.

        Answers 304 to an `If-None-Match` with the ETag of the last answer while the Pool is unchanged.
        """
        try:
            key = pool_version(project)
        except OSError as e:
            raise JdasError(f"cannot read the Pool of {project}: {e}") from e
        etag = f'"{key}"'
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})  # type: ignore[return-value]
        response.headers["ETag"] = etag
        return pool_cache.get(key, lambda: project_summary(project))

    @app.get("/api/runs", name="listRuns", dependencies=[Depends(signed_in)])
    def list_runs() -> list[RunSummary]:
        """Every Training run in the Project, by name, with its state and overall scores."""
        return [run_summary(run) for run in run_folders(project)]

    @app.get("/api/runs/{name}", name="getRun", dependencies=[Depends(signed_in)])
    def get_run(name: str) -> RunDetail:
        """One Training run: its record, its scores per Label, and its epochs so far."""
        for run in run_folders(project):
            if run.name == name:
                return run_detail(run)
        raise HTTPException(404, f"no Training run {name!r}")

    @app.get("/api/{rest:path}", include_in_schema=False)
    def no_such_api(rest: str) -> None:
        raise HTTPException(404, "no such API")

    @app.get("/signin", include_in_schema=False)
    def signin(token_given: str = Query("", alias="token")) -> Response:
        # A path of its own, so a Vite dev server can pass it on like /api (jdas serve --dev-page).
        if not secrets.compare_digest(token_given, token):
            raise HTTPException(401, "this link is from an earlier 'jdas serve'; open the one it printed now")
        response = RedirectResponse("/", status_code=303)  # relative: back to whoever served the link
        response.set_cookie(cookie, token, httponly=True, samesite="strict")
        return response

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        return _page_file(page, "index.html") or HTMLResponse(_PLACEHOLDER.format(project=project.name))

    @app.get("/{path:path}", include_in_schema=False)
    def page_file(path: str) -> Response:
        # A file of the built page, or else the page itself: the front end does its own routing.
        return _page_file(page, path) or _page_file(page, "index.html") or HTMLResponse(
            _PLACEHOLDER.format(project=project.name), status_code=404
        )

    return app


class _Cache:
    """The last answer, kept while its key stays the same."""

    def __init__(self):
        self._lock = threading.Lock()
        self._key: str | None = None
        self._value = None

    def get(self, key: str, make):
        with self._lock:
            if key != self._key:
                self._value, self._key = make(), key
            return self._value


def _jdas_version() -> str:
    try:
        return version("jdas")
    except PackageNotFoundError:
        return "unknown"


def _page_file(page: Path, path: str) -> FileResponse | None:
    root = page.resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        return None
    if target.name == "index.html":
        return FileResponse(target, headers={"Cache-Control": "no-cache"})
    # Vite puts a hash of the contents in every asset's name, so they never change.
    immutable = target.parent.name == "assets"
    return FileResponse(target, headers={"Cache-Control": "public, max-age=31536000, immutable"} if immutable else None)


_PLACEHOLDER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>jdas Dashboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="font-family: system-ui, sans-serif; max-width: 40rem; margin: 2rem auto; padding: 0 1rem">
<h1>jdas Dashboard: {project}</h1>
<p>The Dashboard's page is not built into this install yet; its API is running.</p>
<ul>
<li><a href="/api/project">/api/project</a>: the Pool</li>
<li><a href="/api/runs">/api/runs</a>: the Training runs</li>
<li><a href="/docs">/docs</a>: every endpoint, to try out</li>
</ul>
</body></html>
"""
