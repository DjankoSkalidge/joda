"""The Dashboard's web app: a JSON API under /api, and the page at / (ADR 0012).

Any website open in the browser can send requests to localhost, so the app only
answers a request that comes with the session's token, and checks the Host
header against DNS rebinding. The token arrives once, in the URL `jdas serve`
opens (`/?token=...`), and is swapped for a SameSite=Strict cookie, which the
browser never sends along with another site's requests.
"""

from __future__ import annotations

import secrets
from importlib.resources import files
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from jdas.dashboard.models import ProjectSummary, RunDetail, RunSummary
from jdas.dashboard.reading import project_summary, run_detail, run_folders, run_summary
from jdas.pool import JdasError

LOCAL_HOSTS = ["127.0.0.1", "localhost"]


def built_page() -> Path:
    """Where the built front end lands (Vite's output); it holds no index.html until built."""
    return Path(str(files("jdas.dashboard") / "static"))


def create_app(project: Path, token: str, port: int, page: Path | None = None) -> FastAPI:
    """The app for one Project. `page` is the built front end's folder (default: the bundled one)."""
    page = built_page() if page is None else page
    # Cookies are shared between ports, so each server's has its own name.
    cookie = f"jdas_token_{port}"
    app = FastAPI(title="jdas Dashboard", version="1", docs_url="/docs", redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    def signed_in(request: Request) -> None:
        if not secrets.compare_digest(request.cookies.get(cookie, ""), token):
            raise HTTPException(401, "open the link that 'jdas serve' printed")

    @app.exception_handler(JdasError)
    async def jdas_error(request: Request, error: JdasError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=500)

    @app.get("/api/project", dependencies=[Depends(signed_in)])
    def get_project() -> ProjectSummary:
        """The Project's Pool: images by status, Boxes per Label, and the Test reserve."""
        return project_summary(project)

    @app.get("/api/runs", dependencies=[Depends(signed_in)])
    def get_runs() -> list[RunSummary]:
        """Every Training run in the Project, by name, with its state and overall scores."""
        return [run_summary(run) for run in run_folders(project)]

    @app.get("/api/runs/{name}", dependencies=[Depends(signed_in)])
    def get_run(name: str) -> RunDetail:
        """One Training run: its record, its scores per Label, and its epochs so far."""
        for run in run_folders(project):
            if run.name == name:
                return run_detail(run)
        raise HTTPException(404, f"no Training run {name!r}")

    @app.get("/api/{rest:path}", include_in_schema=False)
    def no_such_api(rest: str) -> None:
        raise HTTPException(404, "no such API")

    @app.get("/", include_in_schema=False)
    def index(request: Request) -> Response:
        given = request.query_params.get("token")
        if given is not None:
            if not secrets.compare_digest(given, token):
                raise HTTPException(401, "this link is from an earlier 'jdas serve'; open the one it printed now")
            response = RedirectResponse("/", status_code=303)  # the token leaves the address bar
            response.set_cookie(cookie, token, httponly=True, samesite="strict")
            return response
        return _page_file(page, "index.html") or HTMLResponse(_PLACEHOLDER.format(project=project.name))

    @app.get("/{path:path}", include_in_schema=False)
    def page_file(path: str) -> Response:
        # A file of the built page, or else the page itself: the front end does its own routing.
        return _page_file(page, path) or _page_file(page, "index.html") or HTMLResponse(
            _PLACEHOLDER.format(project=project.name), status_code=404
        )

    return app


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
