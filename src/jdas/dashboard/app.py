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
import shutil
import threading
import zlib
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from jdas.add_to_pool.checks import DEFAULT_BLUR_THRESHOLD
from jdas.add_to_pool.shares import ShareType
from jdas.add_to_pool.tool import DEFAULT_FRAME_GAP, DEFAULT_MAX_FRAMES_PER_VIDEO, DEFAULT_MIN_SIZE
from jdas.dashboard.commands import (
    BadRequest,
    Commands,
    Refused,
    add_to_pool_args,
    annotate_args,
    annotate_options,
    check_pool_free,
    delete_run,
    inspect_args,
    inspect_options,
    quantize_args,
    reshuffle_args,
    reshuffle_preview,
    change_attribute,
    class_map_preview,
    sort_boxes_args,
    test_args,
    stop_run,
    train_args,
    upload_args,
    upload_name,
)
from jdas.annotate_web.models import AnnotateAt, AnnotateCounts, AnnotateSaveRequest, AnnotateState, boxes_of
from jdas.dashboard.annotating import NoAnnotating, Annotating
from jdas.dashboard.train_queue import Queue
from jdas.dashboard.inspections import WAIT_LONGEST, Inspections, NoSuchInspection
from jdas.dashboard.sorting import NoSorting, Sorting
from jdas.sorting_web.models import SortAt, SortCounts, SortRequest, SortState
from jdas.dashboard.models import (
    POOL_RUNNING_LOW,
    AddToPoolConfig,
    AddToPoolRequest,
    AnnotateRequest,
    AnnotatingRequest,
    Command,
    CommandDetail,
    Config,
    ErrorDetail,
    FamilyConfig,
    InspectConfig,
    SortBoxesRequest,
    InspectionResult,
    InspectionState,
    InspectionSummary,
    InspectRequest,
    AttributesConfig,
    MarkRequest,
    AttributeChanged,
    AttributeRequest,
    SortBoxesCommandRequest,
    OptionConfig,
    LogEvent,
    BackgroundRatio,
    BoxStats,
    ClassMapPreview,
    ClassMapRequest,
    LabelSizes,
    Nudges,
    PickedFolder,
    PickFolderRequest,
    PoolSummary,
    ProjectNameRequest,
    ProjectSummary,
    ReshufflePreview,
    ReshuffleRequest,
    RunDetail,
    RunSummary,
    StatusName,
    QuantizeRequest,
    Session,
    StopRequest,
    SwitchRequest,
    TestReserveConfig,
    TrainConfig,
    TestRequest,
    ThresholdRequest,
    TrainQueue,
    TrainRequest,
    QueuedRun,
    QueueOrderRequest,
    Windows,
)
from jdas.dashboard.reading import (
    box_stats,
    label_sizes,
    log_events,
    newest_choice,
    nudges,
    pool_holder,
    pool_version,
    project_summary,
    run_detail,
    run_folders,
    run_summary,
)
from jdas.box_stats import ImageSizes
from jdas.errors import JdasError
from jdas.inspection import DEFAULT_THRESHOLD, STATUSES
from jdas.media import MediaTypes
from jdas.attributes import MAX_CHOICES, MIN_CHOICES
from jdas.pool import DEFAULT_RESERVE_BACKGROUND_RATIO, DEFAULT_RESERVE_FRACTION, Pool
from jdas.project import project_name, set_project_name
from jdas.project_layout import POOL_DIR
from jdas.scoring import MAX_THRESHOLD, MIN_THRESHOLD
from jdas.classes import Classes
from jdas.structure import DEFAULT_BACKGROUND_RATIO, DEFAULT_VAL, current_test_fingerprint
from jdas.training_run import FAMILIES, OPTIONS, SETTINGS, family_options

LOCAL_HOSTS = ["127.0.0.1", "localhost"]
log = logging.getLogger(__name__)

# The API has no version in its paths: the page and the API ship together in one wheel,
# so they never meet in different versions (ADR 0012).
_ERRORS: dict[int | str, dict[str, Any]] = {code: {"model": ErrorDetail} for code in (401, 404, 500)}
_REFUSALS: dict[int | str, dict[str, Any]] = {code: {"model": ErrorDetail} for code in (400, 403, 409)}
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
UPLOAD_PATH = "/api/upload-to-pool"  # the one request with a body that is not JSON (ADR 0019)


def sends_nothing(request: Request) -> bool:
    """A request that sends nothing, such as stopping a command."""
    return request.headers.get("content-length", "0") == "0" and "transfer-encoding" not in request.headers


def built_page() -> Path:
    """Where the built front end lands (Vite's output); it holds no index.html until built."""
    return Path(str(files("jdas.dashboard") / "static"))


def create_app(
    project: Path, token: str, port: int, page: Path | None = None, commands: Commands | None = None,
    api_docs: bool = False, dev_page: str | None = None, inspections: Inspections | None = None,
    sorting: Sorting | None = None, annotating: Annotating | None = None, queue: Queue | None = None,
) -> FastAPI:
    """The app for one Project. `page` is the built front end's folder (default: the bundled one).

    `commands` starts and follows the commands its buttons start; `inspections` holds the Inspections
    open in the page (ADR 0041); `annotating` and `sorting` hold Annotate and Sort Boxes on this computer
    (ADR 0047); `queue` is the Train queue, which starts its runs with `commands` (ADR 0052); `api_docs`
    serves /docs, which loads Swagger UI from a CDN (ADR 0015); `dev_page` is a Vite dev server whose
    requests are accepted.
    """
    page = built_page() if page is None else page
    commands = Commands() if commands is None else commands
    inspections = Inspections() if inspections is None else inspections
    sorting = Sorting() if sorting is None else sorting
    annotating = Annotating() if annotating is None else annotating
    queue = Queue(project, commands) if queue is None else queue
    origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}", *([dev_page] if dev_page else [])}
    # Cookies are shared between ports, so each server's has its own name.
    cookie = f"jdas_token_{port}"
    started = datetime.now().isoformat(timespec="seconds")
    # In every ETag, so a browser never keeps an answer from another server, maybe an older jdas with other fields.
    server_id = secrets.token_hex(4)
    app = FastAPI(
        title="jdas Dashboard", version=_jdas_version(), responses=_ERRORS, redoc_url=None,
        docs_url="/docs" if api_docs else None, openapi_url="/openapi.json" if api_docs else None,
        # The front end's client functions are named after these (getProject, listRuns, ...).
        generate_unique_id_function=lambda route: route.name,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
    pool_cache = _Cache()
    image_sizes = ImageSizes()  # read from the image headers, kept by path and modification time
    box_stats_cache = _Cache()  # the last Label asked for, while the Pool is unchanged
    label_sizes_cache = _Cache()
    fingerprint_cache = _Cache()
    fingerprints: dict[str, str | None] = {}  # per Label list, for the Pool version under "version"
    fingerprints_lock = threading.Lock()
    naming = threading.Lock()  # two tabs that rename at once write the record one after the other

    def signed_in(request: Request) -> None:
        if not secrets.compare_digest(request.cookies.get(cookie, ""), token):
            raise HTTPException(401, "open the link that 'jdas serve' printed")

    @app.middleware("http")
    async def only_this_page_changes_things(request: Request, call_next):
        # Any page on 127.0.0.1, on any port, gets the cookie sent along; only this page may change
        # things. A form or a no-cors request cannot send JSON with a header of its own (ADR 0015).
        # An upload sends the file itself; X-Jdas alone already needs a preflight (ADR 0019).
        if request.method not in _SAFE_METHODS:
            if request.headers.get("origin") not in origins:
                return JSONResponse({"detail": "only the Dashboard's own page may do this"}, status_code=403)
            content_type = request.headers.get("content-type", "")
            if request.url.path == UPLOAD_PATH:
                if content_type != "application/octet-stream" or request.headers.get("x-jdas") != "1":
                    return JSONResponse({"detail": "send the file as application/octet-stream with the header "
                                                   "X-Jdas: 1"}, status_code=403)
            elif request.method == "DELETE" or sends_nothing(request):
                # No body to send; X-Jdas alone needs a preflight from any other page (ADR 0020).
                if request.headers.get("x-jdas") != "1":
                    return JSONResponse({"detail": "send the header X-Jdas: 1"}, status_code=403)
            elif not content_type.startswith("application/json") or request.headers.get("x-jdas") != "1":
                return JSONResponse({"detail": "send JSON with the header X-Jdas: 1"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(Refused)
    async def refused(request: Request, error: Refused) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(BadRequest)
    async def bad_request(request: Request, error: BadRequest) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(NoSuchInspection)
    async def no_such_inspection(request: Request, error: NoSuchInspection) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(NoSorting)
    async def no_sorting(request: Request, error: NoSorting) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(NoAnnotating)
    async def no_annotating(request: Request, error: NoAnnotating) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=404)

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
        # Who has the Pool open changes without the Pool changing, so it is looked up every time.
        holder = pool_holder(project / POOL_DIR)
        # The Source folders start from the newest run's choice, which changes without the Pool changing.
        choice = newest_choice(project)
        key = f"{key}-{zlib.crc32(repr(choice).encode()):x}" if choice.run else key
        key = f"{key}-{zlib.crc32(project_name(project).encode()):x}"  # a rename changes nothing else (ADR 0039)
        etag = f'"{server_id}-{key}-{holder.pid}-{holder.started}"' if holder else f'"{server_id}-{key}"'
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})  # type: ignore[return-value]
        response.headers["ETag"] = etag
        summary = pool_cache.get(key, lambda: project_summary(project, choice))
        return summary.model_copy(update={"pool": summary.pool.model_copy(update={"open_in": holder})})

    @app.get("/api/pool/box-sizes", name="getBoxSizes", dependencies=[Depends(signed_in)])
    def get_box_sizes() -> list[LabelSizes]:
        """How big each Label's Boxes are, in the image's own pixels: their size √(w·h) at five quantiles."""
        try:
            return label_sizes_cache.get(pool_version(project), lambda: label_sizes(project, image_sizes))
        except OSError as e:
            raise JdasError(f"cannot read the Pool of {project}: {e}") from e

    @app.get("/api/pool/box-stats", name="getBoxStats", dependencies=[Depends(signed_in)])
    def get_box_stats(label: str) -> BoxStats:
        """One Label's Boxes in the annotated images: size, shape, place and outliers, in the image's own pixels.

        The image sizes come from the files' headers the first time, so a large Pool may take a moment.
        """
        try:
            key = f"{pool_version(project)}-{label}"
            return box_stats_cache.get(key, lambda: box_stats(project, label, image_sizes))
        except OSError as e:
            raise JdasError(f"cannot read the Pool of {project}: {e}") from e
        except KeyError:
            raise HTTPException(404, f"no Label {label!r} in the Pool") from None

    @app.put("/api/project/name", name="setProjectName", status_code=204,
             dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def set_name(request: ProjectNameRequest) -> None:
        """Set the name the Project is shown by, in its jdas_project.json.

        An empty name goes back to the folder's (ADR 0039).
        """
        with naming:
            try:
                set_project_name(project, request.name)
            except ValueError as e:
                raise BadRequest(str(e)) from None

    @app.get("/api/runs", name="listRuns", dependencies=[Depends(signed_in)])
    def list_runs() -> list[RunSummary]:
        """Every Training run in the Project, by name, with its state and overall scores."""
        return [run_summary(run) for run in run_folders(project)]

    @app.get("/api/runs/{name}", name="getRun", dependencies=[Depends(signed_in)])
    def get_run(name: str) -> RunDetail:
        """One Training run: its record, its tests and scores per Label, and its epochs so far."""
        run = find_run(name)
        try:
            draw = pool_cache.get(pool_version(project), lambda: project_summary(project)).pool.test_reserve.draw
        except (JdasError, OSError):
            draw = None  # the run still shows; whether it is from an earlier Reserve draw cannot be told
        return run_detail(run, fingerprint, project / POOL_DIR, draw)

    def fingerprint(classes: Classes | None) -> str | None:
        """The current Test reserve's fingerprint for a run's classes, kept while the Pool is unchanged."""
        version = pool_version(project)
        key = repr(classes)
        with fingerprints_lock:  # requests are answered on several threads
            if fingerprints.get("version") != version:
                fingerprints.clear()
                fingerprints["version"] = version
            if key not in fingerprints:
                fingerprints[key] = current_test_fingerprint(Pool.open(project / POOL_DIR), classes)
            return fingerprints[key]

    def find_run(name: str) -> Path:
        for run in run_folders(project):
            if run.name == name:
                return run
        raise HTTPException(404, f"no Training run {name!r}")

    @app.get("/api/log", name="getLog", dependencies=[Depends(signed_in)])
    def get_log() -> list[LogEvent]:
        """The Project log, oldest first: what changed the Project, and when (ADR 0016, 0038)."""
        return log_events(project)

    @app.get("/api/nudge", name="getNudge", dependencies=[Depends(signed_in)])
    def get_nudge() -> Nudges:
        """The Nudge for each step (Add to Pool, Annotate, Train): why to take it now, or null for none."""

        def fingerprint(classes: Classes | None) -> str | None:
            key = f"{pool_version(project)}-{classes!r}"
            return fingerprint_cache.get(key, lambda: current_test_fingerprint(Pool.open(project / POOL_DIR), classes))

        def pool() -> PoolSummary:
            return pool_cache.get(pool_version(project), lambda: project_summary(project)).pool

        return nudges(project, fingerprint, pool)

    @app.get("/api/config", name="getConfig", dependencies=[Depends(signed_in)])
    def get_config() -> Config:
        """The defaults, choices and limits of the commands' options, for the Dashboard's forms (ADR 0015)."""
        return Config(
            add_to_pool=AddToPoolConfig(
                types=list(MediaTypes), default_types=MediaTypes.BOTH,
                share_types=list(ShareType), default_share_type=ShareType.EQUAL,
                min_size=DEFAULT_MIN_SIZE, blur_threshold=DEFAULT_BLUR_THRESHOLD,
                frame_gap=DEFAULT_FRAME_GAP, max_frames_per_video=DEFAULT_MAX_FRAMES_PER_VIDEO,
                running_low=POOL_RUNNING_LOW,
            ),
            train=TrainConfig(
                families=[FamilyConfig(name=f.name, title=f.title, default_model=f.default_model,
                                       models=list(f.models), settings=f.settings,
                                       options=[o.key for o in family_options(f)], sizes=dict(f.sizes),
                                       batch_share=f.batch_share, suffix=f.suffix)
                          for f in FAMILIES.values()],
                val=DEFAULT_VAL, backgrounds=DEFAULT_BACKGROUND_RATIO, settings=SETTINGS,
                options=[OptionConfig(key=o.key, label=o.label, kind=o.kind, help=o.help, low=o.low, above=o.above,
                                      high=o.high, step=o.step, choices=list(o.choices), default=o.default)
                         for o in OPTIONS],
            ),
            inspect=InspectConfig(
                min_confidence=DEFAULT_THRESHOLD, min_confidence_lowest=MIN_THRESHOLD,
                # The same names: test_dashboard_commands checks StatusName against STATUSES.
                min_confidence_highest=MAX_THRESHOLD, statuses=cast(list[StatusName], list(STATUSES)),
            ),
            test_reserve=TestReserveConfig(fraction=DEFAULT_RESERVE_FRACTION,
                                           background_ratio=DEFAULT_RESERVE_BACKGROUND_RATIO),
            windows=Windows(available=commands.windows_reason is None, reason=commands.windows_reason),
            attributes=AttributesConfig(min_choices=MIN_CHOICES, max_choices=MAX_CHOICES),
        )

    @app.get("/api/commands", name="listCommands", dependencies=[Depends(signed_in)])
    def list_commands() -> list[Command]:
        """The commands this server started, oldest first; forgotten when it stops (ADR 0015)."""
        return commands.list()

    @app.get("/api/commands/{id}", name="getCommand", dependencies=[Depends(signed_in)])
    def get_command(id: str) -> CommandDetail:
        """One command, with the end of its output."""
        detail = commands.get(id)
        if detail is None:
            raise HTTPException(404, f"no command {id!r} (this server may have been restarted since)")
        return detail

    @app.post("/api/commands/add-to-pool", name="startAddToPool", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def start_add_to_pool(request: AddToPoolRequest) -> Command:
        """Start `jdas add-to-pool` into the Project's Pool."""
        args = add_to_pool_args(project, request)
        check_pool_free(project)
        return commands.start("add-to-pool", args)

    @app.post(UPLOAD_PATH, name="uploadToPool", status_code=202, dependencies=[Depends(signed_in)],
              responses=_REFUSALS, openapi_extra={"requestBody": {"required": True, "content": {
                  "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}})
    async def upload_to_pool(
        request: Request,
        filename: str = Query(description="the file's own name, e.g. IMG_2041.jpg; recorded as upload:<name>"),
    ) -> Command:
        """Add one uploaded photo or video to the Pool: `jdas add-to-pool` of that file, with --count 1.

        The body is the file itself. It is kept among the server's own files until the command
        has ended, and the Manifest records it as `upload:<filename>` (ADR 0019).
        """
        name = upload_name(filename)
        check_pool_free(project)
        folder = commands.upload_folder()
        try:
            file = folder / name
            with open(file, "wb") as out:
                async for chunk in request.stream():
                    out.write(chunk)
            if file.stat().st_size == 0:
                raise BadRequest(f"{name} arrived empty")
            check_pool_free(project)  # again: the upload can take a while
            return commands.start("add-to-pool", upload_args(project, file), cleanup=folder)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    @app.post("/api/commands/annotate", name="startAnnotate", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def start_annotate(request: AnnotateRequest) -> Command:
        """Annotate on another device (annotate --remote, ADR 0036), or in its Tk window on this computer (ADR 0047).

        With `add_labels`, add those Labels first. A device's link and QR code come in the command's
        detail once it has printed them. The window needs a display (409 otherwise). Annotating
        over the Dashboard is POST /api/annotate, held by jdas serve itself.
        """
        if not request.remote and commands.windows_reason:
            raise Refused(commands.windows_reason)
        check_pool_free(project)
        labels = Pool.open(project / POOL_DIR).labels if request.add_labels or request.only_labels else []
        suggest_from = find_run(request.suggest_from) if request.suggest_from else None
        return commands.start("annotate", annotate_args(project, labels, request, suggest_from),
                              window=not request.remote)

    @app.post("/api/commands/sort-boxes", name="startSortBoxes", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def start_sort_boxes(request: SortBoxesCommandRequest) -> Command:
        """Sort a Label's Boxes for one Attribute on another device (sort-boxes --remote) or in its Tk window.

        A device's link and QR code come in the command's detail once it has printed them. The window
        needs a display (409 otherwise). Sorting over the Dashboard is POST /api/sort-boxes, held by
        jdas serve itself (ADR 0050, ADR 0047).
        """
        if not request.remote and commands.windows_reason:
            raise Refused(commands.windows_reason)
        check_pool_free(project)
        return commands.start("sort-boxes", sort_boxes_args(project, request), window=not request.remote)

    @app.post("/api/attributes", name="changeAttribute", dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def change_attribute_(request: AttributeRequest) -> AttributeChanged:
        """Add, rename or delete a Label's Attribute, or change its Choices, as `jdas attribute` does (ADR 0050).

        Done by jdas serve itself, holding the Pool's lock for the moment it takes; refused (409) while
        another command has the Pool open. Removing a Choice or deleting an Attribute is not asked about
        here: the page asks first.
        """
        boxes = change_attribute(project, request)
        return AttributeChanged(boxes=boxes)

    @app.post("/api/commands/{id}/stop", name="stopCommand", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def stop_command(id: str) -> None:
        """End annotate on another device (annotate --remote), or a sort-boxes session, that this server started."""
        commands.stop(id)

    @app.post("/api/class-map/preview", name="previewClassMap", dependencies=[Depends(signed_in)])
    def preview_class_map(request: ClassMapRequest) -> ClassMapPreview:
        """What a Class map makes of the Pool now: each class's Boxes, and those in no class (ADR 0051)."""
        return class_map_preview(project, request.class_map)

    @app.post("/api/commands/train", name="startTrain", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def start_train(request: TrainRequest) -> Command:
        """Start a Training run on the Project's Pool, with -y; its name is in the answer."""
        args, name = train_args(project, request, taken=queue.taken())
        return commands.start("train", args, run=name)

    @app.get("/api/queue", name="getQueue", dependencies=[Depends(signed_in)])
    def get_queue() -> TrainQueue:
        """The Train queue: runs jdas serve starts one after the other, while it runs (ADR 0052)."""
        return queue.state()

    @app.post("/api/queue", name="queueTrain", status_code=201,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def queue_train(request: TrainRequest) -> QueuedRun:
        """Queue a Training run last, checked as a start is; its name is chosen now, and is in the answer."""
        return queue.add(request)

    @app.delete("/api/queue/{id}", name="unqueueTrain", status_code=204,
                dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def unqueue_train(id: str) -> None:
        """Take a run out of the Train queue."""
        queue.remove(id)

    @app.put("/api/queue/order", name="orderQueue", status_code=204,
             dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def order_queue(request: QueueOrderRequest) -> None:
        """Put the queued runs in the order they are to start."""
        queue.order(request.ids)

    @app.post("/api/queue/{id}/retry", name="retryQueued", status_code=204,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def retry_queued(id: str) -> None:
        """Let a run that was refused when its turn came wait for its turn again."""
        queue.retry(id)

    @app.post("/api/queue/pause", name="pauseQueue", status_code=204, dependencies=[Depends(signed_in)])
    def pause_queue() -> None:
        """Start no next run; the one running runs on."""
        queue.pause()

    @app.post("/api/queue/resume", name="resumeQueue", status_code=204, dependencies=[Depends(signed_in)])
    def resume_queue() -> None:
        """Start the next run when no other is running."""
        queue.resume()

    @app.post("/api/commands/test", name="startTest", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def start_test(request: TestRequest) -> Command:
        """Test Training runs again on the current Test reserve (ADR 0023)."""
        return commands.start("test", test_args(project, [find_run(name) for name in request.runs]))

    @app.post("/api/commands/quantize", name="startQuantize", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def start_quantize(request: QuantizeRequest) -> Command:
        """Make a Quantized model of a Training run's ONNX export, and score it (ADR 0048)."""
        run = find_run(request.run)
        return commands.start("quantize", quantize_args(project, run, request), run=run.name)

    @app.post("/api/commands/inspect", name="startInspect", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def start_inspect(request: InspectRequest) -> Command:
        """Open inspect with a Training run's ONNX model, on its test Split, the Pool, or a folder."""
        if commands.windows_reason:
            raise Refused(commands.windows_reason)
        return commands.start("inspect", inspect_args(project, find_run(request.run), request), window=True)

    # --- Inspections in the page (ADR 0041) ---------------------------------------------------

    @app.post("/api/inspections", name="openInspection", status_code=201,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def open_inspection(request: InspectRequest) -> InspectionState:
        """Open an Inspection with a Training run's ONNX model, on its test Split, the Pool, or a folder.

        It runs in this server and needs no display. The model loads before this answers; the first
        image's Predictions may not be ready yet (`busy`).
        """
        run = find_run(request.run)
        return inspections.open(run.name, inspect_options(project, run, request))

    @app.get("/api/inspections", name="listInspections", dependencies=[Depends(signed_in)])
    def list_inspections() -> list[InspectionSummary]:
        """The Inspections open in this server; forgotten when it stops, with their Marked images."""
        return inspections.list()

    @app.get("/api/inspections/{id}", name="getInspection", dependencies=[Depends(signed_in)])
    def get_inspection(
        id: str,
        wait: float = Query(0, ge=0, le=WAIT_LONGEST,
                            description="while busy, wait up to this many seconds for it to be done"),
    ) -> InspectionState:
        """The Inspection now: where it is, and what its current image shows."""
        return inspections.get(id).state(wait)

    @app.get("/api/inspections/{id}/images/{position}", name="getInspectionImage",
             dependencies=[Depends(signed_in)], responses={200: {"content": {"image/jpeg": {}}}})
    def get_inspection_image(id: str, position: int) -> Response:
        """The image at `position` (from 1), upright, as a JPEG at most 2560 pixels on its longest side."""
        data = inspections.get(id).image(position)
        # Another Inspection can have this id later, after a restart, with another image at this position.
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/inspections/{id}/next", name="inspectNext", dependencies=[Depends(signed_in)],
              responses=_REFUSALS)
    def inspect_next(id: str) -> InspectionState:
        """The next image; with Only Mistakes on, a scan for the next Mistake."""
        return inspections.get(id).browse(+1)

    @app.post("/api/inspections/{id}/previous", name="inspectPrevious", dependencies=[Depends(signed_in)],
              responses=_REFUSALS)
    def inspect_previous(id: str) -> InspectionState:
        """The image before; with Only Mistakes on, a scan for the Mistake before."""
        return inspections.get(id).browse(-1)

    @app.put("/api/inspections/{id}/threshold", name="setInspectionThreshold",
             dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def set_inspection_threshold(id: str, request: ThresholdRequest) -> InspectionState:
        """Set the Confidence threshold; it never moves to another image (ADR 0025)."""
        return inspections.get(id).set_threshold(request.value)

    @app.put("/api/inspections/{id}/mark", name="markInspectionImage",
             dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def mark_inspection_image(id: str, request: MarkRequest) -> InspectionState:
        """Mark or unmark the image the page shows."""
        return inspections.get(id).set_marked(request.position, request.marked)

    @app.put("/api/inspections/{id}/only-mistakes", name="setInspectionOnlyMistakes",
             dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def set_inspection_only_mistakes(id: str, request: SwitchRequest) -> InspectionState:
        """Only Mistakes on or off; on, away from a Mistake, it scans for the next one (ADR 0025)."""
        return inspections.get(id).set_only_mistakes(request.on)

    @app.put("/api/inspections/{id}/tiles", name="setInspectionTiles",
             dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def set_inspection_tiles(id: str, request: SwitchRequest) -> InspectionState:
        """Add the Predictions from tiles, or not (ADR 0029)."""
        return inspections.get(id).set_tiled(request.on)

    @app.post("/api/inspections/{id}/stop-scan", name="stopInspectionScan",
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def stop_inspection_scan(id: str) -> InspectionState:
        """Stop a scan for Mistakes on the last image it checked, as Esc does in the window."""
        return inspections.get(id).stop_scan()

    @app.delete("/api/inspections/{id}", name="closeInspection", dependencies=[Depends(signed_in)])
    def close_inspection(id: str) -> InspectionResult:
        """Close the Inspection and free its model; its Marked images are in the answer, and nowhere else."""
        return inspections.close(id)

    # --- Annotate in the page (ADR 0047, as ADR 0041) -------------------------------------------

    @app.post("/api/annotate", name="openAnnotate", status_code=201, dependencies=[Depends(signed_in)],
              responses=_REFUSALS)
    def open_annotate(request: AnnotatingRequest) -> AnnotateState:
        """Open annotate on the Pool's queue over the Dashboard; with `add_labels`, add those Labels first.

        It holds the Pool's lock until it is closed (DELETE /api/annotate), so nothing else changes
        the Pool meanwhile; refused at once as `jdas annotate` would refuse it.
        """
        labels = Pool.open(project / POOL_DIR).labels
        suggest_from = find_run(request.suggest_from) if request.suggest_from else None
        return annotating.open(project, annotate_options(labels, request, suggest_from))

    @app.get("/api/annotate", name="getAnnotate", dependencies=[Depends(signed_in)])
    def get_annotate() -> AnnotateState:
        """Annotate now: the current image and its Boxes; 404 when it is not open."""
        return annotating.state()

    @app.get("/api/annotate/images/{position}", name="getAnnotateImage", dependencies=[Depends(signed_in)],
             responses={200: {"content": {"image/jpeg": {}}}})
    def get_annotate_image(position: int) -> Response:
        """The image at `position` in the queue, upright, as a JPEG at most 2560 pixels on a side."""
        # A later Annotate can have another image at this position.
        return Response(annotating.image(position), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/annotate/save", name="saveAnnotated", dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def save_annotated(request: AnnotateSaveRequest) -> AnnotateState:
        """Save the image at `position` with these Boxes (none: a Background image), and show the next one."""
        return annotating.save(request.position, boxes_of(request))

    @app.post("/api/annotate/skip", name="skipImage", dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def skip_image(request: AnnotateAt) -> AnnotateState:
        """Leave the image at `position` for later: it stays Unannotated."""
        return annotating.skip(request.position)

    @app.post("/api/annotate/discard", name="discardImage", dependencies=[Depends(signed_in)],
              responses=_REFUSALS)
    def discard_image(request: AnnotateAt) -> AnnotateState:
        """Never use the image at `position` in a Training set."""
        return annotating.discard(request.position)

    @app.post("/api/annotate/previous", name="annotatePrevious", dependencies=[Depends(signed_in)],
              responses=_REFUSALS)
    def annotate_previous(request: AnnotateAt) -> AnnotateState:
        """Show the image before, with its Annotation as saved now; unsaved Boxes are dropped."""
        return annotating.previous(request.position)

    @app.delete("/api/annotate", name="closeAnnotate", dependencies=[Depends(signed_in)])
    def close_annotate() -> AnnotateCounts:
        """Close Annotate: its Project log line is written, and the Pool is free again. Unsaved Boxes are dropped."""
        return annotating.close()

    # --- Sort Boxes in the page (ADR 0050, ADR 0047) -------------------------------------------

    @app.post("/api/sort-boxes", name="openSortBoxes", status_code=201, dependencies=[Depends(signed_in)],
              responses=_REFUSALS)
    def open_sort_boxes(request: SortBoxesRequest) -> SortState:
        """Sort a Label's Boxes for one Attribute over the Dashboard.

        It holds the Pool's lock until it is closed (DELETE /api/sort-boxes), so nothing else changes the
        Pool meanwhile; refused at once as `jdas sort-boxes` would refuse it.
        """
        return sorting.open(project, request)

    @app.get("/api/sort-boxes", name="getSortBoxes", dependencies=[Depends(signed_in)])
    def get_sort_boxes() -> SortState:
        """Sort Boxes now: the Box to sort, and its image's other Boxes; 404 when it is not open."""
        return sorting.state()

    @app.get("/api/sort-boxes/images/{position}", name="getSortBoxesImage", dependencies=[Depends(signed_in)],
             responses={200: {"content": {"image/jpeg": {}}}})
    def get_sort_boxes_image(position: int) -> Response:
        """The image of the Box at `position` in the queue, upright, as a JPEG at most 2560 pixels on a side."""
        # A later Sort Boxes can have another image at this position.
        return Response(sorting.image(position), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/sort-boxes/sort", name="sortBox", dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def sort_box(request: SortRequest) -> SortState:
        """Give the Box at `position` a Choice, saved at once, and show the next one."""
        return sorting.sort(request.position, request.option)

    @app.post("/api/sort-boxes/delete", name="deleteSortedBox", dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def delete_sorted_box(request: SortAt) -> SortState:
        """Delete the Box at `position`: it is not one of the Label's."""
        return sorting.delete(request.position)

    @app.post("/api/sort-boxes/skip", name="skipBox", dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def skip_box(request: SortAt) -> SortState:
        """Leave the Box at `position` unset, for a later session."""
        return sorting.skip(request.position)

    @app.post("/api/sort-boxes/back", name="sortBack", dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def sort_back(request: SortAt) -> SortState:
        """Undo the last decision, and show its Box again."""
        return sorting.back(request.position)

    @app.delete("/api/sort-boxes", name="closeSortBoxes", dependencies=[Depends(signed_in)])
    def close_sort_boxes() -> SortCounts:
        """Close Sort Boxes: its Project log line is written, and the Pool is free again. Every decision is saved."""
        return sorting.close()

    @app.get("/api/reshuffle", name="planReshuffle", dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def plan_reshuffle(
        fraction: float | None = Query(None, ge=0, lt=1, description="null: the Test reserve's current one"),
        background_ratio: BackgroundRatio | None = Query(
            None, description="a share, or proportional (ADR 0037); null: the Test reserve's current one"),
    ) -> ReshufflePreview:
        """What a Reshuffle of the Test reserve would do now with these settings, without drawing it (ADR 0035)."""
        return reshuffle_preview(project, ReshuffleRequest(fraction=fraction, background_ratio=background_ratio))

    @app.post("/api/commands/reshuffle", name="startReshuffle", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def start_reshuffle(request: ReshuffleRequest) -> Command:
        """Start `jdas reshuffle -y` on the Project: a new Test reserve, for good (ADR 0035)."""
        return commands.start("reshuffle", reshuffle_args(project, request))

    @app.post("/api/runs/{name}/stop", name="stopRun", status_code=202,
              dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def stop(name: str, request: StopRequest) -> None:
        """Ask a running Training run to stop; it records how it ended itself (ADR 0013)."""
        stop_run(find_run(name), request.mode)
        queue.run_stopped()  # whoever stopped it is here: the next queued run waits for them (ADR 0052)

    @app.delete("/api/runs/{name}", name="deleteRun", status_code=204,
                dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def delete(name: str) -> None:
        """Delete a Training run's folder for good, unless it is running (ADR 0020)."""
        delete_run(find_run(name))

    @app.post("/api/pick-folder", name="pickFolder", dependencies=[Depends(signed_in)], responses=_REFUSALS)
    def pick_folder(request: PickFolderRequest) -> PickedFolder:
        """Open the system's folder dialog on this machine; answers when a folder is chosen or it is cancelled."""
        return PickedFolder(path=commands.pick_folder(request.title, request.start))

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
<li><a href="/api/config">/api/config</a>: the commands' defaults</li>
</ul>
</body></html>
"""
