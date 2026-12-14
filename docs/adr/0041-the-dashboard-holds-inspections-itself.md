# The Dashboard holds Inspections itself

Inspecting from the Dashboard opened the Tkinter window (ADR 0001) as a `joda inspect` process (ADR 0015). So the Inspection was a window next to the browser, it needed a display on the machine `joda serve` runs on, and its Marked images came back as lines read from the process's stdout. Annotate on another device (ADR 0036) showed that the same session can be given a web page as its UI. So the Dashboard now opens an Inspection in its own page, on the same machine and in the same browser.

This partly revisits ADR 0001 for inspect, as ADR 0036 did for annotate, and makes an exception to ADR 0015: an Inspection opened in the page is not a `joda` process.

## In joda serve, not a server of its own

`joda annotate --remote` has a server of its own because it listens on the network and must expose much less than the Dashboard. A local Inspection has no such reason. So `joda serve` holds the `InspectionSession`s itself (`joda/dashboard/inspections.py`), under `/api/inspections`, behind the Dashboard's token cookie, Host and Origin checks (ADR 0012, 0015):

- **One origin.** The page is a view of the Dashboard, with no second link, signin or port. Over SSH one forwarded port still covers everything.
- **No display needed.** The window's refusal without `DISPLAY` does not apply.
- **The Marked images come straight from the session**: closing an Inspection answers with them and where it stopped, so nothing is parsed from output.

Inspecting never changes the folder, so an Inspection takes no lock on the Pool (ADR 0014) and several can be open at once. Each holds its model in memory, so at most 3 can be open; a fourth is refused until one is closed.

## Opened the same way as the window

`joda/inspect_setup.py` holds what `joda inspect` did before its window opened: the refusals in their order, loading the model, `--status` and `--test-reserve`, Ground Truth, the start threshold (ADR 0022) and tiles (ADR 0029). The CLI and the Dashboard both call `open_inspection`. A refusal there is a `409` with the same text inspect prints; an option out of range is a `400`. The Dashboard turns its `InspectRequest` into these options with `inspect_options`, from which the window's `inspect_args` are also built.

The session decides when a move becomes a scan for Mistakes (`browse`, `set_only_mistakes`, ADR 0025), so the window and the page cannot drift apart.

## Nothing waits on the model

Running the model on a new image takes a fraction of a second, on its tiles seconds, and a scan for Mistakes as long as it takes. In the window these run on the Tk loop. In the server they run on a thread of the Inspection's:

- A change answers at once. If the model has to run, the answer says `busy` (`model`, `tiles` or `scan`, with the image a scan checks) and has no `view`. The page asks again with `?wait=` seconds and is answered as soon as it is done, so it does not poll at a fixed pace.
- While busy, every other change is refused (`409`), as the window ignores keys during a scan. `POST .../stop-scan` stops a scan on the last image it checked, as Esc does. Running the model on an image cannot be stopped.
- A job holds the session's lock one step at a time, and a request checks for a job before it takes the lock, so a slow tile run never keeps a request waiting.

## What the page does itself

Anything that is kept, or that needs the model, is the server's: the position, the threshold, Marked images, Only Mistakes, tiles. Anything only looked at is the page's: holding Space to hide Predictions, and showing Ground Truth (B). The state always carries the Ground Truth. The threshold is not applied in the page: the merge of tile Predictions and the Mistake counts depend on it, and on the same machine the round trip takes milliseconds since Predictions are cached per image.

Mark, Only Mistakes and tiles take an explicit on or off, so a double click never toggles twice. A mark also names the position the page shows and is refused once the Inspection has moved on. Images are asked for by position, never by name or path, as JPEGs at most 2560 pixels on their longest side (`joda/web_images.py`, shared with annotate --remote).

## Considered options

- **A server per Inspection, as annotate --remote has**: ONNX Runtime and a crashing model stay out of the Dashboard's process, and it stays a `joda` process as ADR 0015 has it. But it means a second origin, token and port for a page in the same browser, a link to parse from its output, and a second port to forward over SSH.
- **Keep the window**: no new code, but it needs a display, sits beside the browser, and keeps the Marked images in stdout.
- **Apply the threshold in the page**: an instant slider, but the tile merge and Mistakes would be written again in TypeScript.
- **Close Inspections left idle**: the model's memory comes back by itself, but the Marked images of a tab left open would be lost unseen. A limit on how many are open was chosen instead, with the open ones listed (`GET /api/inspections`).

## Consequences

- A native crash in ONNX Runtime now takes the Dashboard down with it. ONNX Runtime is imported only when an Inspection opens.
- An Inspection lasts as long as `joda serve` does: its Marked images are lost when the server stops before it is closed.
- `joda inspect` keeps the window; the CLI does not open the page.
- `/api/commands/inspect`, which opens the window from the Dashboard, stays until the page has replaced it.
- Some refusals name inspect's options, such as `--mistakes`, since they come from the shared setup.
