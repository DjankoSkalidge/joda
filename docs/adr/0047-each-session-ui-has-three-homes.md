# Each session UI has three homes: a window, the Dashboard, a device

jdas has three interactive tools: annotate (ADR 0001), inspect (ADR 0041) and sorting a Label split's Boxes (ADR 0046). Each grew its homes on its own, so they did not line up:

- **annotate** from the Dashboard started a `jdas annotate` process with a Tkinter window beside the browser. It needed a display on the machine `jdas serve` runs on; without one, the dialog could only offer a phone or tablet (ADR 0044).
- **split-label** from the terminal served its page on 127.0.0.1 and opened it in this computer's browser. So `jdas split-label` needed the `dashboard` extras where `jdas annotate` and `jdas inspect` need nothing beyond Tkinter.

Each tool now follows one rule for where its session is held and how it is shown:

| | Terminal | Dashboard | Phone or tablet |
|---|---|---|---|
| annotate | Tk window (`annotate_ui.py`) | over the page (`dashboard/annotating.py`, `/api/annotate`) | `jdas annotate --remote` (`annotate_web/`) |
| split | Tk window (`label_split_ui.py`) | over the page (`dashboard/label_splitting.py`, `/api/label-split`) | `jdas split-label --remote` (`label_split_web/`) |
| inspect | Tk window (`inspect_ui.py`) | over the page (`dashboard/inspections.py`, `/api/inspections`) | — |

- **The terminal opens a Tk window**, as ADR 0001 has it. `jdas split-label` without `--remote` now opens one (`label_split_ui.py`), showing what the split page shows: the whole image with the Box, the crop around it (`label_split.crop_around`, the page's `region.ts`), a button per new Label, the keys 1 to 6, Back, Skip and Delete Box. Its 127.0.0.1 mode and `--no-browser` are gone, and `--host` and `--port` go with `--remote` only, as for annotate.
- **The Dashboard holds the session itself and shows it over the page**, as ADR 0041 does for Inspections. A server of its own is for a page that listens on the network and so must expose much less than the Dashboard (ADR 0036); on this computer there is no such reason. There is no second origin, token, link or port, and no display is needed. Annotate's dialog now offers *over the Dashboard* or *a phone or tablet*. So do Add Label's *Add and annotate* and *Re-annotate the marked images* after an Inspection, which open it over the page. `POST /api/commands/annotate` and `/api/commands/split-label` start a device session with `remote: true`; without it, the tool's window (see *Prefer Tk windows*).
- **A phone or tablet gets a process of its own**, `--remote`, listening on the home network with a token, one device at a time, and the same checks on every request (`jdas.device.app`, `serve_session`).

## Commands and sessions

ADR 0015 has the Dashboard run what its buttons start as `jdas` processes, so that everything a command does to a Project happens in that command, under its own locks, and a button can do nothing a terminal could not. ADR 0041 made one exception, for Inspections, which change nothing. This ADR makes it for annotate and Sort Boxes, which do. So the rule is now:

- **A command that runs to an end is a `jdas` process**: add-to-pool, train, test, reshuffle, cancelling a Label split, and the `--remote` sessions, which serve a device until they are stopped. The Dashboard starts and follows them as Commands, as ADR 0015 has it.
- **An interactive session on this computer is held by `jdas serve`** (inspect, annotate, Sort Boxes), because its UI is the Dashboard's own page.

What ADR 0015 was for still holds:

- **A button can do nothing a terminal could not.** The session classes are the command's own, and so is opening them: `open_annotation` and `annotate_options` refuse what `jdas annotate` refuses, and a Label split starts through the same `check_label_split` and `Pool.start_label_split`.
- **The same locks.** A session that changes the Pool holds the Pool's lock (ADR 0014) for as long as it is open, as the command would for as long as it ran.
- **The same Project log line, with the command.** Its `command` is the command line that does the same from a terminal, built from the request as `--remote`'s is (`annotate_setup.annotate_args`, `label_split.split_label_args`), such as `jdas annotate --only-labels=dog -- POOL`, and `"dashboard": true` says `jdas serve` held it (ADR 0016). The lock's holder still says *Annotate in the Dashboard (jdas serve)*, since that is who to ask to close it.

What it costs:

- **No process of its own.** A crash or a hang in a session is one in `jdas serve`, and a run's model loaded for Suggestions stays in its memory until the session closes; ADR 0041 accepted the same for inspect.
- **Not a Command.** It is not in `GET /api/commands`, and Stop does not apply to it; it has its own routes, Close, and *Resume here* in another tab.
- **Two callers of the setup.** `cli._annotate` and `Annotating.open` both wrap `open_annotation`, so an option added to annotate is added to the request too, as every option of a Dashboard-started command already is.

## Annotate and split, side by side

Both tools are built the same way, so a change to one shows where the other needs it:

| | annotate | split |
|---|---|---|
| Session, no UI | `annotation.py`: `AnnotationSession`, `log_annotate` | `label_split.py`: `SplitSession`, `log_split` |
| Opening it | `annotate_setup.open_annotation` (as `inspect_setup`) | `Pool.start_label_split`, then `SplitSession` |
| Tk window | `annotate_ui.py` | `label_split_ui.py` |
| Device server | `annotate_web/` (app, models, serve, schema) | `label_split_web/` (the same four) |
| Models for both servers | `annotate_web.models`: `AnnotateState`, `annotate_state()`, `why_stale()` | `label_split_web.models`: `SplitState`, `split_state()`, `why_stale()` |
| Held by `jdas serve` | `dashboard/annotating.py`: `Annotating` | `dashboard/label_splitting.py`: `Sorting` |
| CLI seams | `main(ui=…, remote_ui=…)` | `main(label_split_ui=…, label_split_remote_ui=…)` |
| One view, two backends | `AnnotateView` + `AnnotateBackend` | `LabelSplitView` + `LabelSplitBackend` |
| Device page | `AnnotatePage.tsx`, `annotate.html` | `LabelSplitPage.tsx`, `label_split.html` |
| Over the Dashboard | `AnnotateOverlay.tsx` | `LabelSplitOverlay.tsx` |

`jdas.remote_annotate` became `jdas.annotate_web`, and `jdas.label_split` (a package) became `jdas.label_split` (the session module) plus `jdas.label_split_web`. The annotate models were renamed `Annotate*`, as the split ones are `Split*`, so the Dashboard's schema can hold both.

## Held by jdas serve

- **It holds the Pool's lock while it is open**, as the command would for as long as it ran (ADR 0014), because annotating and sorting change the Pool. The holder reads *Annotate in the Dashboard (jdas serve)* or *Sort Boxes in the Dashboard (jdas serve)*. At most one of each is open, and since both take the lock, never both at once.
- **It closes**, writing its Project log line and letting go of the Pool, on *Close*, when the page is left (closing the tab or reloading; the page sends the close as it goes, `keepalive`), and when `jdas serve` stops. Closing annotate drops the current image's unsaved Boxes, as closing the window does; closing Sort Boxes loses nothing. A tab that could not send the close, or a second Dashboard tab, sees *… is open in another tab* with *Resume here* and *Close it*.
- **It is refused at once as the command would be**: the same checks (`annotate_options`, `open_annotation`), with *Nothing to annotate* as a 409. A slow step, loading a run's model for Suggestions (ADR 0045), happens in the request that opens it.
- **The page's view is one component with two backends.** `AnnotateView` and `LabelSplitView` take where their session is held as a small backend (load, act, the image's URL, finish, and on a device, claim). Each stylesheet is under its view's class (`.annotate-view`, `.label-split-view`), so it never touches the Dashboard. The device pages' base is `annotate/page.css`.

## Prefer Tk windows

Over the page is the Dashboard's default, but some prefer the windows: a desktop window of its own, the Tk keys, more room than a browser tab leaves. So the Project details offer **Prefer Tk windows**. Ticked, annotate, inspect and Sort Boxes (start or continue) open in their window on this computer instead of over the page, everywhere the page opens them: the dialogs, Add Label's *Add and annotate*, *Re-annotate the marked images*, and inspecting the Pool or a run.

- **A window is a command, as from the terminal.** The page sends the same request as for a device without `remote` (`POST /api/commands/annotate`, `/api/commands/split-label`, `/api/commands/inspect`), and `jdas serve` starts `jdas annotate …`, `jdas split-label` or `jdas inspect …` as a process (ADR 0015) that opens its window. It holds the Pool's lock and writes its own Project log line with its real command line, and the page follows it as a Command: *… is open in a window on this computer*, then how it ended, with inspect's Marked images read back from its output.
- **It needs a display.** Without one (`config.windows.available` false) the box cannot be ticked and says why, and the server answers a window request with 409, as for the folder dialog.
- **It is kept in this browser** (`localStorage`), not in the Project: it is a preference of whoever sits at this screen, like where to annotate (ADR 0044). A phone or tablet stays a choice in the dialogs either way.

## Considered Options

- **A browser page as every tool's terminal mode:** it would make the `dashboard` extras needed for everything, and turn the Tk windows of annotate and inspect into a second copy of the pages that nobody uses.
- **On this computer, a `jdas annotate` or `split-label` process with its own server, in a tab:** what split-label did first. It meant a second origin, token and port for a page in the same browser, a link read from the command's output, and a session that stayed open, with the Pool locked, in a tab nobody looked at. ADR 0041 turned down the same for Inspections.
- **A child `jdas annotate` serving on a private local socket, with `jdas serve` passing the page's requests on:** it would keep ADR 0015 whole and isolate a crash, at the cost of a proxy layer and a server in every session, close to the separate-port version above, hidden behind the Dashboard's address.
- **Keep the Tk window for annotate on the Dashboard:** it needs a display, and leaves annotate the one tool shown beside the browser rather than in it.

## Consequences

- The Dashboard works over SSH with no display for every tool: one forwarded port covers annotating, inspecting and sorting.
- A change to the sorting screen is made twice, in `label_split_ui.py` and `LabelSplitView`, as annotate's already was.
- `jdas serve` holds the Pool's lock itself while Annotate or Sort Boxes is open over a page.
- The Dashboard opens a tool's window only when *Prefer Tk windows* is ticked.

This amends ADR 0015 (see *Commands and sessions*), and revisits ADR 0044's switch (no display no longer forces a device) and ADR 0046's *where a session is held*.
