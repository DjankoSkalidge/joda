# The Dashboard starts commands as joda processes, picks folders with a native dialog, and serves its form defaults

The Dashboard's buttons (`add-to-pool`, annotate, Add Label, train, inspect) start the same `joda` commands as the terminal. The server runs them as child processes (`python -m joda ...`, with the server's own interpreter), built from typed request bodies: the page sends fields such as `count` or `note`, never a command line, and the server turns them into an argument list without a shell. Everything a command does to a Project still happens in that command, under its own locks (ADR 0013, 0014), so a button can do nothing a terminal could not.

## Commands

- `POST /api/commands/<command>` starts one and answers `202` with a **Command** record: an id, the argument list, when it started, and, once it has ended, its exit code. `GET /api/commands` lists those this server started; `GET /api/commands/{id}` adds the ends of its output.
- Each child gets its own session (`start_new_session`, so its process group is its own and Ctrl+C on `joda serve` does not reach it), `stdin` from `/dev/null`, and `stdout` and `stderr` written to files in a temporary folder of the server's. No pipe: a child never dies of a closed pipe when the server goes away. A thread per child waits for it, so none is left a zombie.
- The Command records live only in the server's memory. They are lost when it stops, which is the one thing ADR 0012's "stores nothing" lets go: a command's early error (a taken `--name`, a Pool open in annotate) has no folder of its own to be written to. Everything that lasts is still in the Project's files.
- **train** is always started with `-y`. The server chooses `--name` itself when none is given (`next_run_name`), so it knows the run's folder before the run makes it, and the Command record names it.
- **inspect** prints its Marked images on stdout, one per line; the server reads them back from the output file when it ends, so the page can offer `annotate --redo` on them.
- **Add Label** is `annotate --labels` with the Label set plus the new Labels: annotate opens, as it would from a terminal.
- annotate and add-to-pool refuse a Pool another command holds, themselves (ADR 0014). The server also looks first (`holder_of`), so the page gets a `409` with who holds it at once, and the Pool summary says who has it open.

## Stopping a Training run

`POST /api/runs/{name}/stop` with `test` (stop and test: SIGINT to the process group) or `skip-test` (stop without testing: SIGTERM to `train` alone), as ADR 0013 describes. It works on any running run, also one started in a terminal or by an earlier server, with these checks first, since a pid in a lock file can be stale or reused:

- the run's lock is held, and its pid is a live process whose command line is a `joda train`;
- SIGINT goes to the group only when the pid leads its own group (`getpgid(pid) == pid`), which is so for every run the Dashboard started. A run started in a terminal shares its group with the shell's job (`| tee`), so only `skip-test` is offered for it, and Ctrl+C in that terminal does the rest.

## Windows: annotate, inspect and the folder dialog

Annotate and inspect are Tkinter windows (ADR 0001) and open on the machine `joda serve` runs on, which is always the one the browser runs on (127.0.0.1 only). On Linux they need `DISPLAY` or `WAYLAND_DISPLAY` in the server's environment; without it (started over SSH, or by systemd) the config says why windows cannot open, the buttons are disabled with that reason, and their endpoints answer `409`.

A browser does not tell a page the real path of a folder someone picks: `showDirectoryPicker()` gives a handle, `<input webkitdirectory>` relative names. joda needs real paths (`add-to-pool SOURCE`, `inspect FOLDER`). So `POST /api/pick-folder` has the server open the system's folder dialog (Tkinter's `askdirectory`) in a short-lived child process and answer with the chosen absolute path, or `null` when cancelled. One dialog is open at a time (`409` otherwise). The page's path fields stay editable, so a path can be pasted too.

## Form defaults

`GET /api/config` answers with every default, choice and limit the Dashboard's forms need: add-to-pool's, train's (the Model families with their default models, val, Background ratio, the fixed settings), inspect's (Confidence threshold and its range, the statuses), the Test reserve defaults, and whether windows can open. They come from the same constants the CLI's options use, so the terminal and the Dashboard cannot drift apart, and through the OpenAPI schema the page's types follow them.

## Requests that change something

Before the first of these endpoints, the rules every non-GET request must pass, on top of ADR 0012's token cookie and Host check:

- an `Origin` header of `http://127.0.0.1:{port}` or `http://localhost:{port}`: SameSite cookies are sent from every other port on 127.0.0.1 too, since the port is not part of the site;
- `Content-Type: application/json` and an `X-Joda: 1` header, which no form or `no-cors` request can send without a CORS preflight, which the server never approves. The one exception, `/api/upload-to-pool`, takes `application/octet-stream` with the same header (ADR 0019).

GET requests never change anything. The API's interactive docs (`/docs`) load Swagger UI from a CDN and would run that code on the Dashboard's own origin, so they are only served with `joda serve --api-docs`.

## Considered Options

- **The page sends a command line**: one endpoint for all, but the server would be running whatever text a request holds; typed fields leave no room for that and give the page typed forms.
- **Run the commands in the server's process** (call `add_to_pool()` directly): no processes to follow, but Tkinter windows must own the main thread, a crash would take the server down, and SIGINT/SIGTERM could not stop one run without stopping the server.
- **Keep the Command records in a file in the Project**: they would outlive a restart, but the Dashboard would be writing Project files (ADR 0012), and only early errors are not in the Project already.
- **Stop only the runs this server started**: no pid checks, but a server restarted during a ten-hour run could never stop it again.
- **Folder paths by the File System Access API**: gives no absolute path, and Firefox and Safari do not have it.
- **A folder browser drawn by the page** (an endpoint listing subfolders): works without a display, but is a file manager to build and keep, and the native dialog knows bookmarks, mounted drives and recent folders.

## Consequences

- ADR 0012's "stores nothing" now has its one exception, the Command records in memory.
- A Pool's summary changes when its lock does, not only its Metadata file.
- The page sends `X-Joda: 1` with every request; tools such as `curl` must too, for anything but GET.
- `joda serve` from SSH serves a Dashboard without annotate, inspect or the folder dialog; add-to-pool and train still work, with paths typed in.

## Amended

ADR 0041 and ADR 0047 take the interactive sessions on this computer out of this ADR: an Inspection, annotate and Sort Boxes opened from the Dashboard are held by `joda serve` and shown over its page, not run as `joda` processes. They keep its point: the command's own session classes and refusals, the Pool's lock, and a Project log line with the equivalent command line. Commands that run to an end, and the `--remote` sessions, are still `joda` processes as above; the *Windows* section now covers the folder dialog and `POST /api/commands/inspect` only.

ADR 0055 has the Dashboard make a Training run's folder itself, with the request in its record, and start it as `joda train --run FOLDER -y`. So it passes no training flags, and a refusal once the run is created is in the run's record.
