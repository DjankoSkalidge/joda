# One photo or video dropped on the Dashboard is uploaded, and recorded as `upload:<name>`

Dropping one photo or video on the Dashboard's Pool panel (or choosing it with a click) adds it to the Pool as it is. A browser hands a dropped file's bytes and name to the page, never its path (ADR 0015), so the page uploads it: `POST /api/upload-to-pool?filename=<name>` with the file as the body. The server streams it to a folder of its own temporary files, starts `joda add-to-pool <that file> <pool> --count 1 --recorded-source upload:<name>` like any other button, and removes the folder once the command has ended. A video gives one frame.

- **add-to-pool takes a single file as SOURCE**: it is the one item of its folder, so the picking, the checks (size, blank, `--filter-blur`), the Pool lock, the numbering and the Project log all work as for a folder. A file named on purpose is not held to `--ignore`; one inside a Pool is refused, as Pools are never picked from.
- **`--recorded-source TEXT` says where it came from**: the Manifest's line, its `# source:` and the Project log record `upload:IMG_2041.jpg` instead of a temporary path that is gone a moment later. A video frame keeps its moment: `upload:clip.mp4@12.400`. It is only accepted for a single file, and must fit on one Manifest line (no tabs or line breaks).
- **One file at a time**: dropping several files, or a folder, is answered on the page with what to do instead (choose a Source folder in the form). Folders would need `--count all`, reading folder trees in the browser and uploading whole videos for one frame each.
- **The name is checked before anything is saved**: a plain file name (no `/`, `\`, leading dot or control characters) with an image or video extension joda reads; an empty body is refused too. The Pool lock is looked at before and after the upload, so a Pool open in annotate is refused at once.

## Requests that change something

ADR 0015 lets a request change something only when it is JSON with the header `X-Joda: 1` from the Dashboard's own `Origin`. An upload's body is the file, so `/api/upload-to-pool` alone takes `Content-Type: application/octet-stream` instead, still with `X-Joda: 1` and the `Origin` check. That header is what keeps other sites out: a form or a `no-cors` request cannot send it, and a request with it needs a CORS preflight, which the server never approves. Every other endpoint still refuses anything but JSON.

## Considered Options

- **Drop folders and several files too**: needs `--count all` in add-to-pool (a count of files makes videos give extra frames when files are rejected or added before), and an upload of every video in full for one frame each.
- **Keep uploads in the Project** (`source_media/dropped/…`): the Manifest would point at a file that stays, but the server would write Project files itself (ADR 0012), and every video would be kept whole.
- **Read the file's path from the drop** (`text/uri-list`): no copy at all, but whether a browser offers it for files differs per browser and file manager.
- **Refuse a file dropped twice**: the Manifest can only recognise a repeat by its source, and an upload's name says nothing about its contents. A hash in the recorded source (`upload:IMG_2041.jpg#sha256:…`) would do it; not done for now.

## Consequences

- The same file dropped twice is added twice.
- The Manifest's `# command:` line still shows the temporary path the command ran on; the picture's own line and `# source:` show `upload:<name>`.
- An upload is held in the server's temporary folder until add-to-pool has read it. Where `/tmp` is in memory (tmpfs), a large video takes memory for that while.
- `joda serve` over SSH can still add an upload: add-to-pool opens no window.

## Amended

The drop target is the Pool hexagon on the stage, no longer the Pool panel: dragging a file over it highlights it and says what a drop does, and the upload's progress and any refusal (several files, a folder) are shown under the stage with the other command statuses. There is no click to choose a file any more, and the Pool panel no longer has an Add to Pool section: a folder is added with the **Add to Pool** button above the Pool hexagon.
