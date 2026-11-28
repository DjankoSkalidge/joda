# The Dashboard sets the Project's name in `jdas_project.json`

A Project is shown by its folder's name, which is often a working name (`data_annotation`, `cats2`) and cannot be changed without moving the folder, which in turn breaks paths kept outside the Project (a virtual environment, an editor's settings, other tools' notes). So a Project can have a name of its own, which the Dashboard shows in its header, in the browser tab and in Project details, in place of the folder's name. It is set from Project details: **Edit name** opens a dialog with the current name, **Confirm** saves it, and **Cancel** changes nothing. An empty name goes back to the folder's name, and the folder is never renamed.

## Where it is kept

The name is the Project's, so it goes in the Project's own record, as `name` in `jdas_project.json`, next to `version` and `created`. With no `name` there, the Project is shown by its folder's name, as before. ADR 0010 keeps every fact out of this file that lives elsewhere; the name lives nowhere else, so it is not a second copy of anything.

A name is one line of at most 80 characters, with spaces at the ends cut off. A `name` that is not, for example one written by hand, is not shown: the folder's name is.

## Who writes it

`jdas init` still makes the record, as the last thing it does (ADR 0010), and nothing else changes it except the Dashboard, which writes this one field: `PUT /api/project/name` with `{"name": "..."}`. It reads the record, sets or removes `name`, keeps every other field as it is, and writes the record in one rename (`atomic_replace`), so a reader never sees half a file. A record that is not a JSON object is not overwritten; the request fails and says so. The request takes the same checks as every request that changes something: the Dashboard's own `Origin`, JSON, and `X-Jdas: 1` (ADR 0015).

This is the second change the server makes itself instead of starting a `jdas` command, after deleting a run (ADR 0020), and for the same reason. ADR 0015 lets a button do nothing a terminal could not, and a terminal can already do this: the record is a small JSON file, and adding `"name": "Garden cats"` in an editor does the same. A command would only wrap that edit and turn an answer given at once (`204`, or `400` for a name that is not one line) into a Command to follow.

No lock is needed. `init` writes the record only before the Project exists, and the server writes the name one request at a time, so two writers never meet. Someone editing the file by hand while the Dashboard saves a name gets whichever was written last, as with any file edited in two places.

## Considered Options

- **A `jdas name PROJECT NAME` command that the dialog starts** (ADR 0015's way for the other buttons): the same from a terminal, but for a one-field edit of a small JSON file, a command, its help, its argument parsing and a Command for the page to follow are more than the change itself.
- **The Dashboard owns `jdas_project.json`**: simpler to say, but it would let later features write anything there, and the file's first job is to mark a folder as a Project, which `init` decides. The Dashboard writes the `name` field only.
- **A file of the Dashboard's own, such as `jdas_dashboard.json`**: ADR 0012 has the Dashboard store nothing of its own, and the name is not the Dashboard's; a terminal command showing the Project would want it too.
- **Rename the folder**: what the name stands in for, and what it is there to avoid.

## Consequences

- `jdas_project.json` holds a version, a date and, when one was set, a name. ADR 0010's "nothing else" now has this one exception.
- `GET /api/project` gives `name` (what the Project is shown by) and `folder` (its folder's own name). Its ETag covers the name, so a rename shows up at once even though the Pool has not changed.
- `jdas init --name` is not added yet; a Project is named on the Dashboard or by editing the file.
