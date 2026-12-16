# The Dashboard is a React front end on a Python API

Partly superseded by ADR 0056: FastAPI and uvicorn are normal dependencies, and there is no `dashboard` extra.

The Dashboard is two parts in this repo. `joda serve PROJECT` runs a FastAPI app (`src/joda/dashboard/`) that reads the Project's files, using joda's own readers, and serves them as JSON. The page is a React app written in TypeScript and built with Vite, in a sidecar project at `frontend/` with its own `package.json`. Vite builds it into `src/joda/dashboard/static/`, and that output ships in the wheel, so installing `joda[dashboard]` needs no Node.js; only working on the front end does. The API's typed models produce an OpenAPI schema, and the front end's TypeScript types are generated from it, so a renamed field breaks the front-end build instead of failing quietly in the browser.

The Dashboard stores nothing of its own: the Project folder stays the only source of truth, and annotate and inspect stay the Tkinter windows of ADR 0001. It shows what the Project's files already hold: the Pool from `joda_metadata.json`, and Training runs, their scores and their reasons (`train --note`) from `joda_train.json`, `joda_structure.json` and `results.csv`. Passes and `pass.json`, as proposed in `joda_cycle/`, are not part of it.

This decides differently from ADR 0001 on purpose. Annotate is one canvas and a few buttons, where a light install mattered most. What the Dashboard should become is still open, and charts, image grids with Boxes drawn on and live updates are what a component framework and its libraries are for. React has the largest set of those libraries.

## Considered Options

- **Server-rendered HTML with htmx and a chart library**: no second language or build step, but every richer view turns into hand-written JavaScript spread over templates.
- **Svelte instead of React**: less code and smaller bundles, but fewer ready-made chart and UI libraries and fewer examples.
- **Starlette instead of FastAPI**: smaller, but without typed models there is no schema to generate the front end's types from.
- **A separate repo for the front end**: the API and the page change together, and two repos would let their versions drift apart.

## Consequences

- joda now has two languages and two toolchains. The front end must be built before a release, or the wheel ships without a Dashboard.
- The API and its schema are a contract between the two parts: change a model, regenerate the types and rebuild. The schema is committed as `frontend/openapi.json` (made by `python -m joda.dashboard.schema`), and a Python test fails while it is out of date, so a renamed field fails the Python tests too. Operation IDs are set by hand (`getProject`, `listRuns`, ...), since the generated client functions are named after them.
- The API has no version in its paths (`/api/...`): the page and the API ship together in one wheel, so they never meet in different versions. A page left open across a restart notices it by `GET /api/session` (a new `started`) or by 401s, since each server has a new token.
- The server listens on `127.0.0.1` only, puts a random token in the URL it opens and checks the Host header, because any website open in the browser can send requests to localhost. This must be in place before the first button that starts a command.
- The token link is `/signin?token=...`, a path of its own, so a Vite dev server can pass it on to `joda serve` like `/api`; `joda serve --dev-page URL` prints the link on the dev server. A release is built with `./build_release.sh`, which builds the page before the wheel.
- FastAPI and uvicorn come only with the `dashboard` extra; the rest of joda keeps working without them, as it does without the `inspect` extra.
