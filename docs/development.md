[Docs](README.md) › Develop

# Develop

## Install from a clone

With [uv](https://docs.astral.sh/uv/) and Node.js 20.19 or newer:

```bash
git clone https://github.com/DjankoSkalidge/joda.git && cd joda
./install.sh
(cd frontend && npm ci && npm run build)
```

`./install.sh` links this clone's `joda` into `~/.local/bin`, so changes to the Python code work at
once. The last line builds the Dashboard's page. Run both again after a `git pull`.

## Check

```bash
uv run pytest
uv run ruff check     # lint: settings in pyproject.toml
uv run mypy           # types, for src/joda; the *_side.py programs run elsewhere and are left out
```

All three pass; run them before a commit.

The Dashboard's page is a React + TypeScript app in `frontend/` (needs Node.js 20.19 or newer;
its tests, and so `./build_release.sh`, need 22.22 or newer).
To work on it, run the Vite dev server and `joda serve` side by side, and open the link
`joda serve` prints: the dev server passes the API on to it, and reloads the page on every save.

```bash
cd frontend && npm install && npm run dev        # http://127.0.0.1:5173, the page
joda serve ~/projects/cats --dev-page http://127.0.0.1:5173
```

`npm test` runs the page's tests (Vitest, in `frontend/src/**/*.test.ts(x)`): the logic that lives
only in the page, such as which test set Compare runs scores on, and what the add-to-pool and
Train forms send. They run against a fake API (`src/test/fakeApi.ts`), so no `joda serve` is
needed. `npm run typecheck` checks the page against the API. Its types are generated from
`frontend/openapi.json` before every dev, build and typecheck run. `./build_release.sh` builds
the page into `src/joda/dashboard/static/` and then the wheel, and refuses a wheel without it.

After changing the Dashboard's API models, regenerate the schema the front end's types come
from; a test fails until you do:

```bash
uv run python -m joda.dashboard.schema > frontend/openapi.json
uv run python -m joda.annotate_web.schema > frontend/openapi-annotate.json   # annotate --remote's page
uv run python -m joda.sorting_web.schema > frontend/openapi-sort_boxes.json      # sort-boxes --remote's page
```

## Release

1. Set the version in `pyproject.toml`, run `uv lock`, and date its entry in `CHANGELOG.md`.
2. To try it first, run the **Release** workflow by hand on GitHub: it publishes to TestPyPI.
3. Push a tag with the same version, such as `v0.1.0`. The workflow checks, builds and publishes it
   to PyPI.

PyPI takes each version once, also after it is deleted: a mistake in 0.1.0 is fixed in 0.1.1.
