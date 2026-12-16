# joda installs with everything it needs

Partly supersedes ADR 0006, ADR 0012 and ADR 0048: the `inspect`, `dashboard` and `quantize` extras are gone.

ONNX Runtime, FastAPI and `onnx` were optional, so that nobody paid for a feature they did not use. That fitted a set of terminal tools. Since then the Dashboard has become the way joda is used, and its Inspect, Suggestions and Export need the other two extras, so every install instruction asked for all three. Someone who typed `pip install joda` got a joda without its Dashboard.

Before the first release on PyPI, all of them become normal dependencies: `fastapi`, `uvicorn`, `segno`, `onnxruntime` and `onnx`. One plain install gives everything, and no command answers that a package must be installed first.

The training tools are still not dependencies: they run in environments of their own (ADR 0007, 0031).

## Considered Options

- **Keep only `quantize` optional**: saves about 30 MB, next to the 75 MB of ONNX Runtime, but leaves the Dashboard with an Export button that fails on a plain install.
- **Keep the extras, and add an `all`**: the plain name would still install the least useful joda.

## Consequences

- joda installs only where ONNX Runtime has a build. As of version 1.32 (December 2026) that leaves out Macs with an Intel processor and Python 3.15. Before, joda installed there without Inspect and quantizing.
- `onnxruntime` is always the CPU build. To use a GPU for Inspection, replace it by `onnxruntime-gpu` in joda's environment; a later `uv sync` or upgrade puts the CPU build back.
- `joda inspect` and `joda quantize` still say so when ONNX Runtime cannot be loaded, because such a swap can go wrong.
