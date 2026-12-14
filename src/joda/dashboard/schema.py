"""Print the Dashboard API's OpenAPI schema, which the front end's types are generated from.

    uv run python -m joda.dashboard.schema > frontend/openapi.json

A test fails while the committed copy differs, so a renamed field shows up in
the Python tests too, not only in the front-end build (ADR 0012).
"""

from __future__ import annotations

import json
from pathlib import Path

from joda.dashboard.app import create_app


def schema_json() -> str:
    schema = create_app(Path("PROJECT"), token="", port=0).openapi()
    schema["info"]["version"] = "see joda"  # the schema changes with the API, not with every release
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    print(schema_json(), end="")
