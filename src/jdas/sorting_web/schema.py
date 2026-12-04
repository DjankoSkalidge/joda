"""Print the Sort Boxes page's OpenAPI schema, which its types are generated from (as for the Dashboard, ADR 0012).

    uv run python -m jdas.sorting_web.schema > frontend/openapi-sort_boxes.json
"""

from __future__ import annotations

import json
from pathlib import Path

from jdas.sorting import SortSession
from jdas.sorting_web.app import create_sort_app


def schema_json() -> str:
    # The schema does not look at the session; an unstarted one stands in for it.
    session = SortSession.__new__(SortSession)
    schema = create_sort_app(session, token="", host="127.0.0.1", port=0, page=Path("PAGE")).openapi()
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    print(schema_json(), end="")
