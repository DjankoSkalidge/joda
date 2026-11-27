"""Print the annotate page's OpenAPI schema, which its types are generated from (as for the Dashboard, ADR 0012).

    uv run python -m jdas.remote_annotate.schema > frontend/openapi-annotate.json
"""

from __future__ import annotations

import json
from pathlib import Path

from jdas.annotation import AnnotationSession
from jdas.remote_annotate.app import create_remote_app


def schema_json() -> str:
    # The schema does not look at the session; an unstarted one stands in for it.
    session = AnnotationSession.__new__(AnnotationSession)
    schema = create_remote_app(session, token="", host="127.0.0.1", port=0, page=Path("PAGE")).openapi()
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    print(schema_json(), end="")
