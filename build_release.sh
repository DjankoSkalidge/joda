#!/usr/bin/env bash
# Build the wheel and the source package with the Dashboard's page in them (ADR 0012).
#
# The page is built from frontend/ into src/joda/dashboard/static/, which is not in
# git; uv build packs that folder into both. Without this step they ship without a
# page, and `joda serve` shows only its placeholder.
#
# Usage: ./build_release.sh [uv build options]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# The front end's types come from the committed schema; it must match the API.
uv run pytest -q tests/test_dashboard.py -k committed_schema

(cd frontend && npm ci && npm test && npm run build)
test -f src/joda/dashboard/static/index.html

rm -rf dist
uv build "$@"
wheel=$(ls dist/joda-*.whl)
# Not `unzip -l | grep -q`: grep stops at the first match, and pipefail then reports unzip's broken pipe.
if ! unzip -l "$wheel" joda/dashboard/static/index.html >/dev/null; then
    echo "error: $wheel has no Dashboard page" >&2
    exit 1
fi
sdist=$(ls dist/joda-*.tar.gz)
if ! tar -tzf "$sdist" "$(basename "$sdist" .tar.gz)/src/joda/dashboard/static/index.html" >/dev/null; then
    echo "error: $sdist has no Dashboard page" >&2
    exit 1
fi
echo "Built $wheel and $sdist, with the Dashboard page"
