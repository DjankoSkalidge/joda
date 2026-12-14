#!/usr/bin/env bash
# Take every screenshot in docs/images/ again, e.g. after a change to the Dashboard or for a theme.
#
# Usage: tools/docs-screenshots/run.sh [THEME]
#   THEME   a stylesheet name from frontend/src/themes (default: the Dashboard's own look)
#
# Makes the ping_pong Example Project in a temporary folder, trains three short runs on it
# (a few minutes on a GPU; downloads the training tool and weights the first time), then
# shoots each scene in scenes.mjs with headless Chrome and writes docs/images/*.webp.
# Needs: joda on PATH (or JODA=...), Google Chrome or Chromium (CHROME=...), Node.js.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
export JODA="${JODA:-joda}"
export THEME="${1:-}"

(cd "$here" && npm install --no-audit --no-fund --silent)

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
project="$work/table_tennis"
shots="$work/shots"

echo "Making the Example Project and three Training runs in $work …"
"$JODA" init "$project" --example ping_pong --seed 7 >/dev/null
"$JODA" train yolo "$project" -y --model yolo26n --epochs 25 --note "first try, small model" >"$work/run1.log" 2>&1
# The Models panel while a run trains: shot halfway through the second run.
"$JODA" train yolo "$project" -y --model yolo26s --epochs 40 --note "bigger model, more epochs" >"$work/run2.log" 2>&1 &
training=$!
csv="$project/runs/002-yolo26s/results.csv"
until [ -f "$csv" ] && [ "$(wc -l < "$csv")" -gt 15 ]; do sleep 3; done   # 15 epochs done
(cd "$here" && node shoot.mjs "$project" "$shots" modelsRunning)
wait "$training"
"$JODA" train yolo "$project" -y --model yolo26n --epochs 18 --count 100 --note "quick check on 100 images" >"$work/run3.log" 2>&1

echo "Shooting …"
(cd "$here" && node shoot.mjs "$project" "$shots" dashboard poolPanel annotationsPanel modelsPanel addToPool \
    annotateDialog annotateView trainDialog compare inspectDialog inspection exportDialog reshuffle terminology projectDetails)
# A paused Train queue: joda serve starts with the queue it finds paused.
cat >"$project/joda_train_queue.json" <<'QUEUE'
{"version": 1, "entries": [
 {"id": "a1b2c3d4", "name": "004-yolo26m", "queued": "2026-12-15T22:40:11", "refused": null,
  "request": {"family": "yolo", "model": "yolo26m", "note": "medium model overnight", "options": {"epochs": 150}}},
 {"id": "e5f6a7b8", "name": "005-rtdetr-l", "queued": "2026-12-15T22:41:02", "refused": null,
  "request": {"family": "rt-detr", "note": "try a transformer", "options": {}}}
]}
QUEUE
(cd "$here" && node shoot.mjs "$project" "$shots" queue)
rm "$project/joda_train_queue.json"
(cd "$here" && node shoot.mjs "$project" "$shots" addAttribute sortBoxes annotationsAttribute)

echo "Writing docs/images …"
"$repo/.venv/bin/python" - "$shots" "$repo/docs/images" <<'PY'
import sys
from pathlib import Path
from PIL import Image
shots, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(exist_ok=True)
for png in sorted(shots.glob("*.png")):
    Image.open(png).save(out / f"{png.stem}.webp", "WEBP", quality=88, method=6)
    print(" ", png.stem)
PY
