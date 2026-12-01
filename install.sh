#!/usr/bin/env bash
# Install the `jdas` command so it runs from any folder.
#
# Builds or updates the project's .venv with uv, then links .venv/bin/jdas into
# $PREFIX/bin (default ~/.local/bin). The project is installed editable, so code
# changes apply immediately; rerun this script only when dependencies change.
#
# Usage: ./install.sh [uv sync options]
set -euo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bin_dir="${PREFIX:-$HOME/.local}/bin"

if ! command -v uv >/dev/null; then
    echo "error: 'uv' is not installed" >&2
    echo "uv: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

uv sync --project "$project" "$@"

# 'jdas add-to-pool' reads video frames with ffmpeg; everything else works without it.
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    echo "warning: ffmpeg is not installed; 'jdas add-to-pool' will skip videos." >&2
    echo "  Install it with your package manager, e.g. 'sudo apt install ffmpeg'" >&2
fi

# 'jdas inspect' runs models with ONNX Runtime, an optional extra (ADR 0006).
if ! "$project/.venv/bin/python" -c "import onnxruntime" 2>/dev/null; then
    echo "note: 'jdas inspect' needs ONNX Runtime; install it with: $0 --extra inspect" >&2
fi

# 'jdas quantize' converts models with onnx, an optional extra (ADR 0048).
if ! "$project/.venv/bin/python" -c "import onnx, onnxruntime" 2>/dev/null; then
    echo "note: 'jdas quantize' needs onnx and ONNX Runtime; install them with: $0 --extra quantize" >&2
fi

# 'jdas serve' runs the Dashboard on FastAPI and uvicorn, an optional extra (ADR 0012).
if ! "$project/.venv/bin/python" -c "import fastapi, uvicorn" 2>/dev/null; then
    echo "note: 'jdas serve' needs FastAPI and uvicorn; install them with: $0 --extra dashboard" >&2
fi

# The annotation UI needs Tkinter. uv-managed Pythons ship it; a system Python
# on Debian/Ubuntu often does not.
if ! "$project/.venv/bin/python" -c "import tkinter" 2>/dev/null; then
    echo "error: this Python has no Tkinter, which 'jdas annotate' needs." >&2
    echo "  Either: sudo apt install python3-tk" >&2
    echo "  Or use a uv-managed Python: uv python install 3.12 && rm -rf '$project/.venv' && $0" >&2
    exit 1
fi

mkdir -p "$bin_dir"
ln -sfn "$project/.venv/bin/jdas" "$bin_dir/jdas"
echo "Linked $bin_dir/jdas -> $project/.venv/bin/jdas"

case ":$PATH:" in
    *":$bin_dir:"*) echo "Done. Try: jdas --help" ;;
    *) echo "warning: $bin_dir is not on your PATH; add it in your shell config, e.g." >&2
       echo "  echo 'export PATH=\"$bin_dir:\$PATH\"' >> ~/.bashrc" >&2 ;;
esac
