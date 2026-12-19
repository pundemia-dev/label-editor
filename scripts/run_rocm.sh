#!/usr/bin/env bash
# Launch the editor with a ROCm-enabled Python environment.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${LABEL_EDITOR_PYTHON:-${BIRD_LABEL_EDITOR_PYTHON:-$root/.venv-rocm/bin/python}}"

if [[ ! -x "$python" && -x "$root/.venv/bin/python" ]]; then
    python="$root/.venv/bin/python"
fi
if [[ ! -x "$python" ]]; then
    echo "Python environment not found." >&2
    echo "Set LABEL_EDITOR_PYTHON or create .venv-rocm with ROCm PyTorch." >&2
    exit 1
fi

if ! "$python" -c \
    'import torch, ultralytics, cv2; assert torch.version.hip and torch.cuda.is_available()' \
    2>/dev/null; then
    echo "This interpreter does not have working ROCm PyTorch and editor dependencies:" >&2
    echo "  $python" >&2
    echo "Set LABEL_EDITOR_PYTHON to a Python environment with ROCm PyTorch." >&2
    exit 1
fi

export LABEL_EDITOR_PYTHON="$python"
exec cargo run --locked --release --manifest-path "$root/Cargo.toml" --bin label-editor -- "$@"
