#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${SBS_CONDA_ENV:-sbs-depthpro2}"

# Locate conda python directly so this works from desktop launchers and non-interactive shells
CONDA_BASE=""
for candidate in \
    "${CONDA_PREFIX_1:-}" \
    "$HOME/miniconda3" \
    "$HOME/anaconda3" \
    "$HOME/miniforge3" \
    "$HOME/mambaforge" \
    "/opt/conda"; do
    if [[ -n "$candidate" && -x "$candidate/envs/$ENV_NAME/bin/python" ]]; then
        CONDA_BASE="$candidate"
        break
    fi
done

if [[ -z "$CONDA_BASE" ]] && command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
fi

PYTHON_BIN="$CONDA_BASE/envs/$ENV_NAME/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Error: Conda environment '$ENV_NAME' not found at '$PYTHON_BIN'." >&2
    echo "Create it with:" >&2
    echo "  conda create -y -n $ENV_NAME python=3.11 pip" >&2
    echo "  conda run -n $ENV_NAME pip install -r $SCRIPT_DIR/requirements.txt" >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
cd "$SCRIPT_DIR"

# Default: standalone native Tkinter / CustomTkinter desktop app (no browser required).
# Pass --gradio if you ever want the optional browser UI instead.
if [[ "${1:-}" == "--gradio" ]]; then
    shift
    exec "$PYTHON_BIN" "$SCRIPT_DIR/app.py" "$@"
else
    exec "$PYTHON_BIN" "$SCRIPT_DIR/run.py" "$@"
fi
