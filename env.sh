# Source before every command:  source env.sh
# Keeps everything -- tools, Python env, model weights, caches, temp files --
# inside this project folder, so cleanup is a single `rm -rf` of the folder.

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJ

export PATH="$PROJ/.tools:$PATH"                 # uv binary lives here
export UV_CACHE_DIR="$PROJ/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PROJ/.tools/python"
export UV_PROJECT_ENVIRONMENT="$PROJ/.venv"
export HF_HOME="$PROJ/.cache/huggingface"         # model weights
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$PROJ/.cache/torch"
export TRITON_CACHE_DIR="$PROJ/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PROJ/.cache/inductor"
export XDG_CACHE_HOME="$PROJ/.cache"
export MPLCONFIGDIR="$PROJ/.cache/matplotlib"
export TMPDIR="$PROJ/.cache/tmp"
export PYTHONNOUSERSITE=1                         # ignore ~/.local Python packages
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$PROJ/.tools" "$TMPDIR" "$PROJ/logs"

if [ -f "$PROJ/.venv/bin/activate" ]; then
  source "$PROJ/.venv/bin/activate"
fi
