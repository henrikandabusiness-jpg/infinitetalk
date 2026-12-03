#!/usr/bin/env bash
# Machine entrypoint. ComfyUI is started by setup-prod.sh on loopback.
# This process only publishes the log directory, then the worker loop.
set -euo pipefail

ROOT="${WORKSPACE_DIR:-/workspace}"
export PYTHONPATH="${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
export PATH="${ROOT}/venv/bin:${PATH}"
export PYTHONUNBUFFERED=1
mkdir -p "${ROOT}/logs"

python -m itlib.logserver --host 0.0.0.0 --port 8189 --root "${ROOT}/logs" &

if ! bash "${ROOT}/scripts/setup-prod.sh" 2>&1 | tee -a "${ROOT}/logs/setup.log"; then
  echo "setup failed; asking the server to terminate the machine" >&2
  python -m itlib.control terminate || true
  exit 1
fi

if ! python -m itlib.control wait-comfy; then
  echo "ComfyUI did not start; asking the server to terminate the machine" >&2
  python -m itlib.control terminate || true
  exit 1
fi

exec python "${ROOT}/scripts/worker.py"
