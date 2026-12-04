#!/usr/bin/env bash
# Install ComfyUI and, unless IT_ENV_ONLY=1, download the weights and start
# the server on 127.0.0.1:8188. Safe to run twice: clones, the venv and
# finished weights are skipped.
set -euo pipefail

ROOT="${WORKSPACE_DIR:-/workspace}"
COMFY="${COMFYUI_DIR:-${ROOT}/ComfyUI}"
VENV="${ROOT}/venv"
LOG_DIR="${ROOT}/logs"
STAMP="${VENV}/.infinitetalk-env-ready"
NODES="${COMFY}/custom_nodes"
export PYTHONPATH="${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

mkdir -p "${LOG_DIR}"

if [[ -x "${VENV}/bin/python" ]]; then
  PY="${VENV}/bin/python"
else
  PY="$(command -v python)"
fi

env_imports_ok() {
  [[ -x "${VENV}/bin/python" ]] || return 1
  "${VENV}/bin/python" - <<'PY'
import sys
from importlib.metadata import version
import sageattention
import hf_xet
import cv2
from itlib.models import hub_version_ok
installed = version("sageattention")
if not installed.startswith("2."):
    sys.exit(1)
sys.exit(0 if hub_version_ok(version("huggingface_hub")) else 1)
PY
}

nodes_present() {
  local name
  for name in \
    ComfyUI-WanVideoWrapper \
    ComfyUI-KJNodes \
    ComfyUI-VideoHelperSuite \
    ComfyUI-Frame-Interpolation
  do
    [[ -d "${NODES}/${name}/.git" ]] || return 1
  done
}

write_constraints() {
  "${VENV}/bin/python" - <<'PY'
import importlib.metadata as metadata
from pathlib import Path
lines = []
for name in ("torch", "torchvision", "torchaudio"):
    try:
        lines.append(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        pass
# transformers 5 dropped hidden_states from Wav2Vec2Encoder: MultiTalkWav2VecEmbeds
# then fails with "'NoneType' object is not subscriptable" (test of 4 Dec 2026).
lines.append("transformers>=4.50.3,<5")
Path("/tmp/it-constraints.txt").write_text("\n".join(lines) + "\n")
PY
}

install_env() {
  if [[ -f "${STAMP}" ]] && [[ -d "${COMFY}/.git" ]] && nodes_present && env_imports_ok; then
    echo "environment already present"
    return 0
  fi

  if [[ ! -d "${COMFY}/.git" ]]; then
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY}"
  fi
  if [[ ! -x "${VENV}/bin/python" ]]; then
    python -m venv "${VENV}" --system-site-packages
  fi
  PY="${VENV}/bin/python"
  "${PY}" -m pip install --upgrade pip
  write_constraints
  "${PY}" -m pip install \
    -r "${COMFY}/requirements.txt" \
    -c /tmp/it-constraints.txt \
    --upgrade-strategy only-if-needed

  mkdir -p "${NODES}"
  local repo name dest
  for repo in \
    kijai/ComfyUI-WanVideoWrapper \
    kijai/ComfyUI-KJNodes \
    Kosinkadink/ComfyUI-VideoHelperSuite \
    Fannovel16/ComfyUI-Frame-Interpolation
  do
    name="${repo##*/}"
    dest="${NODES}/${name}"
    if [[ ! -d "${dest}/.git" ]]; then
      git clone --depth 1 "https://github.com/${repo}.git" "${dest}"
    fi
    if [[ -f "${dest}/requirements.txt" ]]; then
      "${PY}" -m pip install \
        -r "${dest}/requirements.txt" \
        -c /tmp/it-constraints.txt \
        --upgrade-strategy only-if-needed
    fi
  done

  "${PY}" -m pip install -c /tmp/it-constraints.txt "huggingface_hub[cli,hf_xet]>=0.32"
  # The full wheel links libGL. The runtime image installs that library and
  # fails the build if the import cannot load it.
  "${PY}" -m pip install -c /tmp/it-constraints.txt opencv-python

  if ! "${PY}" - <<'PY'
import sys
from importlib.metadata import version
try:
    import sageattention
except Exception:
    sys.exit(1)
sys.exit(0 if version("sageattention").startswith("2.") else 1)
PY
  then
    "${PY}" -m pip uninstall -y sageattention || true
    "${PY}" -m pip install ninja packaging
    # Compile SageAttention 2 for Ada (8.9: L4, L40, 4090) and Blackwell
    # (12.0: 5090). Not 9.0: v2.2.0 builds its sm90 module with the flags of
    # every target, and ptxas rejects wgmma on sm_89. Not 8.0/8.6 either: they
    # would pull that module in on mixed builds. Other cards run sdpa.
    # Do not install the third generation of that project.
    TORCH_CUDA_ARCH_LIST="8.9;12.0" \
      EXT_PARALLEL="${EXT_PARALLEL:-4}" \
      MAX_JOBS="${MAX_JOBS:-4}" \
      NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:---threads 8}" \
      "${PY}" -m pip install --no-build-isolation \
      "git+https://github.com/thu-ml/SageAttention.git@v2.2.0"
  fi

  "${PY}" - <<'PY'
import sageattention
import hf_xet
from importlib.metadata import version
from itlib.models import hub_version_ok
installed = version("sageattention")
if not installed.startswith("2."):
    raise SystemExit(f"expected SageAttention 2, found {installed}")
if not hub_version_ok(version("huggingface_hub")):
    raise SystemExit("huggingface_hub must be >= 0.32")
if int(version("transformers").split(".", 1)[0]) >= 5:
    raise SystemExit(f"transformers must stay below 5, found {version('transformers')}")
PY
  touch "${STAMP}"
}

download_models() {
  local repo remote subdir min_bytes filename dest_dir dest url
  local -a header=()
  command -v aria2c >/dev/null
  local catalog
  catalog="$("${PY}" -m itlib.models catalog)"
  while IFS=$'\t' read -r repo remote subdir min_bytes; do
    [[ -n "${repo}" ]] || continue
    filename="${remote##*/}"
    dest_dir="${COMFY}/models/${subdir}"
    mkdir -p "${dest_dir}"
    dest="${dest_dir}/${filename}"
    if "${PY}" -m itlib.models present "${dest}" "${min_bytes}"; then
      echo "present ${subdir}/${filename}"
      continue
    fi
    # A short file without a sidecar is a truncated download, not a resume.
    if [[ -f "${dest}" && ! -f "${dest}.aria2" ]]; then
      rm -f "${dest}"
    fi
    url="$("${PY}" -m itlib.models url "${repo}" "${remote}")"
    header=()
    if [[ -n "${HF_TOKEN:-}" ]]; then
      header=(--header "Authorization: Bearer ${HF_TOKEN}")
    fi
    # -c resumes. The size floor is applied afterwards because aria2c
    # preallocates the final length while the sidecar still exists.
    if ! aria2c -x16 -s16 -c "${header[@]}" -d "${dest_dir}" -o "${filename}" "${url}"; then
      echo "aria2c failed for ${subdir}/${filename}; trying huggingface_hub" >&2
    fi
    if "${PY}" -m itlib.models present "${dest}" "${min_bytes}"; then
      echo "downloaded ${subdir}/${filename}"
      continue
    fi
    "${PY}" -m itlib.models hf-download "${repo}" "${remote}" "${dest}" || exit 1
    "${PY}" -m itlib.models present "${dest}" "${min_bytes}" || exit 1
    echo "downloaded ${subdir}/${filename} via huggingface_hub"
  done <<< "${catalog}"
}

start_comfy() {
  if curl --silent --show-error --fail --max-time 5 "http://127.0.0.1:8188/system_stats" >/dev/null 2>&1; then
    echo "ComfyUI already listening on 127.0.0.1:8188"
    return 0
  fi
  echo "starting ComfyUI on 127.0.0.1:8188"
  # main.py resolves its own directory. It must not listen on every interface.
  nohup "${PY}" "${COMFY}/main.py" --listen 127.0.0.1 --port 8188 >> "${LOG_DIR}/comfyui.log" 2>&1 &
  echo $! > "${LOG_DIR}/comfyui.pid"
  disown || true
}

install_env
if [[ "${IT_ENV_ONLY:-0}" == "1" ]]; then
  echo "IT_ENV_ONLY=1: weights left for the machine boot"
  exit 0
fi
download_models
start_comfy
