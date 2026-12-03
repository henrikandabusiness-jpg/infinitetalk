"""Weight catalog and the aria2 "file is really here" check.

aria2c preallocates the final size as soon as a download starts, and leaves
a ``.aria2`` sidecar until the file is complete. Size alone is not presence.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

# Decimal gigaoctet / megaoctet, matching the size floors in the spec.
GO = 10**9
MO = 10**6


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    remote: str
    subdir: str
    min_bytes: int

    @property
    def filename(self) -> str:
        return self.remote.rsplit("/", 1)[-1]

    @property
    def comfy_name(self) -> str:
        """Filename as ComfyUI lists it inside the model folder."""
        parts = Path(self.subdir).parts
        if len(parts) == 1:
            return self.filename
        return str(Path(*parts[1:]) / self.filename)


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        "Kijai/WanVideo_comfy_fp8_scaled",
        "I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors",
        "diffusion_models",
        14 * GO,
    ),
    ModelSpec(
        "Kijai/WanVideo_comfy_fp8_scaled",
        "InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors",
        "diffusion_models/InfiniteTalk",
        1 * GO,
    ),
    ModelSpec(
        "Kijai/wav2vec2_safetensors",
        "wav2vec2-chinese-base_fp16.safetensors",
        "wav2vec2",
        100 * MO,
    ),
    ModelSpec(
        "Kijai/WanVideo_comfy",
        "umt5-xxl-enc-bf16.safetensors",
        "text_encoders",
        5 * GO,
    ),
    ModelSpec(
        "Kijai/WanVideo_comfy",
        "Wan2_1_VAE_bf16.safetensors",
        "vae",
        100 * MO,
    ),
    ModelSpec(
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/clip_vision/clip_vision_h.safetensors",
        "clip_vision",
        1 * GO,
    ),
    ModelSpec(
        "Kijai/WanVideo_comfy",
        "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
        "loras",
        100 * MO,
    ),
)


def spec_by_remote(remote: str) -> ModelSpec:
    for spec in MODEL_SPECS:
        if spec.remote == remote:
            return spec
    raise KeyError(remote)


def hub_version_ok(version: str) -> bool:
    """True when huggingface_hub is at least 0.32."""
    core = version.split("+", 1)[0]
    numbers: list[int] = []
    for part in core.split(".")[:3]:
        digits = ""
        for char in part:
            if char.isdigit():
                digits += char
            else:
                break
        if not digits:
            break
        numbers.append(int(digits))
    while len(numbers) < 2:
        numbers.append(0)
    return (numbers[0], numbers[1]) >= (0, 32)


def is_model_present(path: Path, min_bytes: int) -> bool:
    """Present only when the sidecar is gone and the size clears the floor."""
    sidecar = Path(str(path) + ".aria2")
    if sidecar.exists():
        return False
    if not path.is_file():
        return False
    return path.stat().st_size >= min_bytes


def hf_resolve_url(repo: str, remote: str) -> str:
    encoded = "/".join(quote(part, safe="") for part in remote.split("/"))
    return f"https://huggingface.co/{repo}/resolve/main/{encoded}"


def hf_download(repo: str, remote: str, dest: Path) -> None:
    """Authenticated fallback. ``HF_TOKEN`` is read from the environment."""
    token = os.environ.get("HF_TOKEN") or None
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub is not installed") from exc
    try:
        cached = hf_hub_download(repo_id=repo, filename=remote, token=token)
    except Exception as exc:
        message = str(exc)
        if token and token in message:
            message = message.replace(token, "[redacted]")
        raise SystemExit(
            f"huggingface_hub download failed for {repo}/{remote}: {exc.__class__.__name__}: {message}"
        ) from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, dest)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 2
    command = argv[1]
    if command == "catalog":
        for spec in MODEL_SPECS:
            print(f"{spec.repo}\t{spec.remote}\t{spec.subdir}\t{spec.min_bytes}")
        return 0
    if command == "url":
        print(hf_resolve_url(argv[2], argv[3]))
        return 0
    if command == "present":
        return 0 if is_model_present(Path(argv[2]), int(argv[3])) else 1
    if command == "hf-download":
        hf_download(argv[2], argv[3], Path(argv[4]))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
