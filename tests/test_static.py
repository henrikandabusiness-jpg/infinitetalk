import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_shell_scripts_parse():
    for name in ("scripts/setup-prod.sh", "scripts/boot.sh"):
        subprocess.run(["bash", "-n", str(ROOT / name)], check=True)


def test_setup_pins_loopback_aria2_and_the_four_nodes():
    text = (ROOT / "scripts/setup-prod.sh").read_text(encoding="utf-8")
    assert "IT_ENV_ONLY" in text
    assert "aria2c -x16 -s16 -c" in text
    assert "--listen 127.0.0.1" in text
    assert "0.0.0.0" not in text
    for repo in (
        "kijai/ComfyUI-WanVideoWrapper",
        "kijai/ComfyUI-KJNodes",
        "Kosinkadink/ComfyUI-VideoHelperSuite",
        "Fannovel16/ComfyUI-Frame-Interpolation",
    ):
        assert repo in text
    assert "TORCH_CUDA_ARCH_LIST=\"8.9;12.0\"" in text
    assert "SageAttention.git@v2.2.0" in text
    assert "transformers>=4.50.3,<5" in text
    assert "huggingface_hub[cli,hf_xet]>=0.32" in text


def test_boot_publishes_logs_and_terminates_when_comfy_fails():
    text = (ROOT / "scripts/boot.sh").read_text(encoding="utf-8")
    assert "--port 8189" in text
    assert "setup-prod.sh" in text
    assert "worker.py" in text
    assert "itlib.control terminate" in text
    assert "wait-comfy" in text


def test_dockerfile_is_two_stage_and_checks_imports():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS build" in text
    assert "FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime" in text
    assert "IT_ENV_ONLY=1" in text
    assert 'import sageattention' in text
    assert 'import hf_xet' in text
    assert 'import cv2' in text
    runtime = text.split("FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime", 1)[1]
    assert "gcc" in runtime and "libc6-dev" in runtime and "Python.h" in runtime
    for package in ("git", "ffmpeg", "aria2", "wget", "curl", "libgl1", "libglib2.0-0", "libsm6", "libxext6", "libxrender1"):
        assert package in text


def test_workflow_pushes_the_ghcr_image():
    text = (ROOT / ".github/workflows/build-image.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch" in text
    assert "Dockerfile" in text
    assert "scripts/setup-prod.sh" in text
    assert "packages: write" in text
    assert "contents: read" in text
    assert "ghcr.io/henrikandabusiness-jpg/infinitetalk-comfy:latest" in text
    assert "secrets.GITHUB_TOKEN" in text
