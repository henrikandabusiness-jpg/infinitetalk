import os
import subprocess
import sys

from itlib.models import GO, MO, MODEL_SPECS, hf_resolve_url, hub_version_ok, is_model_present, main


def test_catalog_matches_the_seven_weights():
    assert len(MODEL_SPECS) == 7
    assert [spec.min_bytes for spec in MODEL_SPECS] == [
        14 * GO,
        1 * GO,
        100 * MO,
        5 * GO,
        100 * MO,
        1 * GO,
        100 * MO,
    ]
    assert MODEL_SPECS[0].subdir == "diffusion_models"
    assert MODEL_SPECS[1].subdir == "diffusion_models/InfiniteTalk"
    assert MODEL_SPECS[1].comfy_name.startswith("InfiniteTalk/")
    assert MODEL_SPECS[5].comfy_name == "clip_vision_h.safetensors"
    assert MODEL_SPECS[6].filename.startswith("lightx2v_")
    assert {spec.repo for spec in MODEL_SPECS} >= {
        "Kijai/WanVideo_comfy_fp8_scaled",
        "Kijai/wav2vec2_safetensors",
        "Kijai/WanVideo_comfy",
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
    }


def test_resolve_url_stays_on_huggingface():
    url = hf_resolve_url(MODEL_SPECS[0].repo, MODEL_SPECS[0].remote)
    assert url.startswith("https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/")
    assert url.endswith("Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors")


def test_present_requires_size_and_no_aria2_sidecar(tmp_path):
    target = tmp_path / "weights.safetensors"
    target.write_bytes(b"x" * 50)
    assert is_model_present(target, 50)
    assert is_model_present(target, 49)
    assert not is_model_present(target, 51)
    sidecar = tmp_path / "weights.safetensors.aria2"
    sidecar.write_text("incomplete")
    assert not is_model_present(target, 1)
    sidecar.unlink()
    assert not is_model_present(tmp_path / "missing.safetensors", 1)


def test_cli_present_exit_codes(tmp_path):
    target = tmp_path / "weights.safetensors"
    target.write_bytes(b"abcdef")
    assert main(["models", "present", str(target), "6"]) == 0
    (tmp_path / "weights.safetensors.aria2").write_text("")
    assert main(["models", "present", str(target), "1"]) == 1


def test_catalog_cli_is_tab_separated():
    env = os.environ.copy()
    env["PYTHONPATH"] = "scripts"
    completed = subprocess.run(
        [sys.executable, "-m", "itlib.models", "catalog"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    lines = [line for line in completed.stdout.splitlines() if line]
    assert len(lines) == 7
    repo, remote, subdir, floor = lines[0].split("\t")
    assert repo == "Kijai/WanVideo_comfy_fp8_scaled"
    assert remote.endswith(".safetensors")
    assert subdir == "diffusion_models"
    assert int(floor) == 14 * GO


def test_hub_version_floor():
    assert hub_version_ok("0.32.0")
    assert hub_version_ok("0.32")
    assert hub_version_ok("1.0.0")
    assert not hub_version_ok("0.31.9")
    assert not hub_version_ok("0.31")
