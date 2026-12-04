import json
from pathlib import Path

from itlib.graph import (
    AUDIO_SCALE,
    CFG,
    COLOR_MATCH,
    PROMPT,
    RIFE_NODE,
    SCHEDULER,
    SHIFT,
    STEPS,
    build_workflow,
)


def _workflow(**overrides):
    payload = {
        "image_name": "face.png",
        "audio_name": "voice.wav",
        "num_frames": 153,
        "width": 720,
        "height": 1280,
        "attention": "sageattn",
        "block_swap": 10,
        "use_rife": False,
        "seed": 7,
        "filename_prefix": "infinitetalk_job",
    }
    payload.update(overrides)
    return build_workflow(**payload)


def test_fixed_recipe():
    workflow = _workflow()
    assert workflow["14"]["inputs"]["model"].endswith("Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors")
    assert "lightx2v" in workflow["12"]["inputs"]["lora"]
    assert workflow["12"]["inputs"]["merge_loras"] is False
    assert workflow["15"]["inputs"]["steps"] == STEPS == 4
    assert workflow["15"]["inputs"]["scheduler"] == SCHEDULER == "euler"
    assert workflow["15"]["inputs"]["shift"] == SHIFT == 3
    assert workflow["15"]["inputs"]["cfg"] == CFG == 1.0
    assert workflow["10"]["inputs"]["audio_scale"] == AUDIO_SCALE == 1.0
    assert workflow["10"]["inputs"]["num_frames"] == 153
    assert workflow["11"]["inputs"]["colormatch"] == COLOR_MATCH == "mkl"
    assert workflow["11"]["inputs"]["frame_window_size"] == 81
    assert workflow["11"]["inputs"]["motion_frame"] == 9
    assert workflow["11"]["inputs"]["mode"] == "infinitetalk"
    assert workflow["11"]["inputs"]["width"] == 720
    assert workflow["11"]["inputs"]["height"] == 1280
    assert workflow["5"]["inputs"]["positive_prompt"] == PROMPT
    assert workflow["6"]["class_type"] == "CLIPVisionLoader"
    assert workflow["6"]["inputs"]["clip_name"].endswith("clip_vision_h.safetensors")
    assert workflow["13"]["inputs"]["blocks_to_swap"] == 10
    assert workflow["14"]["inputs"]["attention_mode"] == "sageattn"
    assert "compile_args" not in workflow["14"]["inputs"]
    assert workflow["18"]["inputs"]["frame_rate"] == 25
    assert RIFE_NODE not in workflow


def test_rife_doubles_the_frame_rate_only_when_asked():
    workflow = _workflow(use_rife=True, attention="sdpa", block_swap=20)
    assert workflow[RIFE_NODE]["class_type"] == "RIFE_VFI"
    assert workflow[RIFE_NODE]["inputs"]["multiplier"] == 2
    assert workflow[RIFE_NODE]["inputs"]["frames"] == ["16", 0]
    assert workflow["18"]["inputs"]["images"] == [RIFE_NODE, 0]
    assert workflow["18"]["inputs"]["frame_rate"] == 50
    assert workflow["14"]["inputs"]["attention_mode"] == "sdpa"
    assert workflow["13"]["inputs"]["blocks_to_swap"] == 20
    dumped = json.dumps(workflow)
    assert "sageattn_3" not in dumped
    assert "torch.compile" not in dumped
    assert "WanVideoTorchCompileSettings" not in dumped


def test_sources_do_not_select_the_forbidden_modes():
    root = Path("scripts")
    chunks = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".sh"}:
            continue
        if "__pycache__" in path.parts:
            continue
        chunks.append(path.read_text(encoding="utf-8"))
    text = "\n".join(chunks)
    assert "sageattn_3" not in text
    assert "torch.compile" not in text
    assert "SageAttention3" not in text
    assert "WanVideoTorchCompileSettings" not in text


def test_unknown_attention_is_rejected():
    try:
        _workflow(attention="flash_attn_3")
    except ValueError as exc:
        assert "unsupported" in str(exc)
    else:
        raise AssertionError("expected ValueError")
