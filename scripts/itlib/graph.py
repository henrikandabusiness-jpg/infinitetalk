"""InfiniteTalk Single graph for ComfyUI-WanVideoWrapper.

The recipe is fixed. Attention is chosen from the card, and RIFE x2 is
inserted only when the caller already decided memory allows it.
"""

from __future__ import annotations

from itlib.memory import RIFE_MULTIPLIER
from itlib.models import spec_by_remote
from itlib.windows import FIRST_WINDOW, FPS, MOTION_FRAMES

PROMPT = (
    "a person calmly speaking to the camera, talking naturally to a friend, "
    "realistic, highly detailed face, sharp"
)
STEPS = 4
SCHEDULER = "euler"
SHIFT = 3.0
AUDIO_SCALE = 1.0
CFG = 1.0
COLOR_MATCH = "mkl"
BASE_PRECISION = "bf16"
QUANTIZATION = "fp8_e4m3fn_scaled"

BASE_MODEL = spec_by_remote(
    "I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors"
)
TALK_MODEL = spec_by_remote(
    "InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"
)
LORA_MODEL = spec_by_remote(
    "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
)
VAE_MODEL = spec_by_remote("Wan2_1_VAE_bf16.safetensors")
TEXT_MODEL = spec_by_remote("umt5-xxl-enc-bf16.safetensors")
CLIP_MODEL = spec_by_remote("split_files/clip_vision/clip_vision_h.safetensors")
WAV2VEC_MODEL = spec_by_remote("wav2vec2-chinese-base_fp16.safetensors")

SAMPLER_NODE = "15"
RIFE_NODE = "17"
RIFE_CLASS = "RIFE_VFI"


def build_workflow(
    *,
    image_name: str,
    audio_name: str,
    num_frames: int,
    width: int,
    height: int,
    attention: str,
    block_swap: int,
    use_rife: bool,
    seed: int,
    filename_prefix: str,
) -> dict:
    if attention not in {"sageattn", "sdpa"}:
        raise ValueError(f"unsupported attention mode: {attention}")
    if width % 8 or height % 8:
        raise ValueError("width and height must be multiples of 8")

    images_source = [RIFE_NODE, 0] if use_rife else ["16", 0]
    frame_rate = FPS * RIFE_MULTIPLIER if use_rife else FPS

    workflow = {
        "1": {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
        },
        "2": {
            "class_type": "LoadAudio",
            "inputs": {"audio": audio_name},
        },
        "3": {
            "class_type": "WanVideoVAELoader",
            "inputs": {
                "model_name": VAE_MODEL.comfy_name,
                "precision": "bf16",
            },
        },
        "4": {
            "class_type": "LoadWanVideoT5TextEncoder",
            "inputs": {
                "model_name": TEXT_MODEL.comfy_name,
                "precision": "bf16",
                "load_device": "offload_device",
                "quantization": "disabled",
            },
        },
        "5": {
            "class_type": "WanVideoTextEncode",
            "inputs": {
                "positive_prompt": PROMPT,
                "negative_prompt": "",
                "t5": ["4", 0],
                "force_offload": True,
            },
        },
        # ComfyUI's own loader, as in the InfiniteTalk example of WanVideoWrapper.
        # LoadWanVideoClipTextEncoder refuses clip_vision_h: it wants the
        # open-clip-xlm-roberta model (no "log_scale" key → ValueError, test of 4 Dec 2026).
        "6": {
            "class_type": "CLIPVisionLoader",
            "inputs": {"clip_name": CLIP_MODEL.comfy_name},
        },
        "7": {
            "class_type": "WanVideoClipVisionEncode",
            "inputs": {
                "clip_vision": ["6", 0],
                "image_1": ["1", 0],
                "strength_1": 1.0,
                "strength_2": 1.0,
                "crop": "center",
                "combine_embeds": "average",
                "force_offload": True,
            },
        },
        "8": {
            "class_type": "Wav2VecModelLoader",
            "inputs": {
                "model": WAV2VEC_MODEL.comfy_name,
                "base_precision": "fp16",
                "load_device": "offload_device",
            },
        },
        "9": {
            "class_type": "MultiTalkModelLoader",
            "inputs": {"model": TALK_MODEL.comfy_name},
        },
        "10": {
            "class_type": "MultiTalkWav2VecEmbeds",
            "inputs": {
                "wav2vec_model": ["8", 0],
                "audio_1": ["2", 0],
                "normalize_loudness": True,
                "num_frames": num_frames,
                "fps": float(FPS),
                "audio_scale": AUDIO_SCALE,
                "audio_cfg_scale": 1.0,
                "multi_audio_type": "para",
            },
        },
        "11": {
            "class_type": "WanVideoImageToVideoMultiTalk",
            "inputs": {
                "vae": ["3", 0],
                "width": width,
                "height": height,
                "frame_window_size": FIRST_WINDOW,
                "motion_frame": MOTION_FRAMES,
                "force_offload": False,
                "colormatch": COLOR_MATCH,
                "start_image": ["1", 0],
                "clip_embeds": ["7", 0],
                "mode": "infinitetalk",
                "tiled_vae": True,
            },
        },
        "12": {
            "class_type": "WanVideoLoraSelect",
            "inputs": {
                "lora": LORA_MODEL.comfy_name,
                "strength": 1.0,
                "low_mem_load": False,
                "merge_loras": False,
            },
        },
        "13": {
            "class_type": "WanVideoBlockSwap",
            "inputs": {
                "blocks_to_swap": block_swap,
                "offload_img_emb": False,
                "offload_txt_emb": False,
                "use_non_blocking": False,
                "prefetch_blocks": 0,
                "block_swap_debug": False,
            },
        },
        "14": {
            "class_type": "WanVideoModelLoader",
            "inputs": {
                "model": BASE_MODEL.comfy_name,
                "base_precision": BASE_PRECISION,
                "quantization": QUANTIZATION,
                "load_device": "offload_device",
                "attention_mode": attention,
                "block_swap_args": ["13", 0],
                "lora": ["12", 0],
                "multitalk_model": ["9", 0],
            },
        },
        "15": {
            "class_type": "WanVideoSampler",
            "inputs": {
                "model": ["14", 0],
                "image_embeds": ["11", 0],
                "steps": STEPS,
                "cfg": CFG,
                "shift": SHIFT,
                "seed": seed,
                "force_offload": True,
                "scheduler": SCHEDULER,
                "riflex_freq_index": 0,
                "text_embeds": ["5", 0],
                "multitalk_embeds": ["10", 0],
            },
        },
        "16": {
            "class_type": "WanVideoDecode",
            "inputs": {
                "vae": ["3", 0],
                "samples": ["15", 0],
                "enable_vae_tiling": True,
                "tile_x": 272,
                "tile_y": 272,
                "tile_stride_x": 144,
                "tile_stride_y": 128,
            },
        },
        "18": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": images_source,
                "audio": ["2", 0],
                "frame_rate": frame_rate,
                "loop_count": 0,
                "filename_prefix": filename_prefix,
                "format": "video/h264-mp4",
                "pingpong": False,
                "save_output": True,
                "save_metadata": False,
            },
        },
    }
    if use_rife:
        workflow[RIFE_NODE] = {
            "class_type": RIFE_CLASS,
            "inputs": {
                "ckpt_name": "rife47.pth",
                "frames": ["16", 0],
                "clear_cache_after_n_frames": 8,
                "multiplier": RIFE_MULTIPLIER,
                "fast_mode": True,
                "ensemble": False,
                "scale_factor": 1.0,
            },
        }
    return workflow
