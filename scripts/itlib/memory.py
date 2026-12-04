"""VRAM admission, block swap, attention mode, and the RIFE gate.

SageAttention 2 in this image is compiled for compute capability 12.0 only
(Blackwell RTX 5090 and RTX PRO). Every other card stays on SDPA.
"""

from __future__ import annotations

import math

GIB = 1024**3

# A 24 GB card often reports a few dozen MiB under a full 24 GiB. 22 GiB
# still rejects every 16 GB class card, which cannot hold this recipe.
PHYSICAL_VRAM_FLOOR_BYTES = 22 * GIB
# 24 GB class, including reporting slack. 32 GB and above use less swapping.
VRAM_24GB_CEILING_BYTES = 28 * GIB

BLOCK_SWAP_24GB = 20
BLOCK_SWAP_DEFAULT = 10

RIFE_FRAME_COPIES = 3
RIFE_MARGIN = 1.6
RIFE_MULTIPLIER = 2


def admits_vram(total_bytes: int) -> bool:
    """False when the card is under the physical floor. The caller refuses."""
    return total_bytes >= PHYSICAL_VRAM_FLOOR_BYTES


def block_swap_for_vram(total_bytes: int) -> int:
    """20 blocks on a 24 GB card, 10 on anything larger."""
    if total_bytes <= VRAM_24GB_CEILING_BYTES:
        return BLOCK_SWAP_24GB
    return BLOCK_SWAP_DEFAULT


# Must match TORCH_CUDA_ARCH_LIST in scripts/setup-prod.sh.
SAGE_COMPILED_ARCHS = frozenset({(8, 0), (8, 6), (8, 9), (9, 0), (12, 0)})


def attention_mode(major: int, minor: int) -> str:
    """``sageattn`` on an arch SageAttention 2 was compiled for, ``sdpa`` otherwise.

    The third SageAttention release is never selected: this build does not
    ship it, and it is not part of the recipe.
    """
    if (major, minor) in SAGE_COMPILED_ARCHS:
        return "sageattn"
    return "sdpa"


def parse_compute_capability(value: str) -> tuple[int, int]:
    major, minor = value.strip().split(".", 1)
    return int(major), int(minor)


def frame_bytes(width: int, height: int) -> int:
    """One float32 RGB frame, the working set RIFE keeps on device."""
    return width * height * 3 * 4


def rife_required_bytes(num_frames: int, width: int = 720, height: int = 1280) -> int:
    """Free memory that must cover 3 copies of the clip, with a 1.6 margin."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    needed = num_frames * frame_bytes(width, height) * RIFE_FRAME_COPIES * RIFE_MARGIN
    return math.ceil(needed)


def rife_enabled(free_bytes: int, num_frames: int, width: int = 720, height: int = 1280) -> bool:
    return free_bytes >= rife_required_bytes(num_frames, width, height)


def should_retry_without_rife(used_rife: bool, failed_during_rife: bool) -> bool:
    """The same job is submitted again, once, without interpolation."""
    return used_rife and failed_during_rife
