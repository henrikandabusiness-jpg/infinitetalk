import pytest

from itlib.gpu import GpuInfo
from itlib.memory import (
    GIB,
    PHYSICAL_VRAM_FLOOR_BYTES,
    admits_vram,
    attention_mode,
    block_swap_for_vram,
    rife_enabled,
    rife_required_bytes,
    should_retry_without_rife,
)
from generate import plan_generation


def test_physical_floor_accepts_a_24gb_card_and_rejects_16gb():
    assert admits_vram(24 * GIB)
    assert admits_vram(PHYSICAL_VRAM_FLOOR_BYTES)
    assert not admits_vram(PHYSICAL_VRAM_FLOOR_BYTES - 1)
    assert not admits_vram(16 * GIB)


def test_block_swap_is_20_on_24gb_and_10_above():
    assert block_swap_for_vram(24 * GIB) == 20
    assert block_swap_for_vram(26 * GIB) == 20
    assert block_swap_for_vram(32 * GIB) == 10
    assert block_swap_for_vram(48 * GIB) == 10


@pytest.mark.parametrize(
    ("major", "minor", "expected"),
    [
        (12, 0, "sageattn"),
        (9, 0, "sageattn"),
        (8, 9, "sageattn"),
        (8, 6, "sageattn"),
        (8, 0, "sageattn"),
        (12, 1, "sdpa"),
        (10, 0, "sdpa"),
        (7, 5, "sdpa"),
    ],
)
def test_attention_is_sage_only_on_the_compiled_archs(major, minor, expected):
    assert attention_mode(major, minor) == expected
    assert attention_mode(major, minor) != "sageattn_3"


def test_sage_archs_match_the_build():
    from pathlib import Path

    from itlib.memory import SAGE_COMPILED_ARCHS

    setup = (Path(__file__).resolve().parents[1] / "scripts/setup-prod.sh").read_text(encoding="utf-8")
    built = setup.split('TORCH_CUDA_ARCH_LIST="', 1)[1].split('"', 1)[0]
    assert {tuple(int(x) for x in a.split(".")) for a in built.split(";")} == set(SAGE_COMPILED_ARCHS)


def test_rife_needs_three_copies_with_the_margin():
    frames = 81
    required = rife_required_bytes(frames, 720, 1280)
    one = 720 * 1280 * 3 * 4
    assert required == pytest.approx(frames * one * 3 * 1.6, abs=1)
    assert rife_enabled(required, frames, 720, 1280)
    assert not rife_enabled(required - 1, frames, 720, 1280)


def test_retry_without_rife_only_after_an_interpolation_crash():
    assert should_retry_without_rife(True, True)
    assert not should_retry_without_rife(True, False)
    assert not should_retry_without_rife(False, True)
    assert not should_retry_without_rife(False, False)


def test_plan_on_blackwell_32gb_uses_sage_and_can_interpolate_a_short_clip():
    gpu = GpuInfo(total_bytes=32 * GIB, free_bytes=30 * GIB, major=12, minor=0)
    plan = plan_generation(1.0, gpu, 720, 1280)
    assert plan["frames"] == 81
    assert plan["attention"] == "sageattn"
    assert plan["block_swap"] == 10
    assert plan["use_rife"] is True


def test_plan_on_24gb_swaps_more_and_skips_rife_when_memory_is_tight():
    gpu = GpuInfo(total_bytes=24 * GIB, free_bytes=2 * GIB, major=8, minor=9)
    plan = plan_generation(60.0, gpu, 720, 1280)
    assert plan["block_swap"] == 20
    assert plan["attention"] == "sageattn"
    assert plan["use_rife"] is False
    assert (plan["frames"] - 81) % 72 == 0


def test_plan_refuses_under_the_floor():
    gpu = GpuInfo(total_bytes=16 * GIB, free_bytes=15 * GIB, major=8, minor=9)
    with pytest.raises(MemoryError):
        plan_generation(1.0, gpu, 720, 1280)
