import pytest

from itlib.windows import (
    FIRST_WINDOW,
    FPS,
    MOTION_FRAMES,
    WINDOW_STRIDE,
    align_frame_count,
    ffmpeg_pad_command,
    pad_duration_seconds,
    raw_frame_count,
    window_count,
)


def test_motion_overlap_matches_the_stride():
    assert FIRST_WINDOW == 81
    assert WINDOW_STRIDE == 72
    assert MOTION_FRAMES == 9
    assert FPS == 25


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (1, 81),
        (81 / 25, 81),
        (82 / 25, 153),
        (153 / 25, 153),
        (154 / 25, 225),
        (10, 297),
    ],
)
def test_known_window_ends(seconds, expected):
    assert align_frame_count(seconds) == expected
    assert (expected - 81) % 72 == 0


def test_alignment_never_stops_mid_window():
    for step in range(1, 400):
        seconds = step / 10
        frames = align_frame_count(seconds)
        raw = raw_frame_count(seconds)
        assert frames >= 81
        assert (frames - 81) % 72 == 0
        assert frames >= raw
        if frames > 81:
            assert frames - 72 < raw
        assert window_count(frames) == 1 + (frames - 81) // 72


def test_pad_duration_is_the_aligned_clip():
    frames = align_frame_count(10)
    assert pad_duration_seconds(frames) == pytest.approx(frames / 25)


def test_ffmpeg_pads_with_silence_then_trims():
    command = ffmpeg_pad_command("in.wav", "out.wav", 6.12)
    assert command[0] == "ffmpeg"
    assert "apad=whole_dur=6.120000,atrim=0:6.120000" in command
    assert command[-1] == "out.wav"


def test_non_positive_audio_is_rejected():
    with pytest.raises(ValueError):
        align_frame_count(0)
    with pytest.raises(ValueError):
        align_frame_count(-1)


def test_window_count_rejects_a_mid_window_length():
    with pytest.raises(ValueError):
        window_count(100)
