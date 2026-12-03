"""InfiniteTalk frame windows: 81 frames, then steps of 72, at 25 fps.

The sampler overlap is the difference (motion frames = 9), so a legal clip
always ends on a window boundary: 81 + 72k.
"""

from __future__ import annotations

import math

FPS = 25
FIRST_WINDOW = 81
WINDOW_STRIDE = 72
MOTION_FRAMES = FIRST_WINDOW - WINDOW_STRIDE


def raw_frame_count(audio_seconds: float, fps: int = FPS) -> int:
    """Frames needed to cover ``audio_seconds``, rounded up to a whole frame."""
    if audio_seconds <= 0:
        raise ValueError("audio duration must be positive")
    if fps <= 0:
        raise ValueError("fps must be positive")
    microseconds = int(math.floor(audio_seconds * 1_000_000 + 0.5))
    frames = (microseconds * fps + 1_000_000 - 1) // 1_000_000
    return max(1, frames)


def align_frame_count(audio_seconds: float, fps: int = FPS) -> int:
    """Smallest 81 + 72k frame count that covers the audio."""
    raw = raw_frame_count(audio_seconds, fps)
    if raw <= FIRST_WINDOW:
        return FIRST_WINDOW
    extra = raw - FIRST_WINDOW
    windows_after_first = (extra + WINDOW_STRIDE - 1) // WINDOW_STRIDE
    return FIRST_WINDOW + WINDOW_STRIDE * windows_after_first


def window_count(num_frames: int) -> int:
    if num_frames < FIRST_WINDOW or (num_frames - FIRST_WINDOW) % WINDOW_STRIDE != 0:
        raise ValueError(f"frame count {num_frames} is not a window boundary")
    return 1 + (num_frames - FIRST_WINDOW) // WINDOW_STRIDE


def pad_duration_seconds(num_frames: int, fps: int = FPS) -> float:
    """Duration the audio must reach, including the silence padding."""
    if num_frames <= 0 or fps <= 0:
        raise ValueError("frame count and fps must be positive")
    return num_frames / fps


def ffmpeg_pad_command(source: str, dest: str, duration_seconds: float) -> list[str]:
    """Pad with silence up to ``duration_seconds`` and trim anything longer."""
    duration = f"{duration_seconds:.6f}"
    return [
        "ffmpeg",
        "-y",
        "-i",
        source,
        "-af",
        f"apad=whole_dur={duration},atrim=0:{duration}",
        "-t",
        duration,
        "-c:a",
        "pcm_s16le",
        dest,
    ]


def ffprobe_duration_command(source: str) -> list[str]:
    return [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        source,
    ]
