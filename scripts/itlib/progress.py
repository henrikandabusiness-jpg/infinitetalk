"""Parse the lines generate.py writes, and turn them into a heartbeat."""

from __future__ import annotations

import re

from itlib.timeouts import LOG_TAIL_LINES

PROGRESS_RE = re.compile(r"gen PROGRESSION images=(\d+)/(\d+)")
DONE_RE = re.compile(r"gen DONE in (\d+(?:\.\d+)?)s -> (.+)$")


def format_progress(done: int, total: int) -> str:
    return f"gen PROGRESSION images={done}/{total}"


def format_done(elapsed_seconds: float, path: str) -> str:
    return f"gen DONE in {int(round(elapsed_seconds))}s -> {path}"


def parse_progress(text: str) -> tuple[int, int] | None:
    matches = PROGRESS_RE.findall(text)
    if not matches:
        return None
    done, total = matches[-1]
    return int(done), int(total)


def parse_done(text: str) -> tuple[float, str] | None:
    found = list(DONE_RE.finditer(text))
    if not found:
        return None
    match = found[-1]
    return float(match.group(1)), match.group(2).strip()


def last_log_lines(text: str, limit: int = LOG_TAIL_LINES) -> list[str]:
    lines = text.splitlines()
    return lines[-limit:]


def pace_images_per_second(images_done: int, elapsed_seconds: float) -> float:
    if elapsed_seconds <= 0 or images_done <= 0:
        return 0.0
    return images_done / elapsed_seconds


def estimate_images(value: int, maximum: int, num_frames: int, high_water: int) -> int:
    """Map a ComfyUI progress bar onto frames, never moving backwards."""
    if num_frames <= 0 or maximum <= 0 or value <= 0:
        return high_water
    estimated = min(num_frames, int(value / maximum * num_frames))
    return max(high_water, estimated)


def rife_node_failed(node_type: str | None, node_id: str | None, rife_node_id: str) -> bool:
    if node_type == "RIFE_VFI":
        return True
    return node_id == rife_node_id
