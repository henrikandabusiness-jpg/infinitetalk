from itlib.progress import (
    estimate_images,
    format_done,
    format_progress,
    last_log_lines,
    pace_images_per_second,
    parse_done,
    parse_progress,
)
from itlib.timeouts import LOG_TAIL_LINES, PROGRESS_LOG_SECONDS


def test_progress_line_round_trip():
    line = format_progress(12, 81)
    assert line == "gen PROGRESSION images=12/81"
    assert parse_progress("noise\n" + line + "\n" + format_progress(40, 81)) == (40, 81)
    assert parse_progress("nothing yet") is None


def test_done_line():
    line = format_done(12.4, "/workspace/jobs/a/output.mp4")
    assert line == "gen DONE in 12s -> /workspace/jobs/a/output.mp4"
    elapsed, path = parse_done("gen PROGRESSION images=81/81\n" + line)
    assert elapsed == 12
    assert path == "/workspace/jobs/a/output.mp4"


def test_log_tail_is_capped_at_fifty_lines():
    text = "\n".join(f"line {index}" for index in range(80))
    tail = last_log_lines(text)
    assert len(tail) == LOG_TAIL_LINES
    assert tail[-1] == "line 79"
    assert tail[0] == "line 30"


def test_pace_is_images_over_elapsed_seconds():
    assert pace_images_per_second(10, 5) == 2
    assert pace_images_per_second(0, 5) == 0
    assert pace_images_per_second(4, 0) == 0


def test_sampler_bar_never_moves_backwards():
    assert estimate_images(2, 4, 81, 0) == 40
    assert estimate_images(1, 4, 81, 40) == 40
    assert estimate_images(4, 4, 81, 40) == 81
    assert PROGRESS_LOG_SECONDS == 30
