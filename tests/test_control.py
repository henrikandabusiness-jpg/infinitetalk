import inspect

import pytest

from itlib.control import comfy_alive, wait_comfy
from itlib.gpu import parse_nvidia_smi, read_memavailable
from itlib.timeouts import COMFY_WAIT_SECONDS, JOB_KILL_SECONDS, MEMORY_REFUSE_SECONDS


def test_wait_times_out_on_loopback_only():
    clock_box = [0]
    seen = []

    def clock():
        return clock_box[0]

    def sleep(seconds):
        clock_box[0] += seconds

    def fetch(url, timeout):
        seen.append(url)
        return False

    assert wait_comfy(timeout=6, sleep=sleep, clock=clock, fetch=fetch, alive=lambda: True) is False
    assert seen[0] == "http://127.0.0.1:8188/system_stats"
    assert clock_box[0] >= 6


def test_wait_succeeds_when_comfy_answers():
    clock_box = [0]
    tries = {"n": 0}

    def fetch(url, timeout):
        tries["n"] += 1
        return tries["n"] >= 2

    assert wait_comfy(
        timeout=30,
        sleep=lambda seconds: clock_box.__setitem__(0, clock_box[0] + seconds),
        clock=lambda: clock_box[0],
        fetch=fetch,
        alive=lambda: True,
    )
    assert tries["n"] == 2


def test_wait_refuses_a_public_bind():
    with pytest.raises(ValueError):
        wait_comfy(host="0.0.0.0", timeout=1, sleep=lambda _s: None, clock=lambda: 0, fetch=lambda *_a, **_k: True)
    assert inspect.signature(wait_comfy).parameters["host"].default == "127.0.0.1"


def test_staged_deadlines():
    assert COMFY_WAIT_SECONDS == 5400
    assert JOB_KILL_SECONDS == 7200
    assert COMFY_WAIT_SECONDS < JOB_KILL_SECONDS
    assert MEMORY_REFUSE_SECONDS == 10


def test_gpu_and_ram_parsers():
    info = parse_nvidia_smi("24564, 1024, 12.0\n")
    assert info.major == 12 and info.minor == 0
    assert info.total_bytes == 24564 * 1024 * 1024
    assert info.free_bytes == 1024 * 1024 * 1024
    assert read_memavailable("MemTotal: 1 kB\nMemAvailable: 2048 kB\n") == 2048 * 1024


def test_wait_gives_up_at_once_when_comfy_died():
    clock_box = [0]

    def sleep(seconds):
        clock_box[0] += seconds

    assert (
        wait_comfy(
            timeout=5400,
            sleep=sleep,
            clock=lambda: clock_box[0],
            fetch=lambda *_a, **_k: False,
            alive=lambda: False,
        )
        is False
    )
    assert clock_box[0] < 5


def test_comfy_alive_reads_pid_and_proc(tmp_path):
    pid_file = tmp_path / "comfyui.pid"
    proc = tmp_path / "proc"
    assert comfy_alive(str(pid_file), str(proc)) is True  # no pid file: keep waiting
    pid_file.write_text("1234\n", encoding="utf-8")
    assert comfy_alive(str(pid_file), str(proc)) is False  # process gone
    (proc / "1234").mkdir(parents=True)
    (proc / "1234" / "status").write_text("Name:\tpython\nState:\tS (sleeping)\n", encoding="utf-8")
    assert comfy_alive(str(pid_file), str(proc)) is True
    (proc / "1234" / "status").write_text("Name:\tpython\nState:\tZ (zombie)\n", encoding="utf-8")
    assert comfy_alive(str(pid_file), str(proc)) is False
