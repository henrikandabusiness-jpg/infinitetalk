"""Read RAM and GPU memory without importing torch.

The physical-floor decision has a 10 second budget: the probe is killed if
nvidia-smi does not answer in time, and the job is refused.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

from itlib.memory import parse_compute_capability
from itlib.timeouts import MEMORY_REFUSE_SECONDS


@dataclass(frozen=True)
class GpuInfo:
    total_bytes: int
    free_bytes: int
    major: int
    minor: int


class GpuProbeError(RuntimeError):
    """The card could not be measured inside the refusal budget."""


def read_memavailable(meminfo: str) -> int:
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("MemAvailable is missing from meminfo")


def read_available_ram(path: str = "/proc/meminfo") -> int:
    with open(path, encoding="utf-8") as handle:
        return read_memavailable(handle.read())


def parse_nvidia_smi(text: str) -> GpuInfo:
    """Parse ``memory.total, memory.free, compute_cap`` in MiB and major.minor."""
    line = ""
    for candidate in text.splitlines():
        if candidate.strip():
            line = candidate.strip()
            break
    if not line:
        raise GpuProbeError("nvidia-smi returned no device")
    total, free, capability = [part.strip() for part in line.split(",")]
    major, minor = parse_compute_capability(capability)
    return GpuInfo(
        total_bytes=int(total) * 1024 * 1024,
        free_bytes=int(free) * 1024 * 1024,
        major=major,
        minor=minor,
    )


def probe_gpu(timeout: float = MEMORY_REFUSE_SECONDS, runner=None) -> GpuInfo:
    if runner is None:
        runner = _nvidia_smi
    try:
        text = runner(timeout)
    except subprocess.TimeoutExpired as exc:
        raise GpuProbeError("nvidia-smi exceeded the memory refusal budget") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GpuProbeError("nvidia-smi failed") from exc
    return parse_nvidia_smi(text)


def _nvidia_smi(timeout: float) -> str:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return completed.stdout
