"""PUT the MP4 on the presigned URL with curl, and decide which failures retry.

Network errors, 408, 429 and any 5xx are retried, at most four times and
inside 960 seconds. Any other 4xx is a hard refusal and is not retried.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

from itlib.timeouts import UPLOAD_ATTEMPTS, UPLOAD_BACKOFF_SECONDS, UPLOAD_BUDGET_SECONDS


@dataclass(frozen=True)
class CurlOutcome:
    returncode: int
    http_status: int | None
    stderr: str = ""


class UploadError(Exception):
    """The PUT did not land. ``fatal`` means the server refused the object."""

    def __init__(self, message: str, *, fatal: bool, outcome: CurlOutcome | None = None):
        super().__init__(message)
        self.fatal = fatal
        self.outcome = outcome


def build_curl_put(url: str, path: str, max_time: int) -> list[str]:
    return [
        "curl",
        "--silent",
        "--show-error",
        "--globoff",
        "--http1.1",
        "-X",
        "PUT",
        "-T",
        path,
        "--retry",
        "0",
        "--max-time",
        str(max(1, int(max_time))),
        "--output",
        os.devnull,
        "-w",
        "%{http_code}",
        url,
    ]


def build_curl_get(url: str, dest: str, max_time: int) -> list[str]:
    return [
        "curl",
        "--silent",
        "--show-error",
        "--globoff",
        "--fail",
        "--location",
        "--retry",
        "0",
        "--max-time",
        str(max(1, int(max_time))),
        "--output",
        dest,
        url,
    ]


def outcome_from_curl(returncode: int, stdout: str, stderr: str = "") -> CurlOutcome:
    text = stdout.strip().splitlines()
    status: int | None = None
    if text and text[-1].isdigit():
        value = int(text[-1])
        status = None if value == 0 else value
    return CurlOutcome(returncode=returncode, http_status=status, stderr=stderr)


def classify_upload(outcome: CurlOutcome) -> str:
    """Return ``ok``, ``retry`` or ``fatal``."""
    status = outcome.http_status
    if outcome.returncode == 0 and status is not None and 200 <= status < 300:
        return "ok"
    if status is None:
        return "retry"
    if status in (408, 429) or 500 <= status <= 599:
        return "retry"
    if 400 <= status <= 499:
        return "fatal"
    return "retry"


def upload_put(
    url: str,
    path: str,
    *,
    runner=None,
    sleep=None,
    clock=None,
    attempts: int = UPLOAD_ATTEMPTS,
    budget: float = UPLOAD_BUDGET_SECONDS,
    backoff: tuple[int, ...] = UPLOAD_BACKOFF_SECONDS,
) -> None:
    import time

    if runner is None:
        runner = default_runner
    if sleep is None:
        sleep = time.sleep
    if clock is None:
        clock = time.monotonic

    started = clock()
    last: CurlOutcome | None = None
    for attempt in range(1, attempts + 1):
        elapsed = clock() - started
        if elapsed >= budget:
            break
        remaining = budget - elapsed
        outcome = runner(url, path, max(1, int(remaining)))
        last = outcome
        decision = classify_upload(outcome)
        if decision == "ok":
            return
        if decision == "fatal":
            raise UploadError(
                f"upload refused: http {outcome.http_status}",
                fatal=True,
                outcome=outcome,
            )
        if attempt == attempts:
            break
        elapsed = clock() - started
        remaining = budget - elapsed
        if remaining <= 0:
            break
        delay = backoff[attempt - 1] if attempt - 1 < len(backoff) else backoff[-1]
        sleep(min(delay, remaining))
    status = last.http_status if last else None
    if status is None:
        detail = "network"
    else:
        detail = f"http {status}"
    raise UploadError(f"upload failed after retries: {detail}", fatal=False, outcome=last)


def default_runner(url: str, path: str, max_time: int) -> CurlOutcome:
    command = build_curl_put(url, path, max_time)
    completed = subprocess.run(command, capture_output=True, text=True)
    return outcome_from_curl(completed.returncode, completed.stdout, completed.stderr)
