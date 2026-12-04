"""Claim MASSCONTENT jobs, render them, and upload the MP4.

The process exits after ``IDLE_EXIT_SECONDS`` without a job, and asks the
server to terminate the machine. RunPod API keys and AWS identifiers are
not read: the platform name is only ``RUNPOD_POD_ID`` or ``NOVITA_WORKER_NAME``.
"""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

from itlib.api import ApiClient, interpret_claim
from itlib.comfy import free_models
from itlib.gpu import probe_gpu, read_available_ram
from itlib.progress import last_log_lines, pace_images_per_second, parse_progress
from itlib.timeouts import (
    HEARTBEAT_SECONDS,
    IDLE_EXIT_SECONDS,
    JOB_KILL_SECONDS,
    POLL_EMPTY_SECONDS,
)
from itlib.upload import UploadError, build_curl_get, outcome_from_curl, upload_put
from itlib.windows import ffprobe_duration_command

GENERATE = Path(__file__).with_name("generate.py")
REFUSE_EXIT = 42


class ConfigError(RuntimeError):
    pass


class WorkerConfig:
    def __init__(
        self,
        base_url: str,
        secret: str,
        machine_id: str,
        idle_exit_seconds: int,
        heartbeat_seconds: int,
        poll_empty_seconds: int,
        workspace: Path,
        comfy_url: str = "http://127.0.0.1:8188",
    ):
        self.base_url = base_url
        self.secret = secret
        self.machine_id = machine_id
        self.idle_exit_seconds = idle_exit_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.poll_empty_seconds = poll_empty_seconds
        self.workspace = workspace
        self.comfy_url = comfy_url


def load_config(env: dict[str, str] | None = None) -> WorkerConfig:
    source = os.environ if env is None else env
    base = source.get("MASSCONTENT_BASE_URL", "").strip()
    secret = source.get("WORKER_SECRET", "").strip()
    if not base or not secret:
        raise ConfigError("MASSCONTENT_BASE_URL and WORKER_SECRET are required")
    machine = source.get("RUNPOD_POD_ID", "").strip() or source.get("NOVITA_WORKER_NAME", "").strip()
    if not machine:
        raise ConfigError("RUNPOD_POD_ID or NOVITA_WORKER_NAME is required")
    return WorkerConfig(
        base_url=base,
        secret=secret,
        machine_id=machine,
        idle_exit_seconds=int(source.get("IDLE_EXIT_SECONDS", IDLE_EXIT_SECONDS)),
        heartbeat_seconds=int(source.get("HEARTBEAT_SECONDS", HEARTBEAT_SECONDS)),
        poll_empty_seconds=int(source.get("POLL_EMPTY_SECONDS", POLL_EMPTY_SECONDS)),
        workspace=Path(source.get("WORKSPACE_DIR", "/workspace")),
    )


def seed_from_job(job_id: str) -> int:
    digest = hashlib.sha256(job_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def safe_job_id(job_id: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in job_id)
    return cleaned[:80] or "job"


def suffix_from_url(url: str, default: str, allowed: set[str]) -> str:
    suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
    if suffix in allowed:
        return suffix
    return default


def claim_memory(ram_reader=None, gpu_reader=None) -> tuple[int, int | None]:
    ram_reader = read_available_ram if ram_reader is None else ram_reader
    gpu_reader = probe_gpu if gpu_reader is None else gpu_reader
    free_vram = None
    try:
        free_vram = gpu_reader(timeout=5).free_bytes
    except Exception:
        free_vram = None
    return ram_reader(), free_vram


def progress_loop(stop, interval, read_log, started, clock, post, machine_id, job_id, wait=None) -> None:
    """POST progress every ``interval`` seconds until ``stop`` is set.

    ``wait`` defaults to ``stop.wait``, so a finished job does not sit out
    the rest of the heartbeat.
    """
    if wait is None:
        wait = stop.wait
    while not wait(interval):
        text = read_log() or ""
        parsed = parse_progress(text)
        done, total = (0, 0) if parsed is None else parsed
        payload = {
            "machineId": machine_id,
            "id": job_id,
            "imagesDone": done,
            "imagesTotal": total,
            "pace": pace_images_per_second(done, clock() - started),
            # The server validates a string: a list made it answer 400, the
            # heartbeat was never recorded and the watchdog killed the render
            # after 15 min (test of 4 Dec 2026).
            "logTail": "\n".join(last_log_lines(text)),
        }
        try:
            post(payload)
        except Exception:
            continue


def run_generate_subprocess(command: list[str], log_path: Path, timeout: float) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=30)
            raise TimeoutError("generate killed after the job deadline") from None


def download_file(url: str, dest: Path, runner=None, attempts: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if runner is None:
        runner = _curl_get
    last = "network"
    for _ in range(attempts):
        outcome = runner(url, str(dest), 300)
        if outcome.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
            return
        last = "network" if outcome.http_status is None else f"http {outcome.http_status}"
    raise RuntimeError(f"download failed: {last}")


def _curl_get(url: str, dest: str, max_time: int):
    completed = subprocess.run(build_curl_get(url, dest, max_time), capture_output=True, text=True)
    return outcome_from_curl(completed.returncode, completed.stdout, completed.stderr)


def probe_mp4_duration(path: Path) -> float:
    completed = subprocess.run(ffprobe_duration_command(str(path)), capture_output=True, text=True, check=True)
    return float(completed.stdout.strip())


ERROR_TAIL_LINES = 15
ERROR_TAIL_CHARS = 1500


def error_log_tail(log_path: Path) -> str:
    """Last lines of a failed render's log, for the error sent to the server."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    tail = "\n".join(last_log_lines(text, ERROR_TAIL_LINES)).strip()
    if not tail:
        return ""
    return "\n" + tail[-ERROR_TAIL_CHARS:]


def execute_job(
    job,
    config: WorkerConfig,
    client: ApiClient,
    *,
    clock=None,
    run_generate=None,
    upload=None,
    download=None,
    probe_duration=None,
    start_progress=None,
) -> None:
    """Render one job and POST complete. The caller frees ComfyUI afterwards."""
    clock = time.monotonic if clock is None else clock
    upload = upload_put if upload is None else upload
    download = download_file if download is None else download
    probe_duration = probe_mp4_duration if probe_duration is None else probe_duration
    started = clock()
    work = config.workspace / "jobs" / safe_job_id(job.id)
    log_path = config.workspace / "logs" / f"job-{safe_job_id(job.id)}.log"
    output = work / "output.mp4"
    error = None
    video_duration = None
    stop = threading.Event()
    thread = None
    if start_progress is None:
        thread = threading.Thread(
            target=progress_loop,
            kwargs={
                "stop": stop,
                "interval": config.heartbeat_seconds,
                "read_log": lambda: log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else "",
                "started": started,
                "clock": clock,
                "post": client.progress,
                "machine_id": config.machine_id,
                "job_id": job.id,
            },
            daemon=True,
        )
        thread.start()
    else:
        start_progress(stop)
    try:
        work.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        image = work / ("image" + suffix_from_url(job.image_url, ".png", {".png", ".jpg", ".jpeg", ".webp"}))
        audio = work / ("audio" + suffix_from_url(job.audio_url, ".wav", {".wav", ".mp3", ".flac", ".m4a", ".ogg"}))
        download(job.image_url, image)
        download(job.audio_url, audio)
        if run_generate is None:
            command = [
                sys.executable,
                str(GENERATE),
                "--image",
                str(image),
                "--audio",
                str(audio),
                "--output",
                str(output),
                "--width",
                str(job.width),
                "--height",
                str(job.height),
                "--seed",
                str(seed_from_job(job.id)),
                "--job-id",
                safe_job_id(job.id),
                "--comfy-url",
                config.comfy_url,
                "--comfy-dir",
                str(config.workspace / "ComfyUI"),
            ]
            code = run_generate_subprocess(command, log_path, JOB_KILL_SECONDS)
        else:
            code = run_generate(job, image, audio, output, log_path)
        if code == REFUSE_EXIT:
            raise RuntimeError("refused: memory below physical floor")
        if code != 0:
            # The machine stops soon after: the log tail is the only trace the server keeps.
            raise RuntimeError(f"generate exited {code}" + error_log_tail(log_path))
        upload(job.upload_url, str(output))
        try:
            video_duration = probe_duration(output)
        except Exception:
            video_duration = None
    except UploadError as exc:
        error = str(exc)
    except Exception as exc:
        error = str(exc)
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=2)
    elapsed_ms = int(max(0.0, clock() - started) * 1000)
    client.complete(
        {
            "machineId": config.machine_id,
            "id": job.id,
            "durationMs": elapsed_ms,
            "videoDurationSec": video_duration,
            "error": error,
        }
    )


def run_one(job, execute, free) -> None:
    try:
        execute(job)
    finally:
        try:
            free()
        except Exception:
            print("comfy free failed", flush=True)


def run_loop(config: WorkerConfig, client, memory, execute, sleep, clock) -> int:
    last_work = clock()
    while True:
        if clock() - last_work >= config.idle_exit_seconds:
            client.terminate(config.machine_id)
            return 0
        try:
            free_ram, free_vram = memory()
            status, body = client.claim(config.machine_id, free_ram, free_vram)
            job = interpret_claim(status, body)
        except Exception:
            sleep(config.poll_empty_seconds)
            continue
        if job is None:
            sleep(config.poll_empty_seconds)
            continue
        try:
            execute(job)
        except Exception:
            print("job failed before complete", flush=True)
        last_work = clock()


def main() -> int:
    config = load_config()
    client = ApiClient(config.base_url, config.secret)
    print(f"worker {config.machine_id} polling {config.base_url}", flush=True)

    def execute(job):
        execute_job(job, config, client)

    def free():
        free_models(config.comfy_url)

    def once(job):
        run_one(job, execute, free)

    return run_loop(
        config,
        client,
        claim_memory,
        once,
        time.sleep,
        time.monotonic,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
