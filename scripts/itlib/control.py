"""Boot helpers: wait until ComfyUI answers, or ask MASSCONTENT to stop the machine."""

from __future__ import annotations

import os
import sys
import time
import urllib.error
import urllib.request

from itlib.timeouts import COMFY_WAIT_SECONDS


def machine_id_from_env(env: dict[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    runpod = source.get("RUNPOD_POD_ID", "").strip()
    if runpod:
        return runpod
    novita = source.get("NOVITA_WORKER_NAME", "").strip()
    if novita:
        return novita
    return "unknown"


def terminate_from_env() -> None:
    from itlib.api import ApiClient

    base = os.environ.get("MASSCONTENT_BASE_URL", "").strip()
    secret = os.environ.get("WORKER_SECRET", "").strip()
    if not base or not secret:
        raise RuntimeError("MASSCONTENT_BASE_URL and WORKER_SECRET are required")
    client = ApiClient(base, secret, timeout=30)
    status, _body = client.terminate(machine_id_from_env())
    if status >= 400:
        raise RuntimeError(f"terminate returned http {status}")


def _default_fetch(url: str, timeout: float) -> bool:
    request = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


DEFAULT_PID_FILE = os.path.join(os.environ.get("WORKSPACE_DIR", "/workspace"), "logs", "comfyui.pid")


def comfy_alive(pid_file: str = DEFAULT_PID_FILE, proc_root: str = "/proc") -> bool:
    """False only when the ComfyUI process recorded by setup-prod.sh is gone (or a zombie).

    No pid file means ComfyUI was already listening before setup ran: keep waiting.
    """
    try:
        with open(pid_file, encoding="utf-8") as handle:
            pid = int(handle.read().strip())
    except (OSError, ValueError):
        return True
    try:
        with open(os.path.join(proc_root, str(pid), "status"), encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("State:"):
                    return line.split()[1] not in {"Z", "X"}
    except OSError:
        return False
    return True


def wait_comfy(
    host: str = "127.0.0.1",
    port: int = 8188,
    timeout: float = COMFY_WAIT_SECONDS,
    sleep=None,
    clock=None,
    fetch=None,
    alive=None,
) -> bool:
    """Poll ``/system_stats`` until ComfyUI answers or the deadline passes.

    Gives up at once when the ComfyUI process has exited: a crash at import
    must not keep a paid GPU waiting for the whole deadline.
    """
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("ComfyUI is only contacted on loopback")
    sleep = time.sleep if sleep is None else sleep
    clock = time.monotonic if clock is None else clock
    fetch = _default_fetch if fetch is None else fetch
    alive = comfy_alive if alive is None else alive
    deadline = clock() + timeout
    last_log = clock()
    url = f"http://{host}:{port}/system_stats"
    while True:
        if fetch(url, timeout=5):
            return True
        if not alive():
            print("ComfyUI exited before answering; see comfyui.log", flush=True)
            return False
        now = clock()
        if now >= deadline:
            return False
        if now - last_log >= 30:
            print(f"waiting for ComfyUI on {host}:{port}", flush=True)
            last_log = now
        sleep(min(2, max(0.0, deadline - now)))


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 2
    command = argv[1]
    if command == "terminate":
        try:
            terminate_from_env()
        except Exception as exc:
            print(f"terminate failed: {exc.__class__.__name__}", file=sys.stderr)
            return 1
        return 0
    if command == "wait-comfy":
        return 0 if wait_comfy() else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
