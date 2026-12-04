"""Submit one InfiniteTalk Single job to the local ComfyUI and write an MP4.

Stdout is the contract the worker tails:

    gen PROGRESSION images=<done>/<total>
    gen DONE in <seconds>s -> <path>

A card under the physical floor is refused before any prompt is queued.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from itlib.comfy import (
    ComfyError,
    InterpolationCrash,
    apply_event,
    assert_loopback,
    download_view,
    failure_from_history,
    fetch_history,
    find_video,
    history_finished,
    open_websocket,
    queue_prompt,
    read_frame,
    send_frame,
)
from itlib.gpu import GpuInfo, GpuProbeError, probe_gpu
from itlib.graph import RIFE_NODE, build_workflow
from itlib.memory import (
    admits_vram,
    attention_mode,
    block_swap_for_vram,
    parse_compute_capability,
    rife_enabled,
    should_retry_without_rife,
)
from itlib.progress import format_done, format_progress, rife_node_failed
from itlib.timeouts import MEMORY_REFUSE_SECONDS, PROGRESS_LOG_SECONDS
from itlib.windows import align_frame_count, ffmpeg_pad_command, ffprobe_duration_command, pad_duration_seconds

REFUSE_EXIT = 42


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--job-id", default="job")
    parser.add_argument("--vram-bytes", type=int)
    parser.add_argument("--free-vram-bytes", type=int)
    parser.add_argument("--compute-capability")
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--comfy-dir", default="/workspace/ComfyUI")
    return parser.parse_args(argv)


def resolve_gpu(args: argparse.Namespace) -> GpuInfo:
    if (
        args.vram_bytes is not None
        and args.free_vram_bytes is not None
        and args.compute_capability
    ):
        major, minor = parse_compute_capability(args.compute_capability)
        return GpuInfo(args.vram_bytes, args.free_vram_bytes, major, minor)
    return probe_gpu(timeout=MEMORY_REFUSE_SECONDS)


def plan_generation(audio_seconds: float, gpu: GpuInfo, width: int, height: int):
    """Decide frames, attention, block swap and whether RIFE is allowed."""
    if not admits_vram(gpu.total_bytes):
        raise MemoryError("memory below physical floor")
    frames = align_frame_count(audio_seconds)
    return {
        "frames": frames,
        "pad_seconds": pad_duration_seconds(frames),
        "attention": attention_mode(gpu.major, gpu.minor),
        "block_swap": block_swap_for_vram(gpu.total_bytes),
        "use_rife": rife_enabled(gpu.free_bytes, frames, width, height),
    }


def _default_command(argv: list[str]) -> str:
    completed = subprocess.run(argv, check=True, capture_output=True, text=True)
    return completed.stdout


def _print_progress(state: dict, stop: threading.Event) -> None:
    while not stop.is_set():
        print(format_progress(int(state["done"]), int(state["total"])), flush=True)
        if stop.wait(PROGRESS_LOG_SECONDS):
            return


def _watch(base: str, prompt_id: str, client_id: str, num_frames: int, state: dict, opener, sleep) -> dict:
    sock = None
    try:
        sock = open_websocket(base, client_id)
        sock.settimeout(5)
    except Exception:
        sock = None
    while True:
        if sock is not None:
            try:
                opcode, payload = read_frame(sock)
            except TimeoutError:
                opcode = None
                payload = b""
            except OSError:
                try:
                    sock.close()
                except OSError:
                    pass
                sock = None
                opcode = None
                payload = b""
            else:
                if opcode == 0x9:
                    send_frame(sock, 0xA, payload)
                    opcode = None
                elif opcode == 0x8:
                    sock.close()
                    sock = None
                    opcode = None
                elif opcode == 0x1 and payload:
                    try:
                        event = json.loads(payload.decode("utf-8"))
                    except json.JSONDecodeError:
                        event = None
                    if isinstance(event, dict):
                        apply_event(event, state, num_frames)
                        if event.get("type") == "execution_error":
                            data = event.get("data") or {}
                            node_type = data.get("node_type")
                            node_id = data.get("node_id")
                            failed = rife_node_failed(
                                node_type,
                                None if node_id is None else str(node_id),
                                RIFE_NODE,
                            )
                            if failed or state.get("rife_started"):
                                raise InterpolationCrash("interpolation failed")
                            raise ComfyError(
                                f"execution error in {node_type} (node {node_id}): "
                                f"{data.get('exception_type')}: {str(data.get('exception_message'))[:500]}"
                            )
        entry = fetch_history(base, prompt_id, opener=opener)
        if entry and history_finished(entry):
            failure = failure_from_history(entry, bool(state.get("rife_started")))
            if failure:
                raise failure
            state["done"] = num_frames
            return entry
        sleep(2)


def _stage(source: Path, folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    shutil.copyfile(source, dest)
    return dest


def run(args: argparse.Namespace, command=None, opener=None, sleep=None) -> int:
    command = _default_command if command is None else command
    sleep = time.sleep if sleep is None else sleep
    base = assert_loopback(args.comfy_url)
    try:
        gpu = resolve_gpu(args)
    except GpuProbeError:
        print("gen REFUSED memory below physical floor", flush=True)
        return REFUSE_EXIT
    if not admits_vram(gpu.total_bytes):
        print("gen REFUSED memory below physical floor", flush=True)
        return REFUSE_EXIT

    audio_seconds = float(command(ffprobe_duration_command(args.audio)).strip())
    plan = plan_generation(audio_seconds, gpu, args.width, args.height)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    padded = output.with_suffix(".wav")
    command(ffmpeg_pad_command(args.audio, str(padded), plan["pad_seconds"]))

    comfy_input = Path(args.comfy_dir) / "input"
    image_name = f"{_safe(args.job_id)}{Path(args.image).suffix.lower() or '.png'}"
    audio_name = f"{_safe(args.job_id)}.wav"
    staged = [
        _stage(Path(args.image), comfy_input, image_name),
        _stage(padded, comfy_input, audio_name),
    ]
    state = {"done": 0, "total": plan["frames"], "rife_started": False}
    stop = threading.Event()
    printer = threading.Thread(target=_print_progress, args=(state, stop), daemon=True)
    printer.start()
    started = time.monotonic()
    plans = [True, False] if plan["use_rife"] else [False]
    try:
        entry = None
        for index, with_rife in enumerate(plans):
            state["rife_started"] = False
            workflow = build_workflow(
                image_name=image_name,
                audio_name=audio_name,
                num_frames=plan["frames"],
                width=args.width,
                height=args.height,
                attention=plan["attention"],
                block_swap=plan["block_swap"],
                use_rife=with_rife,
                seed=args.seed,
                filename_prefix=f"infinitetalk_{_safe(args.job_id)}",
            )
            client_id = str(uuid.uuid4())
            try:
                prompt_id = queue_prompt(base, workflow, client_id, opener=opener)
                entry = _watch(base, prompt_id, client_id, plan["frames"], state, opener, sleep)
                break
            except InterpolationCrash:
                if not should_retry_without_rife(with_rife, True) or index == len(plans) - 1:
                    raise
                print("gen RIFE failed, retrying without interpolation", flush=True)
        if entry is None:
            raise ComfyError("generation produced no history")
        video = find_video(entry)
        download_view(base, video, output, opener=opener)
        state["done"] = plan["frames"]
        stop.set()
        printer.join(timeout=1)
        print(format_progress(plan["frames"], plan["frames"]), flush=True)
        print(format_done(time.monotonic() - started, str(output)), flush=True)
        return 0
    finally:
        stop.set()
        printer.join(timeout=1)
        for path in staged:
            path.unlink(missing_ok=True)


def _safe(job_id: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in job_id)
    return cleaned[:80] or "job"


def main(argv: list[str]) -> int:
    try:
        return run(parse_args(argv))
    except MemoryError:
        print("gen REFUSED memory below physical floor", flush=True)
        return REFUSE_EXIT
    except Exception as exc:
        print(f"gen ERROR {exc.__class__.__name__}: {str(exc)[:1000]}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
