import json
import threading

import pytest

from itlib.api import (
    FREE_BODY,
    HEADER_NAME,
    Job,
    api_url,
    interpret_claim,
    pipeline_headers,
)
from itlib.timeouts import HEARTBEAT_SECONDS, IDLE_EXIT_SECONDS, JOB_KILL_SECONDS, POLL_EMPTY_SECONDS
from itlib.upload import UploadError
from worker import WorkerConfig, execute_job, load_config, progress_loop, run_loop, run_one


def _config(**overrides) -> WorkerConfig:
    payload = dict(
        base_url="https://masscontent.example",
        secret="test-secret",
        machine_id="pod-1",
        idle_exit_seconds=30,
        heartbeat_seconds=45,
        poll_empty_seconds=10,
        workspace=__import__("pathlib").Path("/tmp/infinitetalk-test"),
    )
    payload.update(overrides)
    return WorkerConfig(**payload)


def test_defaults_and_machine_id(monkeypatch):
    for name in (
        "IDLE_EXIT_SECONDS",
        "HEARTBEAT_SECONDS",
        "POLL_EMPTY_SECONDS",
        "NOVITA_WORKER_NAME",
        "WORKSPACE_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MASSCONTENT_BASE_URL", "https://masscontent.example")
    monkeypatch.setenv("WORKER_SECRET", "s")
    monkeypatch.setenv("RUNPOD_POD_ID", "pod-9")
    config = load_config()
    assert config.machine_id == "pod-9"
    assert config.idle_exit_seconds == IDLE_EXIT_SECONDS == 600
    assert config.heartbeat_seconds == HEARTBEAT_SECONDS == 45
    assert config.poll_empty_seconds == POLL_EMPTY_SECONDS == 10
    assert JOB_KILL_SECONDS > 5400

    monkeypatch.delenv("RUNPOD_POD_ID")
    monkeypatch.setenv("NOVITA_WORKER_NAME", "novita-a")
    assert load_config().machine_id == "novita-a"


def test_secret_header_and_claim_shapes():
    assert pipeline_headers("sek")[HEADER_NAME] == "sek"
    assert api_url("https://host/", "/api/workers/runpod/claim") == "https://host/api/workers/runpod/claim"
    assert FREE_BODY == {"unload_models": True, "free_memory": True}
    assert interpret_claim(204, "") is None
    assert interpret_claim(200, "") is None
    assert interpret_claim(200, "null") is None
    assert interpret_claim(200, "{}") is None
    assert interpret_claim(200, '{"job": null}') is None
    job = interpret_claim(
        200,
        json.dumps(
            {
                "id": "job-1",
                "imageUrl": "https://signed/image",
                "audioUrl": "https://signed/audio",
                "uploadUrl": "https://signed/put",
            }
        ),
    )
    assert job == Job("job-1", "https://signed/image", "https://signed/audio", "https://signed/put", 720, 1280)


def test_empty_claims_then_idle_terminate():
    clock_box = [0]
    calls = []

    class Client:
        def claim(self, machine_id, free_memory, free_vram):
            calls.append(("claim", machine_id, free_memory, free_vram))
            return 204, ""

        def terminate(self, machine_id):
            calls.append(("terminate", machine_id))
            return 200, ""

    def sleep(seconds):
        clock_box[0] += seconds

    run_loop(_config(), Client(), lambda: (1234, None), lambda job: None, sleep, lambda: clock_box[0])
    claims = [item for item in calls if item[0] == "claim"]
    assert len(claims) == 3
    assert claims[0][1:] == ("pod-1", 1234, None)
    assert calls[-1] == ("terminate", "pod-1")


def test_a_job_resets_the_idle_clock():
    clock_box = [0]
    executed = []
    remaining = {"n": 1}

    class Client:
        def claim(self, machine_id, free_memory, free_vram):
            if remaining["n"]:
                remaining["n"] = 0
                body = json.dumps(
                    {
                        "id": "job-7",
                        "imageUrl": "https://signed/image.png",
                        "audioUrl": "https://signed/audio.wav",
                        "uploadUrl": "https://signed/put",
                        "width": 720,
                        "height": 1280,
                    }
                )
                return 200, body
            return 204, ""

        def terminate(self, machine_id):
            executed.append("terminate")
            return 200, ""

    def execute(job):
        executed.append(job.id)
        clock_box[0] += 5

    def sleep(seconds):
        clock_box[0] += seconds

    run_loop(_config(idle_exit_seconds=30), Client(), lambda: (10, 20), execute, sleep, lambda: clock_box[0])
    assert executed[0] == "job-7"
    assert executed[-1] == "terminate"


def test_free_runs_after_success_and_failure():
    job = Job("j", "https://i", "https://a", "https://u", 720, 1280)
    freed = []

    run_one(job, lambda _job: None, lambda: freed.append("ok"))

    def explode(_job):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        run_one(job, explode, lambda: freed.append("fail"))
    assert freed == ["ok", "fail"]


def test_failed_generate_does_not_upload_but_completes(tmp_path):
    uploads = []
    completes = []

    class Client:
        def complete(self, payload):
            completes.append(payload)

        def progress(self, payload):
            raise AssertionError(payload)

    job = Job("job/1", "https://cdn/img.png", "https://cdn/au.wav", "https://cdn/put", 720, 1280)

    def download(url, dest):
        dest.write_bytes(b"bytes")

    def run_generate(job, image, audio, output, log_path):
        log_path.write_text("gen ERROR boom\n", encoding="utf-8")
        return 1

    execute_job(
        job,
        _config(workspace=tmp_path),
        Client(),
        clock=lambda: 5,
        run_generate=run_generate,
        upload=lambda url, path: uploads.append(url),
        download=download,
        start_progress=lambda stop: None,
    )
    assert uploads == []
    assert completes[0]["error"].startswith("generate exited 1")
    assert "gen ERROR boom" in completes[0]["error"]
    assert completes[0]["id"] == "job/1"
    assert completes[0]["machineId"] == "pod-1"
    assert completes[0]["videoDurationSec"] is None


def test_memory_floor_and_successful_upload(tmp_path):
    completes = []
    uploads = []

    class Client:
        def complete(self, payload):
            completes.append(payload)

    job = Job("abc", "https://cdn/img.png", "https://cdn/au.wav", "https://cdn/put", 720, 1280)
    clock_box = [10]

    def download(url, dest):
        dest.write_bytes(b"bytes")

    def refuse(job, image, audio, output, log_path):
        return 42

    execute_job(
        job,
        _config(workspace=tmp_path),
        Client(),
        clock=lambda: clock_box[0],
        run_generate=refuse,
        upload=lambda url, path: uploads.append(url),
        download=download,
        start_progress=lambda stop: None,
    )
    assert uploads == []
    assert "physical floor" in completes[0]["error"]

    def succeed(job, image, audio, output, log_path):
        clock_box[0] = 12.5
        output.write_bytes(b"mp4")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("gen PROGRESSION images=81/81\ngen DONE in 3s -> out.mp4\n", encoding="utf-8")
        return 0

    def upload(url, path):
        uploads.append((url, path))

    execute_job(
        job,
        _config(workspace=tmp_path),
        Client(),
        clock=lambda: clock_box[0],
        run_generate=succeed,
        upload=upload,
        download=download,
        probe_duration=lambda path: 6.48,
        start_progress=lambda stop: None,
    )
    assert uploads[0][0] == "https://cdn/put"
    assert completes[1]["error"] is None
    assert completes[1]["videoDurationSec"] == 6.48
    assert completes[1]["durationMs"] == 2500


def test_upload_refusal_is_reported():
    completes = []

    class Client:
        def complete(self, payload):
            completes.append(payload)

    job = Job("abc", "https://cdn/img.png", "https://cdn/au.wav", "https://cdn/put", 720, 1280)

    def succeed(job, image, audio, output, log_path):
        output.write_bytes(b"mp4")
        return 0

    def upload(url, path):
        raise UploadError("upload refused: http 403", fatal=True)

    from pathlib import Path

    execute_job(
        job,
        _config(workspace=Path("/tmp/infinitetalk-upload")),
        Client(),
        clock=lambda: 1,
        run_generate=succeed,
        upload=upload,
        download=lambda url, dest: dest.write_bytes(b"x"),
        start_progress=lambda stop: None,
    )
    assert completes[0]["error"] == "upload refused: http 403"
    assert "https://" not in completes[0]["error"]


def test_progress_loop_posts_images_pace_and_fifty_lines():
    text = "\n".join(f"line {index}" for index in range(60)) + "\ngen PROGRESSION images=10/81\n"
    posts = []
    waits = []
    state = {"n": 0}

    def wait(interval):
        waits.append(interval)
        state["n"] += 1
        return state["n"] > 1

    progress_loop(
        stop=threading.Event(),
        interval=45,
        read_log=lambda: text,
        started=0,
        clock=lambda: 5,
        post=posts.append,
        machine_id="pod-1",
        job_id="job-1",
        wait=wait,
    )
    assert waits == [45, 45]
    assert posts[0]["imagesDone"] == 10
    assert posts[0]["imagesTotal"] == 81
    assert posts[0]["pace"] == 2
    assert isinstance(posts[0]["logTail"], str)
    assert len(posts[0]["logTail"].splitlines()) == 50
    assert posts[0]["logTail"].splitlines()[-1] == "gen PROGRESSION images=10/81"
    assert posts[0]["machineId"] == "pod-1"
