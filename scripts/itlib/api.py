"""MASSCONTENT worker HTTP contract. The secret arrives in the environment."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

CLAIM_PATH = "/api/workers/runpod/claim"
TERMINATE_PATH = "/api/workers/runpod/terminate"
COMPLETE_PATH = "/api/workers/runpod/complete"
PROGRESS_PATH = "/api/workers/runpod/progress"

HEADER_NAME = "x-pipeline-secret"
FREE_BODY = {"unload_models": True, "free_memory": True}


def pipeline_headers(secret: str) -> dict[str, str]:
    return {HEADER_NAME: secret, "Content-Type": "application/json"}


def api_url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


@dataclass(frozen=True)
class Job:
    id: str
    image_url: str
    audio_url: str
    upload_url: str
    width: int
    height: int


def interpret_claim(status: int, body: str) -> Job | None:
    """Return the job, or None when the server has nothing to run."""
    if status == 204 or body.strip() == "":
        return None
    payload = json.loads(body)
    if payload is None:
        return None
    if isinstance(payload, dict) and "job" in payload and payload["job"] is None and not _has_job_fields(payload):
        return None
    if payload == {}:
        return None
    if not isinstance(payload, dict):
        raise ValueError("claim response is not an object")
    if not _has_job_fields(payload):
        return None
    return _job_from_mapping(payload)


def _has_job_fields(payload: dict) -> bool:
    keys = ("imageUrl", "image_url", "audioUrl", "audio_url", "uploadUrl", "outputUrl", "putUrl")
    return any(payload.get(key) for key in keys)


def _first(payload: dict, *keys: str) -> str:
    for key in keys:
        value = payload.get(key)
        if value:
            return str(value)
    raise KeyError(keys[0])


def _job_from_mapping(payload: dict) -> Job:
    width = int(payload.get("width", 720))
    height = int(payload.get("height", 1280))
    job_id = payload.get("id", payload.get("jobId"))
    if not job_id:
        raise ValueError("claim is missing an id")
    return Job(
        id=str(job_id),
        image_url=_first(payload, "imageUrl", "image_url"),
        audio_url=_first(payload, "audioUrl", "audio_url"),
        upload_url=_first(payload, "uploadUrl", "outputUrl", "putUrl"),
        width=width,
        height=height,
    )


class ApiClient:
    def __init__(self, base_url: str, secret: str, opener=None, timeout: float = 60):
        self.base_url = base_url
        self.secret = secret
        self.timeout = timeout
        self._opener = opener

    def post_json(self, path: str, payload: dict) -> tuple[int, str]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            api_url(self.base_url, path),
            data=data,
            headers=pipeline_headers(self.secret),
            method="POST",
        )
        try:
            with self._open(request) as response:
                raw = response.read().decode("utf-8", errors="replace")
                return response.status, raw
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            return exc.code, raw

    def _open(self, request):
        if self._opener is not None:
            return self._opener(request, timeout=self.timeout)
        return urllib.request.urlopen(request, timeout=self.timeout)

    def claim(self, machine_id: str, free_memory_bytes: int, free_vram_bytes: int | None = None):
        payload: dict = {"machineId": machine_id, "freeMemoryBytes": free_memory_bytes}
        if free_vram_bytes is not None:
            payload["freeVramBytes"] = free_vram_bytes
        return self.post_json(CLAIM_PATH, payload)

    def terminate(self, machine_id: str) -> tuple[int, str]:
        return self.post_json(TERMINATE_PATH, {"machineId": machine_id})

    def complete(self, payload: dict) -> tuple[int, str]:
        return self.post_json(COMPLETE_PATH, payload)

    def progress(self, payload: dict) -> tuple[int, str]:
        return self.post_json(PROGRESS_PATH, payload)
