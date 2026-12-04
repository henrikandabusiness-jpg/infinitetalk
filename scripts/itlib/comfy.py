"""Talk to the local ComfyUI server. It is never addressed on a public interface."""

from __future__ import annotations

import base64
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from itlib.api import FREE_BODY
from itlib.graph import RIFE_NODE, SAMPLER_NODE
from itlib.progress import estimate_images, rife_node_failed

LOOPBACK = {"127.0.0.1", "localhost"}


# ComfyUI's own words, cut short: they end up in the job error the server keeps.
DETAIL_CHARS = 800


class ComfyError(RuntimeError):
    pass


class InterpolationCrash(ComfyError):
    """The engine died while RIFE was running. The job can be replayed without it."""


@dataclass(frozen=True)
class VideoRef:
    filename: str
    subfolder: str
    type_name: str


def assert_loopback(base_url: str) -> str:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    if host not in LOOPBACK:
        raise ComfyError("ComfyUI must stay on 127.0.0.1")
    return base_url.rstrip("/")


def read_frame(sock: socket.socket) -> tuple[int, bytes]:
    """Read one server websocket frame. Server frames are not masked."""
    header = _read_exact(sock, 2)
    opcode = header[0] & 0x0F
    masked = (header[1] & 0x80) != 0
    length = header[1] & 0x7F
    if length == 126:
        length = int.from_bytes(_read_exact(sock, 2), "big")
    elif length == 127:
        length = int.from_bytes(_read_exact(sock, 8), "big")
    mask = _read_exact(sock, 4) if masked else b""
    payload = _read_exact(sock, length) if length else b""
    if masked:
        payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return opcode, payload


def send_frame(sock: socket.socket, opcode: int, payload: bytes = b"") -> None:
    mask = os.urandom(4)
    masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    header = bytearray([0x80 | opcode])
    size = len(payload)
    if size < 126:
        header.append(0x80 | size)
    elif size < 65536:
        header.append(0x80 | 126)
        header += size.to_bytes(2, "big")
    else:
        header.append(0x80 | 127)
        header += size.to_bytes(8, "big")
    sock.sendall(bytes(header) + mask + masked)


def _read_exact(sock: socket.socket, size: int) -> bytes:
    buf = b""
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise ConnectionError("socket closed")
        buf += chunk
    return buf


def queue_prompt(base_url: str, workflow: dict, client_id: str, opener=None) -> str:
    base = assert_loopback(base_url)
    body = json.dumps({"prompt": workflow, "client_id": client_id}).encode("utf-8")
    request = urllib.request.Request(
        base + "/prompt",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _open(opener, request, 60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        raise ComfyError(f"prompt rejected: http {exc.code} {detail[:DETAIL_CHARS]}".rstrip()) from exc
    if payload.get("error") or payload.get("node_errors"):
        detail = json.dumps({"error": payload.get("error"), "node_errors": payload.get("node_errors")})
        raise ComfyError(f"prompt rejected by ComfyUI {detail[:DETAIL_CHARS]}")
    prompt_id = payload.get("prompt_id")
    if not prompt_id:
        raise ComfyError("ComfyUI did not return a prompt id")
    return str(prompt_id)


def fetch_history(base_url: str, prompt_id: str, opener=None) -> dict | None:
    base = assert_loopback(base_url)
    request = urllib.request.Request(base + "/history/" + urllib.parse.quote(prompt_id))
    try:
        with _open(opener, request, 30) as response:
            payload = json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise ComfyError(f"history failed: http {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    if not isinstance(payload, dict):
        return None
    entry = payload.get(prompt_id)
    if isinstance(entry, dict):
        return entry
    return None


def history_finished(entry: dict) -> bool:
    status = entry.get("status") or {}
    return bool(status.get("completed"))


def history_error_node(entry: dict) -> tuple[str | None, str | None]:
    messages = (entry.get("status") or {}).get("messages") or []
    for item in messages:
        if isinstance(item, (list, tuple)) and item and item[0] == "execution_error":
            info = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
            return info.get("node_id"), info.get("node_type")
    return None, None


def find_video(entry: dict) -> VideoRef:
    outputs = entry.get("outputs") or {}
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        for key in ("gifs", "videos", "images"):
            for item in node_output.get(key) or []:
                name = str(item.get("filename") or "")
                if name.lower().endswith((".mp4", ".webm", ".mkv")):
                    return VideoRef(
                        filename=name,
                        subfolder=str(item.get("subfolder") or ""),
                        type_name=str(item.get("type") or "output"),
                    )
    raise ComfyError("ComfyUI finished without a video")


def download_view(base_url: str, video: VideoRef, dest, opener=None) -> None:
    base = assert_loopback(base_url)
    query = urllib.parse.urlencode(
        {"filename": video.filename, "subfolder": video.subfolder, "type": video.type_name}
    )
    request = urllib.request.Request(base + "/view?" + query)
    with _open(opener, request, 120) as response:
        dest.write_bytes(response.read())


def free_models(base_url: str = "http://127.0.0.1:8188", opener=None) -> None:
    base = assert_loopback(base_url)
    body = json.dumps(FREE_BODY).encode("utf-8")
    request = urllib.request.Request(
        base + "/free",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _open(opener, request, 60) as response:
        response.read()


def _open(opener, request, timeout: float):
    if opener is not None:
        return opener(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def open_websocket(base_url: str, client_id: str, timeout: float = 10) -> socket.socket:
    parsed = urllib.parse.urlparse(assert_loopback(base_url))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8188
    sock = socket.create_connection((host, port), timeout=timeout)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    path = "/ws?" + urllib.parse.urlencode({"clientId": client_id})
    request = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "\r\n"
    )
    sock.sendall(request.encode("ascii"))
    buffered = b""
    while b"\r\n\r\n" not in buffered:
        chunk = sock.recv(4096)
        if not chunk:
            sock.close()
            raise ConnectionError("websocket handshake failed")
        buffered += chunk
    head, _rest = buffered.split(b"\r\n\r\n", 1)
    if b" 101 " not in head.split(b"\r\n", 1)[0]:
        sock.close()
        raise ConnectionError("websocket upgrade refused")
    return sock


def apply_event(event: dict, state: dict, num_frames: int) -> None:
    """Update the progress state from one ComfyUI websocket message."""
    kind = event.get("type")
    data = event.get("data") or {}
    if kind == "progress" and str(data.get("node")) == SAMPLER_NODE:
        state["done"] = estimate_images(
            int(data.get("value") or 0),
            int(data.get("max") or 0),
            num_frames,
            int(state.get("done") or 0),
        )
    elif kind == "executing" and str(data.get("node")) == RIFE_NODE:
        state["rife_started"] = True
    elif kind == "execution_error":
        node_id = data.get("node_id")
        node_type = data.get("node_type")
        state["error_node_id"] = node_id
        state["error_node_type"] = node_type
        if rife_node_failed(node_type, None if node_id is None else str(node_id), RIFE_NODE):
            state["rife_started"] = True
    elif kind == "executed" and str(data.get("node")) == SAMPLER_NODE:
        state["done"] = num_frames


def failure_from_history(entry: dict, rife_started: bool) -> Exception | None:
    if not history_finished(entry):
        return None
    status = entry.get("status") or {}
    if status.get("status_str") == "success":
        return None
    node_id, node_type = history_error_node(entry)
    failed_rife = rife_node_failed(node_type, None if node_id is None else str(node_id), RIFE_NODE)
    if failed_rife or rife_started:
        return InterpolationCrash("interpolation failed")
    message = ""
    for item in (status.get("messages") or []):
        if isinstance(item, (list, tuple)) and len(item) > 1 and item[0] == "execution_error" and isinstance(item[1], dict):
            message = f": {item[1].get('exception_type')}: {str(item[1].get('exception_message'))[:500]}"
            break
    return ComfyError(f"comfy failed in node {node_type or node_id or 'unknown'}{message}")
