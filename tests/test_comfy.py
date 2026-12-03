import socket

from itlib.comfy import (
    ComfyError,
    InterpolationCrash,
    apply_event,
    failure_from_history,
    find_video,
    read_frame,
    send_frame,
)


def test_unmasked_text_frame_round_trip():
    left, right = socket.socketpair()
    try:
        payload = b'{"type":"progress","data":{"value":1,"max":4}}'
        right.sendall(bytes([0x81, len(payload)]) + payload)
        opcode, data = read_frame(left)
        assert opcode == 1
        assert data == payload
    finally:
        left.close()
        right.close()


def test_client_frame_is_masked_and_readable():
    left, right = socket.socketpair()
    try:
        send_frame(left, 0x1, b"ping")
        opcode, data = read_frame(right)
        assert opcode == 1
        assert data == b"ping"
    finally:
        left.close()
        right.close()


def test_history_rife_failure_is_an_interpolation_crash():
    entry = {
        "status": {
            "completed": True,
            "status_str": "error",
            "messages": [["execution_error", {"node_id": "17", "node_type": "RIFE_VFI"}]],
        }
    }
    assert isinstance(failure_from_history(entry, False), InterpolationCrash)


def test_history_sampler_failure_is_not_retried_as_rife():
    entry = {
        "status": {
            "completed": True,
            "status_str": "error",
            "messages": [["execution_error", {"node_id": "15", "node_type": "WanVideoSampler"}]],
        }
    }
    assert isinstance(failure_from_history(entry, False), ComfyError)
    assert isinstance(failure_from_history(entry, True), InterpolationCrash)


def test_find_video_and_progress_event():
    entry = {"outputs": {"18": {"gifs": [{"filename": "clip.mp4", "subfolder": "", "type": "output"}]}}}
    video = find_video(entry)
    assert video.filename == "clip.mp4"
    state = {"done": 0}
    apply_event({"type": "progress", "data": {"node": "15", "value": 2, "max": 4}}, state, 81)
    assert state["done"] == 40
    apply_event({"type": "executing", "data": {"node": "17"}}, state, 81)
    assert state["rife_started"] is True
