import pytest

from itlib.timeouts import UPLOAD_ATTEMPTS, UPLOAD_BACKOFF_SECONDS, UPLOAD_BUDGET_SECONDS
from itlib.upload import (
    CurlOutcome,
    UploadError,
    build_curl_put,
    classify_upload,
    outcome_from_curl,
    upload_put,
)


def test_curl_put_is_a_single_raw_transfer():
    command = build_curl_put("https://bucket.example/object?X-Amz-Signature=abc", "/tmp/out.mp4", 30)
    assert command[0] == "curl"
    assert command[command.index("-X") + 1] == "PUT"
    assert command[command.index("-T") + 1] == "/tmp/out.mp4"
    assert "--retry" in command
    assert command[command.index("--retry") + 1] == "0"
    assert command[-1].startswith("https://bucket.example/")
    assert "Content-Type" not in command


def test_curl_status_parser_treats_000_as_no_response():
    assert outcome_from_curl(28, "000").http_status is None
    assert outcome_from_curl(0, "200").http_status == 200
    assert outcome_from_curl(0, "403").http_status == 403


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504, 599])
def test_retryable_statuses(status):
    assert classify_upload(CurlOutcome(0, status)) == "retry"


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_hard_refusals(status):
    assert classify_upload(CurlOutcome(0, status)) == "fatal"


def test_network_failure_is_retried_and_success_stops():
    calls = []

    def runner(url, path, max_time):
        calls.append(max_time)
        if len(calls) == 1:
            return CurlOutcome(28, None, "timeout")
        return CurlOutcome(0, 200)

    slept = []
    upload_put("https://example/put", "clip.mp4", runner=runner, sleep=slept.append, clock=lambda: 0)
    assert len(calls) == 2
    assert slept == [UPLOAD_BACKOFF_SECONDS[0]]


@pytest.mark.parametrize("status", [408, 429, 503])
def test_http_retry_then_success(status):
    seen = []

    def runner(url, path, max_time):
        seen.append(status)
        if len(seen) == 1:
            return CurlOutcome(0, status)
        return CurlOutcome(0, 200)

    upload_put("https://example/put", "clip.mp4", runner=runner, sleep=lambda _s: None, clock=lambda: 0)
    assert seen == [status, status]


@pytest.mark.parametrize("status", [400, 403])
def test_hard_refusal_does_not_retry(status):
    calls = []

    def runner(url, path, max_time):
        calls.append(status)
        return CurlOutcome(0, status)

    def boom(_seconds):
        raise AssertionError("must not sleep after a hard refusal")

    with pytest.raises(UploadError) as caught:
        upload_put("https://example/put", "clip.mp4", runner=runner, sleep=boom, clock=lambda: 0)
    assert caught.value.fatal is True
    assert calls == [status]


def test_four_network_failures_then_stop():
    calls = []

    def runner(url, path, max_time):
        calls.append(1)
        return CurlOutcome(7, None)

    with pytest.raises(UploadError) as caught:
        upload_put("https://example/put", "clip.mp4", runner=runner, sleep=lambda _s: None, clock=lambda: 0)
    assert caught.value.fatal is False
    assert len(calls) == UPLOAD_ATTEMPTS


def test_budget_stops_before_a_new_attempt_and_caps_curl():
    clock_box = [0]
    calls = []

    def clock():
        return clock_box[0]

    def runner(url, path, max_time):
        calls.append(max_time)
        clock_box[0] += 400
        return CurlOutcome(28, None)

    def sleep(seconds):
        clock_box[0] += seconds

    with pytest.raises(UploadError):
        upload_put("https://example/put", "clip.mp4", runner=runner, sleep=sleep, clock=clock)
    assert len(calls) < UPLOAD_ATTEMPTS
    assert calls[-1] <= UPLOAD_BUDGET_SECONDS
    assert sum(UPLOAD_BACKOFF_SECONDS) < UPLOAD_BUDGET_SECONDS
