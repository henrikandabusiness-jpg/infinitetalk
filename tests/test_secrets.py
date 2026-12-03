import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ASIA[0-9A-Z]{16}"),
    re.compile(r"(?i)aws_secret_access_key"),
    re.compile(r"(?i)aws_access_key_id"),
    re.compile(r"RUNPOD_API_KEY"),
    re.compile(r"rpa_[A-Za-z0-9]{16,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)api\.runpod\.(io|ai)"),
    re.compile(r"(?i)import boto3"),
)

SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", ".venv"}


def test_tree_has_no_committed_secrets_or_cloud_keys():
    offenders = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path == Path(__file__):
            continue
        if path.name in {".env", "credentials.json", "id_rsa"}:
            offenders.append(str(path))
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pattern in PATTERNS:
            if pattern.search(text):
                offenders.append(f"{path}: {pattern.pattern}")
    assert offenders == []
