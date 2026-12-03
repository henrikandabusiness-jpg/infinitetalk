"""Serve files from the log directory and nothing outside it.

ComfyUI stays on 127.0.0.1:8188. This process is the only one bound on the
machine port, and it refuses every path that leaves the log root.
"""

from __future__ import annotations

import argparse
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


class PathTraversal(Exception):
    pass


def resolve_log_path(root: Path, url_path: str) -> Path:
    """Return a file inside ``root``, or the root itself for ``/``.

    Raises PathTraversal when the request leaves the directory.
    """
    root = root.resolve()
    parsed = urlparse(url_path)
    raw = unquote(parsed.path)
    if "\\" in raw or "\x00" in raw or raw.startswith("//"):
        raise PathTraversal(url_path)
    relative = raw.lstrip("/")
    if relative == "":
        return root
    parts = Path(relative).parts
    if any(part in {"..", ".", ""} for part in parts):
        raise PathTraversal(url_path)
    candidate = root.joinpath(*parts)
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise PathTraversal(url_path)
    return resolved


def make_handler(root: Path):
    class Handler(BaseHTTPRequestHandler):
        server_version = "infinitetalk-logs"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def do_HEAD(self) -> None:  # noqa: N802
            self._serve(write_body=False)

        def do_GET(self) -> None:  # noqa: N802
            self._serve(write_body=True)

        def _serve(self, write_body: bool) -> None:
            try:
                target = resolve_log_path(root, self.path)
            except PathTraversal:
                self._send(403, b"forbidden\n", write_body)
                return
            if target == root:
                names = sorted(item.name for item in root.iterdir() if item.is_file())
                body = ("\n".join(names) + ("\n" if names else "")).encode("utf-8")
                self._send(200, body, write_body, "text/plain; charset=utf-8")
                return
            if not target.is_file():
                self._send(404, b"missing\n", write_body)
                return
            data = target.read_bytes()
            self._send(200, data, write_body, "text/plain; charset=utf-8")

        def _send(self, status: int, body: bytes, write_body: bool, content_type: str = "text/plain") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if write_body:
                self.wfile.write(body)

    return Handler


def serve(host: str, port: int, root: Path) -> ThreadingHTTPServer:
    root.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), make_handler(root))
    return server


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8189)
    parser.add_argument("--root", default="/workspace/logs")
    args = parser.parse_args(argv)
    server = serve(args.host, args.port, Path(args.root))
    print(f"log server on {args.host}:{server.server_address[1]} root={args.root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
