import threading
import urllib.error
import urllib.request

from itlib.logserver import resolve_log_path, serve


def test_resolve_rejects_traversal(tmp_path):
    root = tmp_path / "logs"
    root.mkdir()
    (root / "ok.log").write_text("hello")
    outside = tmp_path / "secret.txt"
    outside.write_text("nope")
    assert resolve_log_path(root, "/ok.log") == (root / "ok.log").resolve()
    assert resolve_log_path(root, "/") == root.resolve()
    for raw in ("/../secret.txt", "/%2e%2e/secret.txt", "/ok.log/../../secret.txt", "/.%2e/secret.txt"):
        try:
            resolve_log_path(root, raw)
        except Exception as exc:
            assert exc.__class__.__name__ == "PathTraversal"
        else:
            raise AssertionError(raw)
    link = root / "escape"
    link.symlink_to(outside)
    try:
        resolve_log_path(root, "/escape")
    except Exception as exc:
        assert exc.__class__.__name__ == "PathTraversal"
    else:
        raise AssertionError("symlink escaped the log root")


def test_http_serves_only_the_log_root(tmp_path):
    root = tmp_path / "logs"
    root.mkdir()
    (root / "ok.log").write_text("hello-log")
    server = serve("127.0.0.1", 0, root)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/ok.log") as response:
            assert response.read() == b"hello-log"
        with urllib.request.urlopen(base + "/") as response:
            assert b"ok.log" in response.read()
        for path in ("/../pyproject.toml", "/%2e%2e/secret"):
            try:
                urllib.request.urlopen(base + path)
            except urllib.error.HTTPError as exc:
                assert exc.code == 403
            else:
                raise AssertionError(path)
    finally:
        server.shutdown()
        server.server_close()
