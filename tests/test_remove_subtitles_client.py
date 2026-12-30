"""Run the streaming example against a local HTTP peer, including interrupted transfers."""
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import api
from async_jobs import AsyncJobs
from scripts import remove_subtitles as client


STORE = "a" * 32
RESUME = ["--job-id", "sample", "--store-id", STORE]
CAPS = {"ok": True, "features": {"async_jobs": True}, "job_store_id": STORE}
DONE = {"ok": True, "job_id": "sample", "job_store_id": STORE, "done": True,
        "status": "succeeded", "download_url": "/download/sample/clean.mp4"}


@contextmanager
def serve(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def test_client_against_service_with_bearer(tmp_path, monkeypatch):
    video = tmp_path / "movie.mp4"
    output = tmp_path / "clean.mp4"
    video.write_bytes(b"source")

    def process(payload, job_id, directory):
        assert Path(payload["_uploaded_video_path"]).read_bytes() == b"source"
        assert payload["options"] == {"mask_strategy": "glyph"}
        (directory / "out.mp4").write_bytes(b"result")
        return {"download_url": f"/download/{job_id}/out.mp4"}

    manager = AsyncJobs(tmp_path, process, lambda _: None, threading.RLock())
    monkeypatch.setattr(api, "WORK_DIR", tmp_path)
    monkeypatch.setattr(api, "_ASYNC_MANAGERS", {tmp_path.resolve(): manager})
    monkeypatch.setattr(api, "API_KEY", "client-test")
    monkeypatch.setenv("VSR_API_KEY", "client-test")
    monkeypatch.setattr(client.time, "sleep", lambda _: manager.queue.join())
    with manager.owner_file, serve(api.RemoverAPIHandler) as base:
        client.main(["--base-url", base, "--input", str(video), "--output", str(output),
                     "--payload", '{"options":{"mask_strategy":"glyph"}}'])
        assert output.read_bytes() == b"result"


@pytest.fixture
def peer(tmp_path, monkeypatch):
    calls, replies = [], []
    monkeypatch.delenv("VSR_API_KEY", raising=False)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append((self.path, self.headers, self.rfile.read(int(self.headers.get("Content-Length", 0)))))
            status, body, headers = replies.pop(0) if replies else (500, {}, {})
            if isinstance(body, dict):
                body = json.dumps(body).encode()
            self.send_response(status)
            for key, value in {"Content-Length": len(body), **headers}.items():
                self.send_header(key, str(value))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, *args):
            pass

    with serve(Handler) as base:
        yield ["--base-url", base, "--output", str(tmp_path / "clean.mp4")], calls, replies


@pytest.mark.parametrize("payload", [None, '{"options":{"mask_strategy":"glyph"}}'])
def test_streaming_submit_poll_download(peer, tmp_path, monkeypatch, payload, capsys):
    args, calls, replies = peer
    video = tmp_path / "movie.mp4"
    source = b"v" * (client.CHUNK + 13)
    video.write_bytes(source)
    expected = b"c" * (client.CHUNK + 23)
    waits = []
    monkeypatch.setattr(client.time, "sleep", waits.append)
    monkeypatch.setenv("VSR_API_KEY", "secret-value")
    job = "1" * 32
    monkeypatch.setattr(client.uuid, "uuid4", lambda: client.uuid.UUID(hex=job))
    state = {**DONE, "job_id": job, "download_url": f"/download/{job}/clean.mp4"}
    replies.extend([
        (200, CAPS, {}),
        (202, {**state, "status": "queued", "done": False}, {"Retry-After": 4}),
        (200, {**state, "status": "running", "done": False}, {"Retry-After": 3}),
        (200, state, {}),
        (200, expected, {"ETag": '"a"'}),
    ])
    client.main(args + ["--input", str(video)] + (["--payload", payload] if payload else []))
    assert waits == [4, 3]
    assert [path for path, _, _ in calls] == [
        "/api/capabilities", "/api/jobs/remove-subtitle", f"/api/jobs/{job}", f"/api/jobs/{job}", state["download_url"],
    ]
    assert all(headers["Authorization"] == "Bearer secret-value" for _, headers, _ in calls)
    assert all(headers["X-Job-Store-Id"] == STORE for _, headers, _ in calls[1:])
    _, headers, body = calls[1]
    assert headers["X-Job-Id"] == job and headers["Transfer-Encoding"] is None
    assert int(headers["Content-Length"]) == len(body)
    assert b'name="video"' in body and source in body
    assert (b'name="payload"' in body) == bool(payload)
    if payload:
        assert payload.encode() in body
    captured = capsys.readouterr()
    assert f"--job-id {job} --store-id {STORE}" in captured.out
    assert "secret-value" not in captured.out + captured.err and args[1] not in captured.out + captured.err
    assert Path(args[-1]).read_bytes() == expected


def test_uncertain_submit_prints_recovery_flags_without_retry(peer, tmp_path, capsys):
    args, calls, replies = peer
    video = tmp_path / "movie.mp4"
    video.write_bytes(b"video")
    replies.extend([(200, CAPS, {}), (502, b"not json", {})])
    with pytest.raises(SystemExit):
        client.main(args + ["--input", str(video)])
    assert len(calls) == 2
    job = calls[1][1]["X-Job-Id"]
    assert f"--job-id {job} --store-id {STORE}" in capsys.readouterr().out


def test_early_upload_rejection_reports_server_error(peer, tmp_path, monkeypatch, capsys):
    args, calls, replies = peer
    video = tmp_path / "movie.mp4"
    video.write_bytes(b"input")
    replies.extend([(200, CAPS, {}), (507, {"error_code": "INSUFFICIENT_STORAGE"}, {})])
    send = client.http.client.HTTPConnection.request

    def rejected(connection, method, *args, **kwargs):
        send(connection, method, *args, **kwargs)
        if method == "POST":
            raise BrokenPipeError

    monkeypatch.setattr(client.http.client.HTTPConnection, "request", rejected)
    with pytest.raises(SystemExit):
        client.main(args + ["--input", str(video)])
    assert "HTTP 507 INSUFFICIENT_STORAGE" in capsys.readouterr().err
    assert len(calls) == 2


@pytest.mark.parametrize("suffix", [".part", ".part.json"])
def test_partial_hard_links_never_truncate_input(peer, tmp_path, suffix):
    args, calls, replies = peer
    source = tmp_path / "input.mp4"
    source.write_bytes(b"source")
    (tmp_path / ("clean.mp4" + suffix)).hardlink_to(source)
    with pytest.raises(SystemExit):
        client.main(args + ["--input", str(source)])
    assert not calls
    replies.extend([(200, DONE, {}), (200, b"new", {})])
    with pytest.raises(SystemExit):
        client.main(args + RESUME)
    assert source.read_bytes() == b"source"


@pytest.mark.parametrize("status,body,headers,expected", [
    (206, b"def", {"Content-Range": "bytes 3-5/6", "ETag": '"a"'}, b"abcdef"),
    (200, b"updated", {"ETag": '"b"'}, b"updated"),
    (206, b"def", {"Content-Range": "bytes 2-4/6", "ETag": '"a"'}, None),
    (206, b"def", {"Content-Range": "bytes 3-5/6", "ETag": '"b"'}, None),
    (206, b"de", {"Content-Range": "bytes 3-4/6", "ETag": '"a"'}, None),
])
def test_resume_only_appends_exact_remainder(peer, tmp_path, status, body, headers, expected):
    args, calls, replies = peer
    output, part = Path(args[-1]), tmp_path / "clean.mp4.part"
    output.write_bytes(b"previous")
    replies.extend([(200, DONE, {}), (200, b"abc", {"Content-Length": 6, "ETag": '"a"'}),
                    (200, DONE, {}), (status, body, headers)])
    with pytest.raises(SystemExit):
        client.main(args + RESUME)
    assert output.read_bytes() == b"previous" and part.read_bytes() == b"abc"
    if expected is None:
        with pytest.raises(SystemExit):
            client.main(args + RESUME)
        assert output.read_bytes() == b"previous" and part.read_bytes() == b"abc"
    else:
        client.main(args + RESUME)
        assert output.read_bytes() == expected
        assert not list(tmp_path.glob("clean.mp4.part*"))
    assert [path for path, _, _ in calls] == ["/api/jobs/sample", DONE["download_url"]] * 2
    assert calls[-1][1]["Range"] == "bytes=3-" and calls[-1][1]["If-Range"] == '"a"'


@pytest.mark.parametrize("etag,store", [('W/"weak"', STORE), ('"strong"', 'different')])
def test_weak_etag_or_unrelated_partial_never_sent_as_validator(peer, tmp_path, etag, store):
    args, calls, replies = peer
    (tmp_path / "clean.mp4.part").write_bytes(b"abc")
    (tmp_path / "clean.mp4.part.json").write_text(json.dumps({
        "identity": [store, "sample", "clean.mp4"], "size": 6, "etag": etag,
    }))
    replies.extend([(200, DONE, {}), (200, b"new", {})])
    client.main(args + RESUME)
    assert calls[-1][1]["Range"] is None and calls[-1][1]["If-Range"] is None
    assert Path(args[-1]).read_bytes() == b"new"


@pytest.mark.parametrize("status,body,reason", [
    (200, {**DONE, "job_store_id": "new"}, "不匹配"),
    (200, {**DONE, "job_id": "new"}, "不匹配"),
    (200, {**DONE, "download_url": "https://other.example/video"}, "不匹配"),
    (200, {**DONE, "status": "failed", "error": {"code": "JOB_CANCELLED"}}, "JOB_CANCELLED"),
    (200, {**DONE, "status": "unknown"}, "unknown"),
    (200, {**DONE, "status": "running", "done": False}, "超时"),
    (302, {}, "HTTP 302"),
    (429, {"error_code": "QUEUE_FULL", "error": "secret-value"}, "QUEUE_FULL"),
])
def test_no_resubmit_or_credential_leak(peer, capsys, monkeypatch, status, body, reason):
    args, calls, replies = peer
    monkeypatch.setenv("VSR_API_KEY", "secret-value")
    replies.append((status, body, {"Retry-After": "4", "Location": "https://other.example"}))
    with pytest.raises(SystemExit):
        client.main(args + RESUME + ["--timeout", "3"])
    assert len(calls) == 1 and calls[0][0] == "/api/jobs/sample"
    captured = capsys.readouterr()
    assert reason in captured.err
    assert "secret-value" not in captured.err + captured.out and "http" not in captured.err + captured.out
