"""Exercise upload fingerprints and resumable downloads over loopback HTTP."""
import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

import api
import async_jobs


@pytest.fixture
def service(tmp_path, monkeypatch):
    def process(payload, job_id, directory):
        (directory / "result.mp4").write_bytes(b"0123456789")
        return {"download_url": f"/download/{job_id}/result.mp4"}

    manager = async_jobs.AsyncJobs(tmp_path, process, lambda _: None, threading.RLock())
    monkeypatch.setattr(api, "API_KEY", "")
    monkeypatch.setattr(api, "WORK_DIR", tmp_path)
    monkeypatch.setattr(api, "_ASYNC_MANAGERS", {tmp_path.resolve(): manager})
    monkeypatch.setattr(api, "_DOWNLOAD_COUNTS", {})
    with api.ThreadingHTTPServer(("127.0.0.1", 0), api.RemoverAPIHandler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", manager
        finally:
            server.shutdown()
            thread.join()
            manager.queue.join()
            manager.owner_file.close()


def test_async_fingerprint_is_streamed_compatible_and_bound_to_uploaded_bytes(service, monkeypatch):
    base, manager = service
    video = b"a" * (1024 * 1024 + 123)
    payload = {"video_digest": "client value", "options": {"mode": "sttn"}}
    original = async_jobs.fingerprint

    def no_reread(payload, source, *, video_digest=None):
        # A second read from the source would fail. The API must supply its
        # own digest, independently of any field with the same name.
        return original(payload, Path(source).with_name("not-present"), video_digest=video_digest)

    monkeypatch.setattr(async_jobs, "fingerprint", no_reread)

    def submit(data, fields):
        return requests.post(base + "/api/jobs/remove-subtitle", timeout=5,
                             headers={"X-Job-Id": "job", "X-Job-Store-Id": manager.store_id},
                             files={"video": ("in.mp4", data)}, data={"payload": json.dumps(fields)})

    assert submit(video, payload).status_code == 202
    manager.queue.join()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    legacy = hashlib.sha256(canonical + b"\0" + hashlib.sha256(video).digest()).hexdigest()
    assert manager._read("job")["fingerprint"] == legacy
    assert original(payload, manager.jobs / "job" / "source.mp4") == legacy
    assert submit(video, payload).status_code == 200
    assert submit(video[:-1] + b"b", payload).json()["error_code"] == "JOB_INPUT_CONFLICT"
    assert submit(video, {**payload, "video_digest": "changed"}).json()["error_code"] == "JOB_INPUT_CONFLICT"


def test_multipart_limits_apply_to_combined_text_and_reject_multiple_videos(service, monkeypatch):
    base, manager = service
    monkeypatch.setattr(api, "MAX_BODY_BYTES", 8)
    for job, fields, files, status in (
        ("text", {"one": "1234", "two": "56789"}, {"video": b"data"}, 413),
        ("files", {}, {"video": b"data", "file": b"another"}, 400),
    ):
        response = requests.post(base + "/api/jobs/remove-subtitle", timeout=5,
                                 headers={"X-Job-Id": job}, files=files, data=fields)
        assert response.status_code == status
        assert manager.public(job)["status"] == "failed"
        assert not manager.inflight and not list(manager.incoming.iterdir())


@pytest.fixture
def download(service):
    base, manager = service
    headers = {"X-Job-Store-Id": manager.store_id, "X-Request-ID": "download"}
    response = requests.post(base + "/api/jobs/remove-subtitle", timeout=5,
                             headers={**headers, "X-Job-Id": "job"}, files={"video": b"data"})
    assert response.status_code == 202
    manager.queue.join()
    url = base + manager.public("job")["download_url"]

    def get(**extra):
        return requests.get(url, headers={**headers, **extra}, timeout=5)

    return get, manager.jobs / "job" / "result.mp4"


def test_download_resume_and_if_range_after_same_size_replacement(download):
    get, path = download
    full = get()
    assert full.status_code == 200 and full.content == b"0123456789"
    assert full.headers["Accept-Ranges"] == "bytes"
    etag = full.headers["ETag"]
    assert etag.startswith('"') and etag.endswith('"')
    first = get(Range="bytes=0-3")
    rest = get(Range="bytes=4-", **{"If-Range": etag})
    assert first.status_code == rest.status_code == 206
    assert first.content + rest.content == full.content
    assert rest.headers["Content-Range"] == "bytes 4-9/10"
    assert rest.headers["Content-Length"] == "6"
    assert rest.headers["X-Request-ID"] == "download"
    assert rest.headers["ETag"] == etag
    assert get(Range="bytes=-3").content == b"789"
    assert get(Range="bytes=8-100").content == b"89"
    assert get(Range="items=0-1").status_code == 200
    assert get(Range="bytes=0-1", **{"If-Range": "W/" + etag}).status_code == 200
    replacement = path.with_suffix(".new")
    replacement.write_bytes(b"abcdefghij")
    replacement.replace(path)
    changed = get(Range="bytes=4-", **{"If-Range": etag})
    assert changed.status_code == 200 and changed.content == b"abcdefghij"
    assert "Content-Range" not in changed.headers and changed.headers["ETag"] != etag


def test_range_errors_preserve_envelope_and_store_identity(download):
    get, _ = download
    for value in ("bytes=10-", "bytes=3-2", "bytes=-0", "bytes=-", "bytes=0-1,4-6"):
        response = get(Range=value)
        assert response.status_code == 416
        assert response.headers["Content-Range"] == "bytes */10"
        assert response.json()["ok"] is False
        assert response.json()["error_code"] == "RANGE_NOT_SATISFIABLE"
        assert response.json()["request_id"] == "download"
    wrong = get(Range="bytes=1-", **{"X-Job-Store-Id": "another"})
    assert wrong.status_code == 409 and wrong.json()["error_code"] == "JOB_STORE_MISMATCH"
    assert not api._DOWNLOAD_COUNTS


def test_partial_download_releases_cleanup_guard_on_disconnect(download):
    def disconnect(data):
        assert data == b"567"
        assert api._DOWNLOAD_COUNTS == {"job": 1}
        raise BrokenPipeError

    handler = SimpleNamespace(headers={"Range": "bytes=5-7"}, wfile=SimpleNamespace(write=disconnect),
                              send_response=lambda *_: None, send_header=lambda *_: None, end_headers=lambda: None)
    api.RemoverAPIHandler._handle_download(handler, "/download/job/result.mp4")
    assert handler.close_connection and not api._DOWNLOAD_COUNTS
