"""Exercise headers, JSON and multipart over HTTP without loading models."""
import errno
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import yaml

import api
from async_jobs import PROCESSING_FIELDS, AsyncJobs
from backend.job_control import check_cancelled, measure


@pytest.fixture
def service(tmp_path, monkeypatch):
    def process(payload, job_id, directory):
        (directory / "clean.mp4").write_bytes(b"clean")
        return {"download_url": f"/download/{job_id}/clean.mp4"}

    manager = AsyncJobs(tmp_path, process, lambda _: None, threading.RLock(), max_pending=1)
    monkeypatch.setattr(api, "API_KEY", "")
    monkeypatch.setattr(api, "INPUT_ROOT", "")
    monkeypatch.setattr(api, "WORK_DIR", tmp_path)
    monkeypatch.setattr(api, "_ASYNC_MANAGERS", {tmp_path.resolve(): manager})
    monkeypatch.setattr(api, "_ACTIVE_JOBS", {})
    monkeypatch.setattr(api, "_DEPRECATED_ROUTE_USAGE", {})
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


def test_openapi_matches_advertised_routes_and_options(service):
    base, _ = service
    spec = yaml.safe_load((Path(__file__).parents[1] / "docs/openapi.yaml").read_text("utf-8"))
    routes = requests.get(base + "/", timeout=5).json()["endpoints"]
    assert set(routes.values()) == {
        f"{method.upper()} {path}" for path, methods in spec["paths"].items() for method in methods
    }
    caps = requests.get(base + "/api/capabilities", timeout=5).json()
    schemas = spec["components"]["schemas"]
    assert spec["info"]["version"] == caps["api_schema_version"]
    assert schemas["RemovalOptions"]["properties"]["mode"]["enum"] == caps["modes"]
    assert sorted(schemas["OcrPreset"]["enum"]) == caps["ocr_presets"]
    payload = schemas["RemovalPayload"]["allOf"][1]["properties"]
    assert payload["preset"]["enum"] == list(caps["presets"])
    assert payload["preset"]["default"] == "balanced" and payload["preview"]["default"] is False
    assert set(schemas["Processing"]["properties"]) == PROCESSING_FIELDS
    for section, fields in (
        ("removal", schemas["RemovalOptions"]["properties"]),
        ("detection", schemas["DetectionPayload"]["properties"]["detect_options"]["properties"]),
    ):
        for key, default in caps["defaults"][section].items():
            field = fields[key]
            if "$ref" in field:
                field = schemas[field["$ref"].split("/")[-1]]
            assert field["default"] == default, key
    for path in ("/api/progress/invalid.id", "/api/jobs/invalid.id"):
        assert requests.get(base + path, timeout=5).status_code == 400


def test_submit_poll_replay_and_download(service):
    base, manager = service
    caps = requests.get(base + "/api/capabilities", timeout=5).json()
    store = caps["job_store_id"]
    headers = {"X-Job-Store-Id": store}

    def submit(job_id, data=b"video"):
        return requests.post(base + "/api/jobs/remove-subtitle", timeout=5,
                             headers={**headers, "X-Job-Id": job_id},
                             files={"video": ("clip.mp4", data)})

    with manager.process_lock:
        accepted = submit("sample")
        assert accepted.status_code == 202
        location = accepted.headers["Location"]
        assert location == accepted.json()["status_url"] == "/api/jobs/sample"
        assert accepted.json()["job_store_id"] == store
        queued = requests.get(base + location, headers=headers, timeout=5)
        for response in (accepted, queued):
            assert response.json()["done"] is False
            assert response.json()["status"] == "queued"
            assert response.json()["request_id"] == response.headers["X-Request-ID"]
            assert response.headers["Cache-Control"] == "no-store"
            assert int(response.headers["Retry-After"]) == caps["defaults"]["poll_interval_seconds"] > 0
        full = submit("other")
        assert full.status_code == 429 and full.json()["error_code"] == "QUEUE_FULL"
        assert int(full.headers["Retry-After"]) > 0
        assert manager.public("other") is None
    manager.queue.join()
    replay = submit("sample")
    assert replay.status_code == 200 and replay.headers["Location"] == location
    for response in (replay, requests.get(base + location, headers=headers, timeout=5)):
        assert response.json()["done"] is True
        assert response.json()["status"] == "succeeded"
        assert "Retry-After" not in response.headers
    url = base + replay.json()["download_url"]
    assert requests.get(url, headers=headers, timeout=5).content == b"clean"
    conflict = submit("sample", b"different")
    assert conflict.status_code == 409 and conflict.json()["error_code"] == "JOB_INPUT_CONFLICT"
    assert "Retry-After" not in conflict.headers


def test_invalid_options_fail_before_detection_or_queueing(service):
    base, manager = service
    for field, value in [("options", "sttn"), ("detect_options", []),
                         ("detect_options", {"sample_count": "bad"}),
                         ("options", {"ocr_sample_step": "1e999"}),
                         ("options", {"sttn_input_width": []}),
                         ("options", {"bbox_min_inside_ratio": "NaN"})]:
        response = requests.post(base + "/api/remove", headers={"X-Request-ID": "sample-1"},
                                 json={"video_url": "unused.mp4", field: value}, timeout=5)
        assert response.status_code == 400
        assert response.headers["Deprecation"] == "true"
        assert "/api/remove-subtitle" in response.headers["Link"]
        body = response.json()
        assert body["ok"] is False and body["error_code"] == "INVALID_REQUEST"
        assert body["request_id"] == response.headers["X-Request-ID"] == "sample-1"
        assert (next(iter(value)) if isinstance(value, dict) else field) in body["error"]
    response = requests.post(base + "/api/jobs/remove-subtitle", timeout=5,
                             headers={"X-Job-Id": "bad"}, files={"video": ("in.mp4", b"video")},
                             data={"payload": json.dumps({"detect_options": {"sample_count": "bad"}})})
    assert response.status_code == 400 and "sample_count" in response.json()["error"]
    assert manager.public("bad")["status"] == "failed"
    for job in ("bad", "uncertain"):
        if job == "uncertain":
            (manager.jobs / job).mkdir()
        state = requests.get(base + "/api/jobs/" + job, timeout=5)
        assert state.status_code == 200 and state.json()["ok"] is True
        assert state.json()["done"] is True and "Retry-After" not in state.headers
        assert state.json()["status"] == ("failed" if job == "bad" else "unknown")
        assert state.json()["error"]["code"]


def test_download_uses_exact_output_name_and_rejects_hidden_or_nested_files(service):
    base, manager = service
    directory = manager.jobs / "sync"
    directory.mkdir()
    stem = "a" * 156
    (directory / (stem + ".mp4")).write_bytes(b"source")
    (directory / (stem + "_no_sub.mp4")).write_bytes(b"clean")
    url = base + "/download/sync/"
    assert requests.get(url + stem + "_no_sub.mp4", timeout=5).content == b"clean"
    (directory / ".hidden").write_bytes(b"private")
    for name in (".hidden", "x%2F" + stem + ".mp4", "a" * 256):
        response = requests.get(url + name, timeout=5)
        assert response.status_code == 404 and response.json()["error_code"] == "FILE_NOT_FOUND"
    # A damaged async record cannot fall back to unrestricted legacy sync downloads.
    (directory / ".async-job.json").write_bytes(b"private")
    for name in (".async-job.json", stem + "_no_sub.mp4"):
        assert requests.get(url + name, timeout=5).status_code == 404


def test_private_service_and_allowed_sources(service, monkeypatch, tmp_path):
    base, manager = service
    monkeypatch.setattr(api, "API_KEY", "test-key")
    headers = {"Authorization": "Bearer test-key"}
    for path in ("/health", "/api/health"):
        assert requests.get(base + path, timeout=5).status_code == 200
    for path in ("/", "/api/capabilities", "/api/status", "/download/sync/result.mp4"):
        denied = requests.get(base + path, headers={"Authorization": "Bearer wrong"}, timeout=5)
        assert denied.status_code == 401 and denied.headers["WWW-Authenticate"] == "Bearer"
    denied = requests.post(base + "/api/jobs/remove-subtitle", files={"video": b"test"},
                           headers={"X-Job-Id": "private"}, timeout=5)
    assert denied.status_code == 401 and manager.public("private") is None
    caps = requests.get(base + "/api/capabilities", headers=headers, timeout=5).json()["features"]
    assert caps["local_video_paths"] is caps["remote_video_urls"] is False

    root = tmp_path / "media"
    root.mkdir()
    allowed = root / "source.mp4"
    allowed.write_bytes(b"input")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"private")
    (root / "link.mp4").symlink_to(outside)

    def detect(url):
        return requests.post(base + "/api/detect-subtitle-area", headers=headers,
                             json={"video_url": str(url)}, timeout=5)

    assert detect(allowed).status_code == 403
    monkeypatch.setattr(api, "INPUT_ROOT", str(root))
    monkeypatch.setattr(api, "_run_subtitle_area_detection", lambda *_: {"sub_area": None})
    for url in (outside, (root / "link.mp4").as_uri(), "https://example.invalid/video.mp4"):
        assert detect(url).json()["error_code"] == "SOURCE_FORBIDDEN"
    assert detect(allowed.as_uri()).status_code == 200

    def process(payload, job, directory, *args):
        result = manager.processor(payload, job, directory)
        return {**result, "filename": "clean.mp4"}

    monkeypatch.setattr(api, "_process_removal", process)
    response = requests.post(base + "/api/remove-subtitle", headers=headers,
                             files={"video": ("input.mp4", b"video")}, timeout=5).json()
    assert response["expires_at"] > time.time()
    assert set(response["timings_seconds"]) == {"queue", "ocr", "inference", "encoding"}
    url = base + response["download_url"]
    assert requests.get(url, headers=headers, timeout=5).content == b"clean"
    assert requests.get(url.replace("clean.mp4", "input.mp4"), headers=headers, timeout=5).status_code == 404


def test_cancel_queued_is_idempotent_and_releases_capacity(service):
    base, manager = service
    cancel = base + "/api/jobs/queued/cancel"
    headers = {"X-Job-Store-Id": manager.store_id}

    def submit(job):
        return requests.post(base + "/api/jobs/remove-subtitle", headers={"X-Job-Id": job},
                             files={"video": b"input"}, timeout=5)

    with manager.process_lock:
        assert submit("queued").status_code == 202
        assert requests.post(cancel, timeout=5).status_code == 400
        wrong = requests.post(cancel, headers={"X-Job-Store-Id": "another"}, timeout=5)
        assert wrong.json()["error_code"] == "JOB_STORE_MISMATCH"
        assert manager.public("queued")["status"] == "queued" and manager.output_bytes["queued"] > 0
        for _ in range(2):
            response = requests.post(cancel, headers=headers, timeout=5)
            assert response.status_code == 200 and response.json()["done"]
            assert response.json()["error"]["code"] == "JOB_CANCELLED"
        assert not manager.inflight and not manager.output_bytes
        assert submit("queued").json()["error"]["code"] == "JOB_CANCELLED"
        assert submit("next").status_code == 202
    manager.queue.join()
    assert not (manager.jobs / "queued" / "clean.mp4").exists()
    assert manager.public("next")["status"] == "succeeded"
    conflict = requests.post(base + "/api/jobs/next/cancel", headers=headers, timeout=5)
    assert conflict.status_code == 409 and conflict.json()["error_code"] == "JOB_NOT_CANCELLABLE"


@pytest.mark.parametrize("cooperative", [True, False])
def test_cancel_running_prevents_result_publication(service, cooperative):
    base, manager = service
    entered, finish = threading.Event(), threading.Event()
    original = manager.processor

    def process(*args):
        with measure("inference"):
            result = original(*args)
            entered.set()
            assert finish.wait(5)
        if cooperative:
            check_cancelled()
        return result

    manager.processor = process
    headers = {"X-Job-Store-Id": manager.store_id, "X-Job-Id": "running"}
    try:
        requests.post(base + "/api/jobs/remove-subtitle", headers=headers, files={"video": b"video"}, timeout=5)
        assert entered.wait(5)
        response = requests.post(base + "/api/jobs/running/cancel", headers=headers, timeout=5)
        assert response.status_code == 202 and response.json()["cancel_requested"] is True
        assert not response.json()["done"] and "Retry-After" in response.headers
    finally:
        finish.set()
    manager.queue.join()
    state = manager.public("running")
    assert state["status"] == "failed" and state["error"]["code"] == "JOB_CANCELLED"
    assert state["timings_seconds"]["inference"] > 0 and not manager.cancellations
    assert state["expires_at"] == manager._read("running")["updated_at"] + manager.ttl_seconds
    for name in ("source.mp4", "clean.mp4"):
        assert requests.get(base + "/download/running/" + name, timeout=5).status_code == 404


def test_upload_budget_and_write_failures(service, monkeypatch):
    base, manager = service
    usage = SimpleNamespace(total=10_000, free=1_500)
    monkeypatch.setattr(api.shutil, "disk_usage", lambda _: usage)

    def submit(route):
        return requests.post(base + "/api/" + route, files={"video": ("clip.mp4", b"video")},
                             headers={"X-Job-Id": "limited"}, timeout=5)

    with manager.upload_space(400):
        for route in ("remove-subtitle", "jobs/remove-subtitle", "detect-subtitle-area"):
            denied = submit(route)
            assert denied.status_code == 507 and denied.json()["error_code"] == "INSUFFICIENT_STORAGE"
            assert manager.public("limited") is None
    assert not manager.upload_bytes and not manager.output_bytes
    original = Path.open

    def full_disk(path, mode="r", *args, **kwargs):
        if mode == "xb":
            raise OSError(errno.ENOSPC, "private path")
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", full_disk)
    result = submit("jobs/remove-subtitle")
    assert result.status_code == 507 and "private path" not in result.text
    assert manager.public("limited")["error"]["code"] == "RECEIVE_INTERRUPTED"
    assert not manager.upload_bytes and not manager.output_bytes and not manager.inflight


def test_web_assets_and_scoped_media_authorization(service, monkeypatch):
    base, manager = service
    monkeypatch.setattr(api, "API_KEY", "test-key")
    headers = {"Authorization": "Bearer test-key", "X-Job-Store-Id": manager.store_id}
    index = requests.get(base + "/ui", timeout=5)
    assert index.url.endswith("/ui/") and index.status_code == 200
    assert "frame-ancestors 'none'" in index.headers["Content-Security-Policy"]
    assert index.headers["X-Content-Type-Options"] == "nosniff"
    for asset in ("index.html", "app.js", "style.css"):
        response = requests.get(base + "/ui/" + asset, timeout=5)
        assert response.status_code == 200 and "test-key" not in response.text
    assert requests.get(base + "/ui/api.py", timeout=5).status_code == 401

    authorize = base + "/ui/jobs/sample/authorize"
    assert requests.post(authorize, timeout=5).status_code == 401
    assert requests.post(authorize, headers={"Authorization": "Bearer test-key"}, timeout=5).status_code == 400
    wrong = {**headers, "X-Job-Store-Id": "other"}
    assert requests.post(authorize, headers=wrong, timeout=5).status_code == 409
    assert requests.post(authorize, headers=headers, timeout=5).status_code == 404
    for job in ("sample", "other"):
        assert requests.post(base + "/api/jobs/remove-subtitle", files={"video": b"input"},
                             headers={**headers, "X-Job-Id": job}, timeout=5).status_code == 202
        manager.queue.join()
    issued = requests.post(authorize, headers=headers, timeout=5)
    cookie = issued.headers["Set-Cookie"]
    assert "test-key" not in cookie and "HttpOnly" in cookie and "Path=/download/sample/" in cookie
    assert "SameSite=Strict" in cookie and "Max-Age=3600" in cookie
    media = {"Cookie": cookie.split(";")[0]}
    url = base + "/download/sample/clean.mp4"
    partial = requests.get(url, headers={**media, "Range": "bytes=1-2"}, timeout=5)
    assert partial.status_code == 206 and partial.content == b"le"
    assert partial.headers["Content-Disposition"] == 'attachment; filename="clean.mp4"'
    download = requests.get(url + "?download=1", headers=media, timeout=5)
    assert download.content == b"clean" and download.headers["Content-Disposition"] == "attachment"
    assert requests.get(url, headers={"Cookie": media["Cookie"] + "0"}, timeout=5).status_code == 401
    assert requests.get(url.replace("sample", "other"), headers=media, timeout=5).status_code == 401
    assert requests.get(base + "/api/status", headers=media, timeout=5).status_code == 401
    assert requests.get(base + "/download/sample/source.mp4", headers=media, timeout=5).status_code == 404
    state = manager._read("sample")
    expired = int(time.time()) - 1
    signature = api._media_signature(manager.store_id, state, expired)
    assert not api._valid_media_cookie(f"vsr_media={expired}.{signature}", manager.store_id, state)
    manager._write("sample", state)
    assert requests.get(url, headers=media, timeout=5).status_code == 401
    monkeypatch.setattr(api, "API_KEY", "")
    public = requests.post(authorize, headers=headers, timeout=5)
    assert public.status_code == 200 and "Set-Cookie" not in public.headers


def test_preview_payload_and_publication(service, monkeypatch):
    base, manager = service
    monkeypatch.setattr(api, "API_KEY", "test-key")
    headers = {"Authorization": "Bearer test-key"}
    caps = requests.get(base + "/api/capabilities", headers=headers, timeout=5).json()
    assert caps["presets"] == api.REMOVAL_PRESETS and caps["features"]["preview"]
    assert api._normalize_options({}) == api._normalize_options({"preset": "balanced"})
    fine = api._normalize_options({"preset": "fine"})
    assert fine["mask_strategy"] == "glyph" and fine["ocr_sample_step"] == 1
    assert api._normalize_options({"preset": "fast", "options": {"ocr_preset": "default"}})["ocr_preset"] == "default"

    def submit(job, payload, sync=False):
        path = "/api/remove-subtitle" if sync else "/api/jobs/remove-subtitle"
        return requests.post(base + path, headers={**headers, "X-Job-Id": job},
                             files={"video": ("input.mp4", b"original")}, timeout=5,
                             data={"payload": json.dumps(payload)})

    invalid_inputs = [{"preset": "unknown"}, {"preset": []}, {"preview": 1}, {"preview": "false"}]
    for i, invalid in enumerate(invalid_inputs):
        assert submit(f"bad{i}", invalid).status_code == 400
        assert manager.public(f"bad{i}")["status"] == "failed"

    def clip(source, area):
        target = source.with_name(source.stem + "_preview.mp4")
        target.write_bytes(b"clip")
        return target, [{"start": 4, "duration": 1}]

    def remove(video, area, options, *args, **kwargs):
        assert video.read_bytes() == b"clip" and options["ocr_preset"] == "fast"
        output = video.with_name("clean.mp4")
        output.write_bytes(b"clean")
        return output, False

    def process(payload, job, directory):
        return api._process_removal(payload, job, directory, time.time(), job,
                                    lambda j, name: f"/download/{j}/{name}")

    monkeypatch.setattr("backend.preview.make_preview", clip)
    monkeypatch.setattr(api, "_run_subtitle_remover", remove)
    monkeypatch.setattr(manager, "processor", process)
    payload = {"preset": "fast", "preview": True, "auto_detect_area": False}
    assert submit("preview", payload).status_code == 202
    manager.queue.join()
    job = requests.get(base + "/api/jobs/preview", headers=headers, timeout=5).json()
    assert job["status"] == "succeeded" and job["preview"]["segments"] == [{"start": 4, "duration": 1}]
    assert requests.get(base + job["preview"]["source_url"], headers=headers, timeout=5).content == b"clip"
    assert submit("preview", {**payload, "preview": False}).status_code == 409
    sync = submit("sync", payload, True).json()
    assert requests.get(sync["preview"]["source_url"], headers=headers, timeout=5).content == b"clip"
    assert requests.get(sync["download_url"], headers=headers, timeout=5).content == b"clean"

    def fail(*args, **kwargs):
        raise api.RequestError(422, "no subtitles")

    monkeypatch.setattr(api, "_run_subtitle_remover", fail)
    assert submit("empty", payload).status_code == 202
    manager.queue.join()
    assert manager.public("empty")["status"] == "failed"
    assert requests.get(base + "/download/empty/source_preview.mp4", headers=headers, timeout=5).status_code == 404
