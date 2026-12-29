"""Exercise headers, JSON and multipart over HTTP without loading models."""
import json
import threading
from pathlib import Path

import pytest
import requests
import yaml

import api
from async_jobs import PROCESSING_FIELDS, AsyncJobs


@pytest.fixture
def service(tmp_path, monkeypatch):
    def process(payload, job_id, directory):
        (directory / "clean.mp4").write_bytes(b"clean")
        return {"download_url": f"/download/{job_id}/clean.mp4"}

    manager = AsyncJobs(tmp_path, process, lambda _: None, threading.RLock(), max_pending=1)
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
    (directory / ".async-job.json").write_bytes(b"private")
    url = base + "/download/sync/"
    assert requests.get(url + stem + "_no_sub.mp4", timeout=5).content == b"clean"
    for name in (".async-job.json", "x%2F" + stem + ".mp4", "a" * 256):
        response = requests.get(url + name, timeout=5)
        assert response.status_code == 404 and response.json()["error_code"] == "FILE_NOT_FOUND"
