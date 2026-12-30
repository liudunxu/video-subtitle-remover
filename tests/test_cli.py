import os
from pathlib import Path

import pytest

import api
from backend import cli


def test_remove_reuses_pipeline_preserves_source_and_never_overwrites(tmp_path, monkeypatch):
    source = tmp_path / "样片.mov"
    source.write_bytes(b"source")
    output = tmp_path / "样片_preview.mp4"

    def process(payload, job_id, directory, *args):
        assert payload["preview"] and payload["preset"] == "fine"
        assert payload["sub_area"] == [80, 100, 0, 120]
        assert Path(payload["_uploaded_video_path"]).read_bytes() == b"source"
        (directory / "clean.mp4").write_bytes(b"clean")
        return {"filename": "clean.mp4"}

    monkeypatch.setattr(api, "_process_removal", process)
    args = ["remove", str(source), "--area", "80", "100", "0", "120", "--preset", "fine", "--preview"]
    assert cli.main(args) == 0
    assert cli.main(args) == 1
    assert output.read_bytes() == b"clean" and source.read_bytes() == b"source"
    assert not list(tmp_path.glob(".vsr-*"))


def test_copy_fallback_preserves_existing_files_and_cleans_failed_writes(tmp_path, monkeypatch):
    def unavailable(*args):
        raise OSError("unsupported")

    source = tmp_path / "source.mp4"
    target = tmp_path / "result.mp4"
    source.write_bytes(b"video")
    monkeypatch.setattr(os, "link", unavailable)
    cli._link_or_copy(source, target)
    source.write_bytes(b"new")
    with pytest.raises(FileExistsError):
        cli._link_or_copy(source, target)
    assert target.read_bytes() == b"video"
    monkeypatch.setattr(cli.shutil, "copyfileobj", unavailable)
    with pytest.raises(OSError):
        cli._link_or_copy(source, tmp_path / "bad.mp4")
    assert not (tmp_path / "bad.mp4").exists()


def test_failed_remove_never_publishes(tmp_path, monkeypatch):
    def fail(payload, job_id, directory, *args):
        assert payload["preset"] == "balanced" and not payload["preview"]
        (directory / "partial.mp4").touch()
        raise api.RequestError(422, "no subtitles")

    source = tmp_path / "input.mp4"
    source.touch()
    monkeypatch.setattr(api, "_process_removal", fail)
    assert cli.main(["remove", str(source)]) == 1
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.skipif(os.name == "nt", reason="HTTP server requires POSIX locks")
def test_serve_requires_key_off_loopback_and_honors_gpu_check(monkeypatch):
    for name in ("VSR_API_KEY", "VSR_REQUIRE_GPU", "VSR_API_WORK_DIR", "HOST", "PORT"):
        monkeypatch.delenv(name, raising=False)
    started = []
    monkeypatch.setattr(api, "main", started.append)
    assert cli.main(["serve", "--host", "0.0.0.0"]) == 1
    monkeypatch.setenv("VSR_REQUIRE_GPU", "1")
    monkeypatch.setattr(cli.setup_runtime, "check_runtime", lambda require_gpu: not require_gpu)
    assert cli.main(["serve"]) == 1
    monkeypatch.delenv("VSR_REQUIRE_GPU")
    assert cli.main(["serve"]) == 0
    assert started == [["--host", "127.0.0.1", "--port", "6006"]]


def test_linux_lib_path_restarts_only_once(tmp_path, monkeypatch):
    lib = tmp_path / "nvidia/cudnn/lib"
    lib.mkdir(parents=True)
    monkeypatch.setattr(cli.site, "getsitepackages", lambda: [str(tmp_path)])
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/lib")
    calls = []
    monkeypatch.setattr(cli.os, "execv", lambda exe, argv: calls.append(argv))
    cli._load_nvidia_libs()
    cli._load_nvidia_libs()
    assert len(calls) == 1 and calls[0][1:3] == ["-m", "backend.cli"]
    assert os.environ["LD_LIBRARY_PATH"] == f"{lib}{os.pathsep}/opt/lib"
