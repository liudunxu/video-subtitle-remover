"""Deployment guardrails without contacting cloud APIs or exposing a port."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from backend import cli
from backend import setup_runtime as setup
from scripts import vast_ai_manager as vast


def run(*argv):
    parser = argparse.ArgumentParser()
    setup.add_parser(parser.add_subparsers(required=True))
    args = parser.parse_args(argv)
    return args.func(args)


def test_device_selection_respects_hidden_gpu_and_driver_failure(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(setup.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(setup, "_output", Mock(return_value="GPU 0: RTX 3090"))
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert setup._device() == "cuda12"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert setup._device() == "cpu"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    setup._output.side_effect = FileNotFoundError
    assert setup._device() == "cpu"
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(setup.platform, "machine", lambda: "arm64")
    assert setup._device() == "macos"


def test_install_checks_media_before_sync_and_uses_local_env(monkeypatch, tmp_path):
    monkeypatch.setattr(setup, "_ROOT", tmp_path)
    monkeypatch.setattr(setup.shutil, "which", lambda tool: tool)
    monkeypatch.setattr(setup, "_output", Mock(return_value="libx264rgb"))
    monkeypatch.setattr(subprocess, "run", Mock())
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(setup.platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/other-project")
    monkeypatch.setenv("VIRTUAL_ENV", "/other-project")
    (tmp_path / ".git").mkdir()
    (tmp_path / "pyproject.toml").touch()
    assert run("install", "--device", "cuda12") == 1
    subprocess.run.assert_not_called()
    setup._output.return_value = "V..... libx264 H.264"
    venv = tmp_path / ".venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").touch()
    assert run("install", "--device", "cuda12") == 0
    sync, doctor = subprocess.run.call_args_list
    assert sync.args[0] == ["uv", "sync", "--no-dev", "--extra", "cuda12"]
    assert "VIRTUAL_ENV" not in sync.kwargs["env"]
    assert sync.kwargs["env"]["UV_PROJECT_ENVIRONMENT"] == str(venv)
    assert doctor.args[0] == [str(venv / "bin/vsr"), "doctor", "--require-gpu"]
    assert (venv / ".vsr-device").read_text() == "cuda12"


def git(cwd, *argv):
    subprocess.run(["git", "-c", "user.name=VSR", "-c", "user.email=local@example.invalid",
                    "-c", "commit.gpgsign=false", "-C", str(cwd), *argv], check=True)


@pytest.fixture
def upstream(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    source = tmp_path / "source"
    git(tmp_path, "init", "-b", "main", "source")
    (source / "pyproject.toml").write_text("first")
    (source / ".gitignore").write_text(".venv/\n")
    git(source, "add", ".")
    git(source, "commit", "-m", "first")
    return source


@pytest.mark.skipif(os.name != "posix", reason="Bash installer")
def test_installer_skips_weights_and_refuses_existing_directory(monkeypatch, tmp_path, upstream):
    for folder in ("backend/models", "backend/ffmpeg", "design", "test", "tests"):
        (upstream / folder).mkdir(parents=True)
        (upstream / folder / "sample").touch()
    git(upstream, "add", ".")
    git(upstream, "commit", "-m", "assets")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{upstream.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://github.com/liudunxu/video-subtitle-remover.git")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\ntest "$*" = "run --no-project --python 3.12 -m backend.cli install --device cpu"\n')
    uv.chmod(0o755)
    script = (setup._ROOT / "install.sh").read_bytes()
    cmd = ["bash", "-s", "--", "--device", "cpu"]
    subprocess.run(cmd, cwd=tmp_path, input=script, check=True)
    assert [p.relative_to(tmp_path / "vsr").as_posix() for p in (tmp_path / "vsr").rglob("sample")] == ["tests/sample"]
    assert subprocess.run(cmd, cwd=tmp_path, input=script, check=False).returncode == 1


def test_update_needs_clean_tracking_checkout_and_preserves_device(monkeypatch, tmp_path, upstream):
    source, project = upstream, tmp_path / "project"
    git(tmp_path, "clone", "source", "project")
    (source / "pyproject.toml").write_text("second")
    git(source, "commit", "-am", "second")
    monkeypatch.setattr(setup, "_ROOT", project)
    monkeypatch.setattr(setup, "_media_tools", lambda: True)
    monkeypatch.setattr(setup.shutil, "which", lambda tool: tool)
    monkeypatch.setattr(setup, "_install", Mock(return_value=0))
    (project / ".venv").mkdir()
    (project / ".venv/.vsr-device").write_text("cpu")
    local = project / "changes.txt"
    local.write_text("keep")
    assert run("update") == 1
    assert local.read_text() == "keep"
    assert (project / "pyproject.toml").read_text() == "first"
    setup._install.assert_not_called()
    local.unlink()
    assert run("update") == 0
    assert (project / "pyproject.toml").read_text() == "second"
    setup._install.assert_called_once_with("cpu")
    git(project, "switch", "--detach")
    assert run("update") == 1


def test_doctor_is_offline_and_rejects_invalid_models(monkeypatch, tmp_path):
    monkeypatch.setenv("VSR_API_WORK_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(setup, "_frameworks", Mock(return_value=True))
    monkeypatch.setattr(setup, "_media_tools", lambda *args: True)
    monkeypatch.setattr(cli.model_store, "status", lambda: {"ocr": "missing"})
    assert run("doctor") == 0
    assert not (tmp_path / "jobs").exists()
    monkeypatch.setattr(cli.model_store, "status", lambda: {"ocr": "invalid"})
    assert run("doctor", "--require-gpu") == 1
    setup._frameworks.assert_called_with(True)


def test_strict_gpu_requires_both_frameworks_and_onnx(monkeypatch):
    from backend.config import config

    monkeypatch.setattr(config.hardwareAcceleration, "value", True)
    torch, paddle, ort = Mock(__version__="1"), Mock(__version__="2"), Mock()
    hw = Mock(available_memory=Mock(return_value=None))
    for name, lib in [("torch", torch), ("paddle", paddle), ("onnxruntime", ort), ("paddleocr", Mock()),
                      ("paddlex", Mock()), ("backend.tools.hardware_accelerator", hw)]:
        monkeypatch.setitem(sys.modules, name, lib)
    torch.cuda.is_available.return_value = True
    paddle.device.is_compiled_with_cuda.return_value = True
    paddle.device.cuda.device_count.return_value = 0
    assert not setup._frameworks(True)
    paddle.device.cuda.device_count.return_value = 1
    ort.get_available_providers.return_value = ["CPUExecutionProvider"]
    assert not setup._frameworks(True)
    ort.get_available_providers.return_value += ["CUDAExecutionProvider"]
    assert setup._frameworks(True)
    paddle.set_device.assert_called_with("gpu:0")
    torch.ones.assert_called_with(1, device="cuda")


def test_deploy_local_and_runpod_use_serve(monkeypatch):
    monkeypatch.setattr(cli, "main", Mock(return_value=0))
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("VSR_API_KEY", raising=False)
    monkeypatch.delenv("VSR_API_WORK_DIR", raising=False)
    monkeypatch.delenv("VSR_REQUIRE_GPU", raising=False)
    assert run("deploy", "runpod") == 1
    cli.main.assert_not_called()
    assert run("deploy", "local", "--port", "7000") == 0
    cli.main.assert_called_once_with(["serve", "--host", "127.0.0.1", "--port", "7000"])
    monkeypatch.setenv("VSR_API_KEY", "example")
    assert run("deploy", "runpod") == 0
    cli.main.assert_called_with(["serve", "--host", "0.0.0.0", "--port", "6006"])
    assert os.environ["VSR_REQUIRE_GPU"] == "1"
    assert os.environ["VSR_API_WORK_DIR"].startswith("/workspace/")


def test_vast_needs_explicit_confirmation_and_separate_keys(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(setup, "_checkout", lambda: True)
    monkeypatch.setenv("VAST_API_KEY", "account-secret")
    monkeypatch.setenv("VSR_API_KEY", "account-secret")
    monkeypatch.setattr(vast, "list_instances", Mock(return_value=[]))
    monkeypatch.setattr(vast, "latest_digest", Mock(return_value="sha256:test"))
    monkeypatch.setattr(vast, "KNOWN_GOOD_FILE", str(tmp_path / "known-good.json"))
    monkeypatch.setattr(vast, "_verify_instance", Mock())
    monkeypatch.setattr(vast, "create_instance", Mock(return_value={"new_contract": 1}))
    monkeypatch.setattr(vast.requests.sessions.Session, "request", Mock(side_effect=AssertionError("network")))
    assert run("deploy", "vast") == 0
    with pytest.raises(SystemExit):
        run("deploy", "vast", "--conf")
    assert run("deploy", "vast", "--confirm") == 1
    vast.list_instances.assert_not_called()
    monkeypatch.setenv("VSR_API_KEY", "service-secret")
    offer = {"id": 1, "gpu_name": "RTX 3090 Ti", "num_gpus": 1, "gpu_ram": 24576, "verification": "verified",
             "direct_port_count": 1, "disk_space": 90, "geolocation": "Tokyo, JP", "dph_total": 0.35, "machine_id": 91}
    monkeypatch.setattr(vast.requests, "post", Mock(return_value=Mock(json=Mock(return_value={"offers": [offer]}))))
    assert run("deploy", "vast", "--confirm") == 0
    assert vast.requests.post.call_args.kwargs["json"]["dph_total"]["lte"] == 0.35
    assert vast.create_instance.call_args.kwargs["env"]["VSR_API_KEY"] == "service-secret"
    assert "VSR_API_KEY" not in vast.REQUIRED_ENV
    out, err = capsys.readouterr()
    assert "secret" not in out + err + Path(vast.KNOWN_GOOD_FILE).read_text()


@pytest.mark.parametrize("anonymous,auth,expected", [(200, 200, 1), (302, 200, 1), (401, 401, 1), (401, 200, 0)])
def test_tunnel_checks_local_auth_before_opening(monkeypatch, anonymous, auth, expected):
    def response(status, data):
        return Mock(status=status, read=Mock(return_value=json.dumps(data).encode()))

    monkeypatch.setenv("VSR_API_KEY", "key")
    monkeypatch.setattr(setup.shutil, "which", lambda tool: tool)
    monkeypatch.setattr(subprocess, "call", Mock(return_value=0))
    http = Mock()
    http.return_value.getresponse.side_effect = [
        response(200, {"service": "video_subtitle_remover_api", "ok": True}),
        response(anonymous, {"error_code": "UNAUTHORIZED"}),
        response(auth, {"ok": True, "api_schema_version": "vsr-removal-v1"}),
    ]
    monkeypatch.setattr(setup.http.client, "HTTPConnection", http)
    assert run("tunnel", "--port", "8000") == expected
    assert all(c == call("127.0.0.1", 8000, timeout=5) for c in http.call_args_list)
    if anonymous != 401:
        assert http.call_count == 2
    if expected:
        subprocess.call.assert_not_called()
    else:
        assert subprocess.call.call_args.args[0][-1] == "http://127.0.0.1:8000"
        assert "VSR_API_KEY" not in subprocess.call.call_args.kwargs["env"]
