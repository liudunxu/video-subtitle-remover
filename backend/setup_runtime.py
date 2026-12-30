"""安装、离线诊断和部署命令。首次安装只能依赖标准库。"""
import argparse
import http.client
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_DEVICES = ("cpu", "cuda12", "macos")


def _error(message):
    print(message, file=sys.stderr)
    return 1


def default_work_dir():
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "vsr"


def _output(*args):
    return subprocess.check_output(args, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=15, text=True, errors="replace")


def _device():
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "macos"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if (sys.platform == "linux" and platform.machine() == "x86_64"
            and visible not in ("", "-1", "none")
            and os.environ.get("NVIDIA_VISIBLE_DEVICES", "all") not in ("", "none", "void")):
        try:
            if any(line.startswith("GPU ") for line in _output("nvidia-smi", "-L").splitlines()):
                return "cuda12"
        except (OSError, subprocess.SubprocessError):
            pass
    return "cpu"


def _media_tools(ffmpeg="ffmpeg", ffprobe="ffprobe"):
    try:
        encoders = _output(ffmpeg, "-hide_banner", "-encoders").split()
        _output(ffprobe, "-version")
        if "libx264" in encoders:
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    _error("需要带 libx264 的 FFmpeg 和 ffprobe。请运行 brew install ffmpeg 或 sudo apt-get install ffmpeg。")
    return False


def _checkout():
    return (_ROOT / ".git").exists() and (_ROOT / "pyproject.toml").is_file()


def _install(device):
    if not _checkout() or os.name != "posix":
        return _error("请在 Linux 或 macOS 的 VSR Git 源码仓库执行 bash install.sh，详见 docs/deployment.md。")
    if not shutil.which("uv"):
        return _error("请先安装 uv 并加入 PATH，见 https://docs.astral.sh/uv/getting-started/installation/。")
    if not _media_tools():
        return 1
    venv = _ROOT / ".venv"
    if venv.is_symlink() or (venv.exists() and not (venv / "pyvenv.cfg").is_file()):
        return _error("请使用独立的仓库目录，当前 .venv 不是普通虚拟环境。")
    if (venv / ".vsr-device").is_symlink():
        return _error("安装记录 .venv/.vsr-device 不能是符号链接。")
    if device == "auto":
        device = _device()
    if device == "cuda12" and (sys.platform != "linux" or platform.machine() != "x86_64"):
        return _error("自动安装 CUDA 12.6 仅支持 Linux x86_64。")
    if device == "macos" and sys.platform != "darwin":
        return _error("macos 依赖组仅适用于 macOS。")
    print(f"安装 {device} 依赖到 {venv}", flush=True)
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env["UV_PROJECT_ENVIRONMENT"] = str(venv)
    cmd = ["uv", "sync", "--no-dev", "--extra", device]
    if not venv.exists():
        cmd += ["--python", "3.12"]
    try:
        subprocess.run(cmd, cwd=_ROOT, env=env, check=True)
        (venv / ".vsr-device").write_text(device)
        strict = ["--require-gpu"] if device == "cuda12" else []
        subprocess.run([str(venv / "bin/vsr"), "doctor", *strict], cwd=_ROOT, env=env, check=True)
    except (OSError, subprocess.SubprocessError):
        return _error(f"安装或自检未通过。修复上方问题后执行 bash install.sh --device {device} 重试。")
    print(f"请在 {_ROOT} 执行 .venv/bin/vsr serve，再打开 http://127.0.0.1:6006/ui/")
    return 0


def _update(args):
    if not _checkout():
        return _error("vsr update 仅适用于 Git 源码安装。其他安装方式请使用原包管理器升级。")
    marker = _ROOT / ".venv/.vsr-device"
    device = marker.read_text().strip() if marker.is_file() else ""
    if device not in _DEVICES:
        return _error("当前仓库缺少安装记录。请先运行 bash install.sh 并选择对应的 --device。")
    if not shutil.which("uv") or not _media_tools():
        return _error("请先确认 uv、FFmpeg 和 ffprobe 可用，代码尚未更新。")

    def git(*argv):
        return _output("git", "-C", str(_ROOT), *argv).strip()

    try:
        if git("status", "--porcelain"):
            return _error("工作区有改动，请先保存本地变更。未执行更新。")
        git("symbolic-ref", "-q", "HEAD")
        git("rev-parse", "--verify", "@{upstream}")
        old = git("rev-parse", "HEAD")
        print(f"更新前提交 {old}，依赖组 {device}", flush=True)
        subprocess.run(["git", "-C", str(_ROOT), "pull", "--ff-only"], check=True,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"更新后提交 {git('rev-parse', 'HEAD')}")
    except (OSError, subprocess.SubprocessError):
        return _error("Git 更新失败。请确认分支跟踪上游、网络可用且可快进合并。")
    if _install(device):
        return _error(f"代码已更新。可在仓库执行 git switch --detach {old} 再运行 bash install.sh --device {device} 回退。")
    return 0


def _frameworks(require_gpu):
    import torch

    from backend.config import config
    from backend.tools.hardware_accelerator import available_memory, cpu_thread_limit

    enabled = config.hardwareAcceleration.value
    cuda = enabled and torch.cuda.is_available()
    mps = enabled and torch.backends.mps.is_available()
    device = "cuda" if cuda else "mps" if mps else "cpu"
    torch.ones(1, device=device).sum().item()
    print(f"Torch {torch.__version__} 使用 {device}，CPU 线程上限 {cpu_thread_limit()}", flush=True)
    for name in ["cpu"] + ([device] if device != "cpu" else []):
        free = available_memory(name)
        if free is not None:
            print(f"{name} 可用内存 {free / 2**30:.1f} GiB")

    print("检查 Paddle 和 PaddleOCR，首次加载可能较慢…", flush=True)
    import paddle

    paddle_cuda = enabled and paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    paddle.set_device("gpu:0" if paddle_cuda else "cpu")
    paddle.ones([1]).sum().item()
    print(f"Paddle {paddle.__version__} 使用 {paddle.get_device()}")
    if require_gpu:
        if not cuda or not paddle_cuda:
            _error("Torch 和 Paddle 必须同时可用 CUDA。请检查 nvidia-smi、设备映射、硬件加速配置和 cuda12 依赖。")
            return False
        import onnxruntime

        if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            _error("ONNX Runtime 缺少 CUDAExecutionProvider。请重新安装 cuda12 依赖。")
            return False
        print("ONNX Runtime 已提供 CUDAExecutionProvider")
    import paddleocr  # noqa: F401
    import paddlex  # noqa: F401

    print("PaddleOCR 可导入")
    return True


def check_runtime(require_gpu=False):
    """检查当前环境，不下载权重、不执行模型推理。"""
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    print(f"Python {platform.python_version()} · {platform.system()} {platform.machine()}", flush=True)
    ok = True
    try:
        from backend.tools.ffmpeg_cli import FFmpegCLI

        ff = FFmpegCLI.instance()
        if _media_tools(ff.ffmpeg_path, ff.ffprobe_path):
            print("FFmpeg、ffprobe 和 libx264 可用")
        else:
            ok = False
    except (ImportError, OSError):
        _error("无法加载视频依赖。请检查 OpenCV 和系统动态库，见 docs/deployment.md。")
        ok = False
    try:
        work = Path(os.environ.get("VSR_API_WORK_DIR", default_work_dir()))
        parent = work.absolute()
        while not parent.exists():
            parent = parent.parent
        with tempfile.TemporaryFile(dir=parent):
            free = shutil.disk_usage(parent).free
            print(f"工作目录 {work}，磁盘可用 {free / 2**30:.1f} GiB")
    except OSError:
        _error("工作目录不可写。请检查 VSR_API_WORK_DIR 和可用空间。")
        ok = False
    try:
        from backend.model_store import status

        models = status()
        print("模型 " + "，".join(f"{k}={v}" for k, v in models.items()))
        if "missing" in models.values():
            print("缺少的模型首次使用时按需下载。离线运行前请用 vsr models download 预取。")
        if "invalid" in models.values():
            _error("模型文件异常。请用 vsr models list --verify 检查，再用 vsr models download 修复。")
            ok = False
    except (OSError, ImportError, ValueError, RuntimeError):
        _error("无法读取模型清单或缓存。请检查安装和 VSR_MODEL_DIR。")
        ok = False
    try:
        if not _frameworks(require_gpu):
            ok = False
    except (OSError, ImportError, ValueError, AttributeError, RuntimeError) as exc:
        _error(f"推理环境自检失败（{type(exc).__name__}）。请检查 Torch、Paddle、PaddleOCR 和硬件依赖。")
        ok = False
    return ok


def _deploy(args):
    if args.target == "vast":
        if not args.confirm:
            print("预览，未访问 Vast.ai。优先复用运行实例，或新租一台 GPU 主机，上限 $0.35/小时。"
                  "设置 VAST_API_KEY 和独立的 VSR_API_KEY 后，执行 vsr deploy vast --confirm 才会操作。")
            return 0
        if not _checkout():
            return _error("Vast.ai 部署请使用 VSR Git 源码安装，详见 docs/deployment.md。")
        key = os.environ.get("VSR_API_KEY", "").strip()
        account = os.environ.get("VAST_API_KEY", "").strip()
        if not key or not account or key == account:
            return _error("请设置两个独立的密钥 VAST_API_KEY 和 VSR_API_KEY。")
        from scripts import vast_ai_manager

        try:
            return vast_ai_manager.main(["start"], service_api_key=key)
        except (OSError, ValueError, RuntimeError):
            return _error("Vast.ai 请求失败。实例可能仍在计费，请先执行 python scripts/vast_ai_manager.py status。")

    from backend.cli import main

    host = "127.0.0.1"
    if args.target == "runpod":
        if not os.environ.get("VSR_API_KEY", "").strip():
            return _error("请先通过 RunPod Secret 设置 VSR_API_KEY。")
        host = "0.0.0.0"
        os.environ["VSR_REQUIRE_GPU"] = "1"
        os.environ.setdefault("VSR_API_WORK_DIR", "/workspace/video_subtitle_remover_api")
    return main(["serve", "--host", host, "--port", str(args.port)])


def _tunnel(args):
    key = os.environ.get("VSR_API_KEY", "").strip()
    if not key:
        return _error("请在服务和当前终端设置同一个 VSR_API_KEY，再开启公网隧道。")
    if not shutil.which("cloudflared"):
        return _error("请先安装 cloudflared，详见 docs/deployment.md。")

    def request(path, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=5)
        try:
            conn.request("GET", path, headers=headers or {})
            response = conn.getresponse()
            body = json.loads(response.read(65536))
            if not isinstance(body, dict):
                raise TypeError
            return response.status, body
        finally:
            conn.close()

    try:
        code, body = request("/health")
        if code != 200 or body.get("service") != "video_subtitle_remover_api" or not body.get("ok"):
            raise ValueError
        code, body = request("/api/capabilities")
        if code != 401 or body.get("error_code") != "UNAUTHORIZED":
            return _error("当前服务未启用 VSR 鉴权。请设置 VSR_API_KEY 后重启服务。")
        code, body = request("/api/capabilities", {"Authorization": f"Bearer {key}"})
        if code != 200 or not body.get("ok") or body.get("api_schema_version") != "vsr-removal-v1":
            return _error("服务鉴权失败。请核对 VSR_API_KEY。")
    except (OSError, http.client.HTTPException, TypeError, ValueError):
        return _error(f"无法验证本地服务。请先执行 vsr serve --port {args.port}。")
    env = os.environ.copy()
    env.pop("VSR_API_KEY", None)
    env.pop("VAST_API_KEY", None)
    print("将创建临时公网地址。按 Ctrl+C 关闭隧道。", flush=True)
    return subprocess.call(["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{args.port}"], env=env)


def _port(value):
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("端口必须在 1 到 65535 之间")
    return number


def add_parser(subparsers):
    install = subparsers.add_parser("install", help="自动选择并安装本机依赖")
    install.add_argument("--device", choices=["auto", *_DEVICES], default="auto")
    install.set_defaults(func=lambda args: _install(args.device))
    doctor = subparsers.add_parser("doctor", help="离线检查依赖、硬件、模型和磁盘")
    doctor.add_argument("--require-gpu", action="store_true", help="要求 NVIDIA CUDA 可用")
    doctor.set_defaults(func=lambda args: 0 if check_runtime(args.require_gpu) else 1)
    update = subparsers.add_parser("update", help="快进更新 Git 安装并同步原依赖组")
    update.set_defaults(func=_update)
    deploy = subparsers.add_parser("deploy", help="在本机或云平台部署服务")
    targets = deploy.add_subparsers(dest="target", required=True)
    targets.add_parser("local", help="在本机启动服务").add_argument("--port", type=_port, default=6006)
    targets.add_parser("runpod", help="在现有 Pod 启动 GPU 服务").add_argument("--port", type=_port, default=6006)
    vast = targets.add_parser("vast", allow_abbrev=False, help="预览 Vast.ai 租机计划")
    vast.add_argument("--confirm", action="store_true", help="确认复用或创建付费实例")
    deploy.set_defaults(func=_deploy)
    tunnel = subparsers.add_parser("tunnel", help="为已鉴权的本机服务创建临时 Cloudflare 公网地址")
    tunnel.add_argument("--port", type=_port, default=6006)
    tunnel.set_defaults(func=_tunnel)
