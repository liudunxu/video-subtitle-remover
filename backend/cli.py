"""Single entry point for the local tools and the HTTP service."""
import argparse
import os
import shutil
import site
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from backend import model_store, setup_runtime


def _load_nvidia_libs():
    # The dynamic linker reads LD_LIBRARY_PATH at process startup.
    if sys.platform != "linux":
        return
    libs = [str(lib) for base in site.getsitepackages()
            for lib in sorted((Path(base) / "nvidia").glob("*/lib")) if lib.is_dir()]
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    paths = os.pathsep.join(dict.fromkeys(libs + (existing.split(os.pathsep) if existing else [])))
    if libs and paths != existing:
        os.environ["LD_LIBRARY_PATH"] = paths
        os.execv(sys.executable, [sys.executable, "-m", "backend.cli", *sys.argv[1:]])


def _serve(args):
    if os.name == "nt":
        return setup_runtime._error("HTTP 服务需要文件锁，请在 WSL2 或 Docker 中启动。")
    if args.host not in ("127.0.0.1", "localhost") and not os.environ.get("VSR_API_KEY", "").strip():
        return setup_runtime._error("对外监听请先设置 VSR_API_KEY，或使用 --host 127.0.0.1。")
    os.environ.setdefault("VSR_API_WORK_DIR", str(setup_runtime.default_work_dir()))
    if os.environ.get("VSR_REQUIRE_GPU") == "1" and not setup_runtime.check_runtime(require_gpu=True):
        return 1

    import api

    host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"字幕擦除工作台 http://{host}:{args.port}/ui/", flush=True)
    original = os.umask(0o077)
    try:
        api.main(["--host", args.host, "--port", str(args.port)])
    finally:
        os.umask(original)
    return 0


def _link_or_copy(source, target):
    try:
        os.link(source, target)
    except FileExistsError:
        raise
    except OSError:
        # External drives and network shares may not support hard links.
        with source.open("rb") as src, target.open("xb") as dst:
            try:
                shutil.copyfileobj(src, dst, 1024 * 1024)
                dst.flush()
            except BaseException:
                dst.close()
                target.unlink(missing_ok=True)
                raise


def _remove(args):
    import api

    source = args.input.expanduser().resolve()
    if not source.is_file():
        return setup_runtime._error("找不到输入视频，请检查文件路径。")
    suffix = "_preview.mp4" if args.preview else "_no_sub.mp4"
    output = args.output.expanduser().absolute() if args.output else source.with_name(source.stem + suffix)
    if output.suffix.lower() != ".mp4":
        return setup_runtime._error("输出文件需要使用 .mp4 扩展名。")
    if output.exists() or output.is_symlink():
        return setup_runtime._error("输出已存在，请用 -o 指定新的文件名。")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".vsr-") as tmp:
        directory = Path(tmp)
        video = directory / "source.mp4"
        _link_or_copy(source, video)
        payload = {"_uploaded_video_path": str(video), "preset": args.preset, "preview": args.preview}
        if args.area:
            payload["sub_area"] = args.area
        job_id = uuid.uuid4().hex
        try:
            with api.job_scope():
                result = api._process_removal(payload, job_id, directory, time.time(), job_id,
                                              lambda job, name: name)
        except api.RequestError as exc:
            return setup_runtime._error(exc.message)
        _link_or_copy(directory / result["filename"], output)
        if result.get("processing", {}).get("skipped_reason") == "no_editable_glyphs":
            print("未找到可擦除的字形，本次保留原画面。")
    print(f"已保存 {output}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vsr", description="视频字幕擦除")
    commands = parser.add_subparsers(dest="command", required=True)
    setup_runtime.add_parser(commands)
    model_store.add_parser(commands)
    serve = commands.add_parser("serve", help="启动网页工作台和 HTTP API")
    serve.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    serve.add_argument("--port", type=setup_runtime._port, default=os.environ.get("PORT", "6006"))
    serve.set_defaults(func=_serve)
    remove = commands.add_parser("remove", help="直接处理本地视频")
    remove.add_argument("input", type=Path, help="源视频")
    remove.add_argument("-o", "--output", type=Path, help="输出 MP4 文件，拒绝覆盖")
    remove.add_argument("--area", nargs=4, type=int, metavar=("YMIN", "YMAX", "XMIN", "XMAX"),
                        help="字幕区域像素坐标，默认自动定位")
    remove.add_argument("--preset", choices=["fast", "balanced", "fine"], default="balanced")
    remove.add_argument("--preview", action="store_true", help="仅处理最多 3 秒的静音预览")
    remove.set_defaults(func=_remove)
    args = parser.parse_args(argv)
    if argv is None and args.command in {"serve", "doctor", "deploy", "remove"}:
        _load_nvidia_libs()
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except model_store.ModelError as exc:
        return setup_runtime._error(str(exc))
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        return setup_runtime._error(f"操作失败 ({type(exc).__name__})，请检查文件权限和可用空间，并运行 vsr doctor。")


if __name__ == "__main__":
    raise SystemExit(main())
