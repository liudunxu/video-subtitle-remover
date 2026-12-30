"""调用 VSR 异步 API。可通过环境变量 VSR_API_KEY 提供 Bearer 密钥。"""
import argparse
import http.client
import json
import os
import re
import shutil
import sys
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit


CHUNK = 1024 * 1024
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,64}")
STRONG_ETAG = re.compile(r'"[!#-~]*"')


class ClientError(Exception):
    """Only include safe diagnostic fields in messages printed by the CLI."""


def error_code(data):
    if not isinstance(data, dict):
        return "UNKNOWN"
    code = data.get("error_code") or data.get("code")
    return code if isinstance(code, str) and re.fullmatch(r"[A-Z0-9_]{1,64}", code) else "UNKNOWN"


def partial_paths(output):
    return output.with_name(output.name + ".part"), output.with_name(output.name + ".part.json")


class Client:
    def __init__(self, base_url):
        self.base = urlsplit(base_url)
        if (self.base.scheme not in ("http", "https") or not self.base.hostname
                or self.base.username is not None or self.base.query or self.base.fragment):
            raise ClientError("请提供不含凭据、查询参数和片段的 HTTP(S) 服务地址")
        self.headers = {}
        key = os.getenv("VSR_API_KEY", "").strip()
        if key:
            self.headers["Authorization"] = "Bearer " + key

    @contextmanager
    def request(self, path, headers=None, body=None, timeout=60):
        # Never follow a redirect with the caller's credentials or video.
        connection = http.client.HTTPSConnection if self.base.scheme == "https" else http.client.HTTPConnection
        with closing(connection(self.base.hostname, self.base.port, timeout=timeout)) as conn:
            try:
                conn.request("POST" if body is not None else "GET", self.base.path.rstrip("/") + path,
                             body=body, headers={**self.headers, **(headers or {})})
            except (BrokenPipeError, ConnectionResetError):
                # A server can reject an oversized upload before consuming its body.
                if body is None:
                    raise
            with conn.getresponse() as response:
                if not 200 <= response.status < 300:
                    try:
                        data = json.loads(response.read(65536))
                    except ValueError:
                        data = {}
                    wait = response.getheader("Retry-After", "")
                    hint = f"，至少等待 {wait} 秒" if wait.isdecimal() else ""
                    raise ClientError(f"HTTP {response.status} {error_code(data)}{hint}")
                yield response

    def json(self, path, **kwargs):
        with self.request(path, **kwargs) as response:
            data = json.loads(response.read(CHUNK))
            if not isinstance(data, dict) or data.get("ok") is not True:
                raise ClientError("无效的 API 响应")
            return data, response.getheader("Retry-After", "2")

    def submit(self, source, job, payload):
        boundary = uuid.uuid4().hex
        prefix = b""
        if payload is not None:
            prefix = (f'--{boundary}\r\nContent-Disposition: form-data; name="payload"\r\n\r\n'
                      f'{payload}\r\n').encode()
        prefix += (f'--{boundary}\r\nContent-Disposition: form-data; name="video"; filename="input.mp4"\r\n'
                   'Content-Type: application/octet-stream\r\n\r\n').encode()
        suffix = f"\r\n--{boundary}--\r\n".encode()
        with source.open("rb") as video:
            size = os.fstat(video.fileno()).st_size

            def chunks():
                yield prefix
                remaining = size
                while remaining:
                    chunk = video.read(min(CHUNK, remaining))
                    if not chunk:
                        raise ClientError("上传期间输入文件被截断")
                    remaining -= len(chunk)
                    yield chunk
                yield suffix

            return self.json("/api/jobs/remove-subtitle", body=chunks(), headers={
                "X-Job-Id": job,
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(prefix) + size + len(suffix)),
            })

    def download(self, path, output, job, store):
        if not isinstance(path, str) or not re.fullmatch(rf"/download/{job}/[A-Za-z0-9_-][A-Za-z0-9._-]*", path):
            raise ClientError("下载地址与任务不匹配")
        part, meta = partial_paths(output)
        for temp in (part, meta):
            if temp.is_symlink() or (temp.exists() and (not temp.is_file() or temp.stat().st_nlink != 1)):
                raise ClientError("临时文件须为独立的普通文件，不能使用软链接或硬链接")
        identity = [store, job, path.rsplit("/", 1)[1]]
        headers = {}
        offset = 0
        saved = None
        if part.is_file() and meta.is_file():
            try:
                saved = json.loads(meta.read_text("utf-8"))
            except ValueError:
                pass
            size = part.stat().st_size
            if (isinstance(saved, dict) and saved.get("identity") == identity
                    and isinstance(saved.get("size"), int) and 0 < size < saved["size"]
                    and isinstance(saved.get("etag"), str) and STRONG_ETAG.fullmatch(saved["etag"])):
                offset = size
                headers = {"Range": f"bytes={offset}-", "If-Range": saved["etag"]}

        with self.request(path, headers) as response:
            length = int(response.getheader("Content-Length", "0"))
            etag = response.getheader("ETag", "")
            if length <= 0 or response.getheader("Content-Encoding", "identity") != "identity":
                raise ClientError("下载响应缺少有效长度或使用了不支持的编码")
            if response.status == 206:
                total = offset + length
                if (not offset or etag != saved["etag"] or total != saved["size"]
                        or response.getheader("Content-Range") != f"bytes {offset}-{total-1}/{total}"):
                    raise ClientError("续传响应的 ETag 或 Content-Range 不匹配")
            elif response.status == 200:
                offset = 0
            else:
                raise ClientError("无效的下载状态")
            with part.open("ab" if offset else "wb") as stream:
                if not offset:
                    meta.write_text(json.dumps({"identity": identity, "etag": etag, "size": length}), "utf-8")
                shutil.copyfileobj(response, stream, CHUNK)
                if stream.tell() != offset + length:
                    raise ClientError("下载不完整，保留部分文件供下次恢复")
        part.replace(output)
        meta.unlink(missing_ok=True)


def run(args):
    client = Client(args.base_url)
    if args.input:
        if not args.input.is_file() or args.input.stat().st_size == 0:
            raise ClientError("请输入非空视频文件")
        if any(path.exists() and args.input.samefile(path) for path in (args.output, *partial_paths(args.output))):
            raise ClientError("输入和输出不能指向同一文件")
        if args.payload is not None and not isinstance(json.loads(args.payload), dict):
            raise ClientError("--payload 须为 JSON 对象")
        caps, _ = client.json("/api/capabilities")
        if not isinstance(caps.get("features"), dict) or caps["features"].get("async_jobs") is not True:
            raise ClientError("服务未启用异步任务")
        job, store = uuid.uuid4().hex, caps.get("job_store_id")
    else:
        job, store = args.job_id, args.store_id
    if not all(isinstance(value, str) and IDENTIFIER.fullmatch(value) for value in (job, store)):
        raise ClientError("无效的任务或工作目录标识")
    print(f"--job-id {job} --store-id {store}", flush=True)
    client.headers["X-Job-Store-Id"] = store
    path = "/api/jobs/" + job
    result = client.submit(args.input, job, args.payload) if args.input else None
    deadline = time.monotonic() + args.timeout
    while True:
        if result is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ClientError("轮询超时，请用原 ID 恢复查询")
            result = client.json(path, timeout=min(remaining, 60))
        state, retry = result
        if state.get("job_id") != job or state.get("job_store_id") != store:
            raise ClientError("任务或工作目录标识不匹配")
        status = state.get("status")
        if status in ("failed", "unknown"):
            raise ClientError(f"{status} {error_code(state.get('error'))}")
        if status == "succeeded" and state.get("done") is True:
            processing = state.get("processing")
            if isinstance(processing, dict) and processing.get("skipped_reason") == "no_editable_glyphs":
                print("未找到可编辑字形，下载的是原片副本", file=sys.stderr)
            client.download(state.get("download_url"), args.output, job, store)
            return
        if status not in ("receiving", "queued", "running") or state.get("done") is not False:
            raise ClientError("无效的异步任务状态")
        delay = int(retry)
        if time.monotonic() + delay >= deadline:
            raise ClientError("轮询超时，请用原 ID 恢复查询")
        time.sleep(delay)
        result = None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:6006")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="上传本地视频并创建任务")
    source.add_argument("--job-id", help="恢复查询原任务，不再上传")
    parser.add_argument("--store-id", help="恢复时指定原工作目录标识")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--payload", help="上传时附加的 JSON 对象，默认使用服务端配置")
    parser.add_argument("--timeout", type=int, default=3600, help="轮询超时秒数，默认 3600")
    args = parser.parse_args(argv)
    if args.timeout <= 0 or bool(args.job_id) != bool(args.store_id) or (args.job_id and args.payload is not None):
        parser.error("超时须为正数。恢复时须同时指定 --job-id 和 --store-id，且不能传 --payload")
    try:
        run(args)
    except ClientError as exc:
        parser.exit(1, f"{exc}\n")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        parser.exit(1, f"{type(exc).__name__}，请检查参数、网络和文件，已提交任务请用原 ID 恢复查询\n")


if __name__ == "__main__":
    main()
