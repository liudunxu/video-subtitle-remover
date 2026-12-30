"""Pinned model files shared by the CLI, HTTP service and offline installs."""
import errno
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from backend.job_control import check_cancelled

_MANIFEST = json.loads(Path(__file__).with_name('model_manifest.json').read_text('utf-8'))
_REVISION = _MANIFEST['revision']
_MODELS = _MANIFEST['models']
_BUNDLED = Path(__file__).with_name('models')
_ORIGIN = f'https://raw.githubusercontent.com/liudunxu/video-subtitle-remover/{_REVISION}/backend/models'
_CHUNK = 1024 * 1024


class ModelError(RuntimeError):
    pass


def _cache(name):
    default = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'vsr' / 'models'
    root = Path(os.environ.get('VSR_MODEL_DIR') or default).expanduser().resolve()
    directory = root / _REVISION / _MODELS[name]['directory']
    if directory.resolve() != directory:
        raise ModelError('模型缓存子目录不能是符号链接')
    return directory


@lru_cache(maxsize=64)
def _sha256(files):
    digest = hashlib.sha256()
    for path, *_ in files:
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(_CHUNK), b''):
                check_cancelled()
                digest.update(block)
    return digest.hexdigest()


def _file_state(path, spec, verify=True, *, split=False):
    pieces = {path.name: spec['size']}
    if split and 'parts' in spec and not path.exists() and not path.is_symlink():
        pieces = spec['parts']
    files = []
    for filename, size in pieces.items():
        source = path.parent / filename
        if source.is_symlink():
            return 'invalid'
        if not source.is_file():
            return 'invalid' if source.exists() else 'missing'
        info = source.stat()
        if info.st_size != size:
            return 'invalid'
        # A replaced file must not inherit a previous integrity check.
        files.append((source, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, size))
    if verify and _sha256(tuple(files)) != spec['sha256']:
        return 'invalid'
    return 'ready'


def _state(name, directory, verify=True, *, split=False):
    states = {_file_state(directory / file, spec, verify, split=split)
              for file, spec in _MODELS[name]['files'].items()}
    if 'invalid' in states:
        return 'invalid'
    return 'missing' if 'missing' in states else 'ready'


def status(verify=False):
    """Only inspect local files. A complete set of bundled parts is usable."""
    result = {}
    for name, model in _MODELS.items():
        bundled = _state(name, _BUNDLED / model['directory'], verify, split=True)
        if bundled == 'ready':
            result[name] = 'bundled'
        else:
            cache = _state(name, _cache(name), verify)
            if cache == 'ready':
                result[name] = 'cached'
            else:
                result[name] = 'invalid' if 'invalid' in (bundled, cache) else 'missing'
    return result


@contextmanager
def _locked(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = directory / '.lock'
    if lock.is_symlink():
        raise ModelError('模型锁文件不能是符号链接')
    with lock.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def _fetch(relative, size, offset, source):
    if source is not None:
        return (source / relative).open('rb')
    base = (os.environ.get('VSR_MODEL_BASE_URL') or _ORIGIN).rstrip('/')
    parsed = urlsplit(base)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
        raise ModelError('VSR_MODEL_BASE_URL 必须是无凭据、参数及片段的 HTTPS 地址')
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    response = urlopen(Request(f'{base}/{relative}', headers=headers), timeout=60)
    if response.status == 206 and response.headers.get('Content-Range') == f'bytes {offset}-{size-1}/{size}':
        return response
    if response.status == 200:
        return response
    response.close()
    raise ModelError('模型下载响应的字节范围不匹配')


def _install_file(directory, folder, file, spec, source):
    target = directory / file
    part = directory / (file + '.part')
    if part.is_symlink() or (part.exists() and (not part.is_file() or part.stat().st_nlink != 1)):
        raise ModelError('模型临时文件必须是独立的普通文件')
    pieces = spec.get('parts', {file: spec['size']})
    if source is not None and (source / folder / file).is_file():
        pieces = {file: spec['size']}
    # Write split weights directly into one partial file, including on resume.
    with part.open('r+b' if part.exists() else 'xb') as stream:
        if source is None and part.stat().st_size <= spec['size']:
            stream.seek(0, os.SEEK_END)
        else:
            stream.truncate(0)
        start = 0
        for piece, size in pieces.items():
            offset = stream.tell() - start
            if offset < size:
                check_cancelled()
                with _fetch(f'{folder}/{piece}', size, offset, source) as response:
                    if getattr(response, 'status', 200) == 200:
                        # A mirror may ignore Range. Restart only the current piece.
                        stream.seek(start)
                        stream.truncate()
                        offset = 0
                    remaining = size - offset
                    while remaining:
                        check_cancelled()
                        data = response.read(min(_CHUNK, remaining))
                        if not data:
                            raise ModelError('模型下载未完成，重新执行可续传')
                        stream.write(data)
                        remaining -= len(data)
                    if response.read(1):
                        stream.truncate(start)
                        raise ModelError('模型文件超过预期长度')
            start += size
    if _file_state(part, spec) != 'ready':
        part.unlink()
        raise ModelError(f'{file} 校验失败，请检查来源后重试')
    part.replace(target)


def ensure(name, *, source=None):
    """Resolve trusted bundled files first, otherwise install just the requested model."""
    model = _MODELS[name]
    if source is None:
        bundled = _BUNDLED / model['directory']
        for file, spec in model['files'].items():
            if 'parts' in spec and not (bundled / file).exists() and (bundled / 'fs_manifest.csv').is_file():
                from backend.tools.common_tools import merge_big_file_if_not_exists

                try:
                    merge_big_file_if_not_exists(bundled, file)
                except OSError as exc:
                    if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM, errno.ENOENT):
                        raise
        if _state(name, bundled) == 'ready':
            return bundled
        # Read-only checkouts can assemble bundled parts in the writable cache.
        if any('parts' in spec for spec in model['files'].values()) and _state(name, bundled, split=True) == 'ready':
            source = _BUNDLED
    directory = _cache(name)
    if _state(name, directory) != 'ready':
        if source is None and os.environ.get('VSR_OFFLINE') == '1':
            raise ModelError(f'离线模式缺少可用的 {name}，请运行 vsr models download {name} --from-dir PATH')
        with _locked(directory):
            for file, spec in model['files'].items():
                if _file_state(directory / file, spec) == 'ready':
                    continue
                print(f'准备模型 {name} / {file}', file=sys.stderr, flush=True)
                try:
                    _install_file(directory, model['directory'], file, spec, source)
                except (OSError, HTTPException, ValueError) as exc:
                    raise ModelError(f'{name} 安装失败 ({type(exc).__name__})，请检查网络、目录和空间') from None
    return directory


def _run(args):
    try:
        if args.action == 'list':
            states = status(args.verify)
            for name, state in states.items():
                size = sum(f['size'] for f in _MODELS[name]['files'].values())
                print(f'{name:<12} {size / 2**20:6.1f} MiB  {state}')
            return int('invalid' in states.values())
        for name in _MODELS if args.model == 'all' else [args.model]:
            if args.action == 'download':
                ensure(name, source=args.from_dir)
                print(f'{name} 已就绪')
            else:
                directory = _cache(name)
                if directory.is_dir():
                    with _locked(directory):
                        for file in _MODELS[name]['files']:
                            for suffix in ('', '.part'):
                                (directory / (file + suffix)).unlink(missing_ok=True)
                print(f'{name} 缓存已清理')
        return 0
    except (OSError, ModelError) as exc:
        print(str(exc) if isinstance(exc, ModelError) else f'模型文件操作失败 ({type(exc).__name__})', file=sys.stderr)
        return 1


def add_parser(subparsers):
    parser = subparsers.add_parser('models', help='查看、下载和清理模型')
    parser.set_defaults(func=_run)
    commands = parser.add_subparsers(dest='action', required=True)
    listing = commands.add_parser('list', help='检查已安装的模型')
    listing.add_argument('--verify', action='store_true', help='完整校验 SHA256')
    download = commands.add_parser('download', help='下载或从本地目录导入')
    download.add_argument('model', choices=[*_MODELS, 'all'])
    download.add_argument('--from-dir', type=Path, help='已有的 backend/models 目录')
    clean = commands.add_parser('clean', help='只清除当前版本缓存')
    clean.add_argument('model', nargs='?', default='all', choices=[*_MODELS, 'all'])
    clean.add_argument('--yes', action='store_true', required=True, help='确认清理')
