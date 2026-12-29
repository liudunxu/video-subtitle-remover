import csv
import ctypes
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

video_extensions = {
    '.mp4', '.m4a', '.m4v', '.f4v', '.f4a', '.m4b', '.m4r', '.f4b', '.mov',
    '.3gp', '.3gp2', '.3g2', '.3gpp', '.3gpp2', '.ogg', '.oga', '.ogv', '.ogx',
    '.wmv', '.wma', '.asf', '.webm', '.flv', '.avi', '.gifv', '.mkv', '.rm',
    '.rmvb', '.vob', '.dvd', '.mpg', '.mpeg', '.mp2', '.mpe', '.mpv', '.mpg',
    '.mpeg', '.m2v', '.svi', '.3gp', '.mxf', '.roq', '.nsv', '.flv', '.f4v',
    '.f4p', '.f4a', '.f4b'
}

image_extensions = {
    '.jpg', '.jpeg', '.jpe', '.jif', '.jfif', '.jfi', '.png', '.gif',
    '.webp', '.tiff', '.tif', '.psd', '.raw', '.arw', '.cr2', '.nrw',
    '.k25', '.bmp', '.dib', '.heif', '.heic', '.ind', '.indd', '.indt',
    '.jp2', '.j2k', '.jpf', '.jpx', '.jpm', '.mj2', '.svg', '.svgz',
    '.ai', '.eps', '.ico'
}


# Paddle sets OMP_NUM_THREADS=1 on import if the user didn't specify it.
_USER_OMP_THREADS = os.getenv("OMP_NUM_THREADS")


def cpu_thread_limit():
    threads = os.cpu_count() or 1
    try:
        threads = min(threads, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    if sys.platform == "linux":
        try:
            quota, period = map(int, Path("/sys/fs/cgroup/cpu.max").read_text().split())
            if quota > 0 and period > 0:
                threads = min(threads, (quota + period - 1) // period)
        except (OSError, ValueError):
            pass  # Missing or unlimited ("max") quota.
    for value in (_USER_OMP_THREADS, os.getenv("OMP_THREAD_LIMIT"), os.getenv("MKL_NUM_THREADS")):
        if value:
            try:
                limit = int(value.split(",")[0])
            except ValueError:
                continue
            if limit > 0:
                threads = min(threads, limit)
    return max(1, threads)


def is_video_file(filename):
    return os.path.splitext(filename)[-1].lower() in video_extensions


def is_image_file(filename):
    return os.path.splitext(filename)[-1].lower() in image_extensions


def is_video_or_image(filename):
    file_extension = os.path.splitext(filename)[-1].lower()
    # 检查扩展名是否在定义的视频或图片文件后缀集合中
    return file_extension in video_extensions or file_extension in image_extensions

def merge_big_file_if_not_exists(directory, filename):
    """Publish the bundled binary only after every part has been copied."""
    directory = Path(directory)
    target = directory / filename
    if target.is_file():
        return
    with (directory / 'fs_manifest.csv').open(encoding='utf-8', newline='') as manifest:
        parts = list(csv.DictReader(manifest))
    if not parts:
        raise ValueError(f'Empty split file manifest for {filename}')
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        merged = Path(tmp) / filename
        with merged.open('wb') as output:
            for part in parts:
                name = part['filename']
                if not name or Path(name).name != name or part['encoding'] or part['header']:
                    raise ValueError(f'Invalid binary part for {filename}')
                with (directory / name).open('rb') as source:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                    if source.tell() != int(part['filesize']):
                        raise ValueError(f'Incorrect file size for {name}')
        merged.replace(target)

def get_readable_path(path):
    if sys.platform != 'win32':
        return path
    buf = ctypes.create_unicode_buffer(4096)
    ctypes.windll.kernel32.GetShortPathNameW(path, buf, 4096)
    return buf.value

def read_image(path):
    if os.path.getsize(path) > 100*1024*1024: # 100MB
        print(f"Image {path} is too large, skip")
        return None
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
    if img is not None and img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img
