import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from backend.config import BASE_DIR
from backend.job_control import check_cancelled, measure
from .common_tools import merge_big_file_if_not_exists


class FFmpegCLI:
    _instance = None

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        system = platform.system()
        folder = {'Windows': 'win_x64', 'Linux': 'linux_x64', 'Darwin': 'macos'}.get(system)
        suffix = '.exe' if system == 'Windows' else ''
        self.ffmpeg_path = 'ffmpeg' + suffix
        self.ffprobe_path = 'ffprobe' + suffix
        # The bundled 4.4.1 can shorten the last AAC packet by the audio start offset.
        ffmpeg, ffprobe = shutil.which(self.ffmpeg_path), shutil.which(self.ffprobe_path)
        if ffmpeg and ffprobe:
            self.ffmpeg_path, self.ffprobe_path = ffmpeg, ffprobe
            return
        if folder:
            directory = Path(BASE_DIR) / 'ffmpeg' / folder
            if system == 'Windows' and (directory / 'fs_manifest.csv').is_file():
                merge_big_file_if_not_exists(directory, self.ffmpeg_path)
            for name in ('ffmpeg_path', 'ffprobe_path'):
                binary = directory / getattr(self, name)
                if binary.is_file() and os.access(binary, os.X_OK):
                    setattr(self, name, str(binary))


@measure("encoding")
def mux_audio_onto_video(video_only_path, audio_source_path, dest_path, timeout=600):
    """Copy the encoded video once, restoring the original A/V start offset."""
    check_cancelled()
    cli = FFmpegCLI.instance()

    def streams_for(path):
        probe = subprocess.check_output([
            cli.ffprobe_path, '-v', 'error', '-show_entries',
            'stream=codec_type,codec_name,start_time,duration', '-of', 'json', str(path),
        ], stdin=subprocess.DEVNULL, timeout=60)
        return json.loads(probe)['streams']

    starts = []
    for path in (audio_source_path, video_only_path):
        streams = streams_for(path)
        video = next((s for s in streams if s['codec_type'] == 'video'), None)
        if video is None:
            raise RuntimeError('Missing video stream during audio mux')
        if not starts:
            audio = next((s for s in streams if s['codec_type'] == 'audio'), None)
        starts.append(float(video.get('start_time', 0)))
    audio_args = ['-c:a', 'copy'] if not audio or audio.get('codec_name') == 'aac' else [
        '-c:a', 'aac', '-b:a', '320k']
    target = Path(dest_path)
    # A failed mux must leave any previous output intact.
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        output = Path(folder) / target.name
        subprocess.check_output([
            cli.ffmpeg_path, '-copyts', '-itsoffset', str(starts[0]-starts[1]),
            '-i', str(video_only_path), '-i', str(audio_source_path),
            '-map', '0:v:0', '-map', '1:a:0' if audio else '1:a:0?', '-c:v', 'copy',
            *audio_args, '-avoid_negative_ts', 'disabled', '-movflags', '+faststart',
            '-loglevel', 'error', str(output),
        ], stdin=subprocess.DEVNULL, timeout=timeout)
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError('FFmpeg did not produce the muxed video')
        if audio and audio.get('codec_name') == 'aac' and float(audio.get('start_time', 0)) > 0:
            copied = next((s for s in streams_for(output) if s['codec_type'] == 'audio'), None)
            if not copied or float(copied.get('duration', 0)) + .001 < float(audio.get('duration', 0)):
                raise RuntimeError('FFmpeg shortened delayed AAC audio. Use a current FFmpeg build.')
        output.replace(target)
