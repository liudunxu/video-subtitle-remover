import shutil
import subprocess

import pytest

from async_jobs import RequestError, _valid_result
from backend.preview import _info, make_preview


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires FFmpeg")
@pytest.mark.parametrize(("duration", "count"), [(0.5, 1), (5, 3)])
def test_real_preview_silent_and_bounded(tmp_path, duration, count):
    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x96:r=20",
                    "-f", "lavfi", "-i", "anullsrc", "-t", str(duration), "-c:v", "libx264",
                    "-c:a", "aac", str(source)], check=True)
    original = source.read_bytes()
    target, segments = make_preview(source, (40, 96, 0, 128))
    assert source.read_bytes() == original
    assert len(segments) == count and target.name == "source_preview.mp4"
    for i, part in enumerate(segments):
        assert i * duration / count <= part["start"] < (i + 1) * duration / count
    assert _info(target) == (min(3, duration), 20, min(60, duration * 20))
    assert subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                                    "-of", "csv=p=0", str(target)]).strip() == b"video"
    with pytest.raises(RequestError):
        make_preview(source, None)


def test_preview_requires_valid_comparison_media_and_timestamps(tmp_path):
    (tmp_path / "out.mp4").touch()
    preview = {"source_url": "/download/x/source_preview.mp4", "segments": [{"start": 1, "duration": 1}]}
    result = {"download_url": "/download/x/out.mp4", "fallback_triggered": False, "preview": preview}
    assert not _valid_result(result, "x", tmp_path)
    (tmp_path / "source_preview.mp4").touch()
    assert _valid_result(result, "x", tmp_path)
    for invalid in ({"source_url": "/download/x/source.mp4"}, {"segments": []},
                    {"segments": [{"start": float("nan"), "duration": 1}]},
                    {"segments": [{"start": 0, "duration": False}]}, {"extra": 1}):
        assert not _valid_result({**result, "preview": {**preview, **invalid}}, "x", tmp_path)
