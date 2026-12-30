"""Create a bounded, silent comparison clip before the normal removal pass."""
import json
import math
import subprocess
from fractions import Fraction

from async_jobs import RequestError
from backend.job_control import check_cancelled
from backend.tools.ffmpeg_cli import FFmpegCLI


def _segments(source, duration, area):
    if duration <= 3:
        return [{"start": 0, "duration": duration}]

    import cv2

    cap = cv2.VideoCapture(str(source))
    try:
        def score(start):
            check_cancelled()
            cap.set(cv2.CAP_PROP_POS_MSEC, (start + 0.5) * 1000)
            ok, frame = cap.read()
            if not ok:
                return -1
            h, w = frame.shape[:2]
            top, bottom, left, right = area or (h // 2, h, 0, w)
            band = frame[top:bottom, left:right]
            if not band.size:
                return -1
            # Prefer bright strokes on contrasting backgrounds over black transitions.
            scale = min(1, 640 / band.shape[1])
            small = cv2.resize(band, (max(1, round(band.shape[1] * scale)),
                                      max(1, round(band.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            return cv2.countNonZero(cv2.bitwise_and(cv2.Canny(gray, 80, 180), cv2.inRange(gray, 160, 255)))

        span = duration / 3
        segments = []
        for i in range(3):
            choices = [i * span + (span - 1) * fraction for fraction in (0.5, 0.2, 0.8)]
            segments.append({"start": round(max(choices, key=score), 6), "duration": 1})
        return segments
    finally:
        cap.release()


def _info(path):
    probe = subprocess.run([
        FFmpegCLI.instance().ffprobe_path, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=duration,avg_frame_rate,nb_frames:format=duration", "-of", "json", str(path),
    ], check=True, capture_output=True, timeout=30)
    data = json.loads(probe.stdout)
    stream = data["streams"][0]
    duration = float(stream.get("duration") or data["format"]["duration"])
    rate = Fraction(stream["avg_frame_rate"])
    if not math.isfinite(duration) or duration <= 0 or rate <= 0:
        raise ValueError("invalid video metadata")
    return duration, rate, int(stream.get("nb_frames") or 0)


def make_preview(source, area):
    check_cancelled()
    target = source.with_name(source.stem + "_preview.mp4")
    # Some FFmpeg builds return success even when -n refused an existing file.
    if target.exists() or target.is_symlink():
        raise RequestError(409, "Preview file already exists")
    try:
        duration, rate, _ = _info(source)
    except (ValueError, KeyError, ZeroDivisionError, IndexError, subprocess.SubprocessError) as exc:
        raise RequestError(422, "Cannot read video duration or frame rate for preview") from exc
    segments = _segments(source, duration, area)
    command = [FFmpegCLI.instance().ffmpeg_path, "-nostdin", "-v", "error", "-xerror", "-n"]
    filters = []
    for i, segment in enumerate(segments):
        command.extend(["-ss", str(segment["start"]), "-t", str(segment["duration"]), "-i", str(source)])
        filters.append(f"[{i}:v:0]setpts=PTS-STARTPTS[v{i}]")
    count = len(segments)
    filters.append("".join(f"[v{i}]" for i in range(count)) + f"concat=n={count}:v=1:a=0[out]")
    command.extend(["-filter_complex", ";".join(filters), "-map", "[out]", "-an", "-r", str(rate),
                    "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(target)])
    check_cancelled()
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=120)
        check_cancelled()
        _, _, frames = _info(target)
        expected = sum(part["duration"] for part in segments) * float(rate)
        if not frames or abs(frames - expected) > count:
            raise ValueError("incomplete preview")
    except (ValueError, KeyError, ZeroDivisionError, IndexError, subprocess.SubprocessError) as exc:
        raise RequestError(422, "Cannot create a complete video preview") from exc
    return target, segments
