"""Measure Glyph against a moving, known background. All errors include codec loss."""
import argparse
import json
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api
from backend.config import config
from backend.tools.video_io import FFmpegVideoWriter

SIZE = (640, 360)
AREA = (252, 332, 0, 640)
FLASH = 3


def scene(count):
    texture = np.random.default_rng(42).integers(45, 165, (30, 54, 3), dtype=np.uint8)
    background = cv2.resize(texture, SIZE, interpolation=cv2.INTER_CUBIC)
    for i in range(count):
        clean = np.roll(background, (i // 2, 2 * i), axis=(0, 1))
        frame = clean.copy()
        if i == FLASH or i >= 8:
            text = "Go!" if i == FLASH else ("Before the turn" if i < (8 + count) // 2 else "After the turn")
            font = cv2.FONT_HERSHEY_SIMPLEX
            width = cv2.getTextSize(text, font, 1.2, 2)[0][0]
            origin = ((SIZE[0] - width) // 2, 305)
            for color, stroke in [(12, 7), (255, 2)]:
                cv2.putText(frame, text, origin, font, 1.2, (color,) * 3, stroke, cv2.LINE_AA)
        yield clean, frame, np.any(frame != clean, axis=2)


def metrics(path, count):
    """Mean absolute BGR errors against clean pixels, weighted by channel sample count."""
    cap = cv2.VideoCapture(str(path))
    totals = {}

    def add(key, values):
        total, samples = totals.get(key, (0, 0))
        totals[key] = total + int(np.abs(values).sum()), samples + values.size

    try:
        for i, (clean, _, ink) in enumerate(scene(count)):
            ok, frame = cap.read()
            if not ok or frame is None or frame.shape != clean.shape:
                raise RuntimeError(f"Missing or invalid frame {i+1} in {path.name}")
            error = frame.astype(np.int16) - clean
            add("text_mae", error[ink])
            add("nontext_mae", error[~ink])
            if i == FLASH:
                add("flash_mae", error[ink])
            if not ink.any():
                add("blank_mae", error)
            if i:
                add("temporal_mae", (error - previous)[ink | previous_ink])
            previous, previous_ink = error, ink
        if cap.read()[0]:
            raise RuntimeError(f"Unexpected extra frames in {path.name}")
    finally:
        cap.release()
    return {key: round(total / samples, 4) for key, (total, samples) in totals.items() if samples}


def peak_rss_mib():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def benchmark(args, source):
    import torch

    config.set(config.hardwareAcceleration, args.device == "auto", save=False)
    cuda = args.device == "auto" and torch.cuda.is_available()
    options = api._normalize_options({"mode": args.mode, "mask_strategy": "glyph", "ocr_preset": "fast"})
    writer = FFmpegVideoWriter(str(source), 24, SIZE)
    try:
        for _, frame, _ in scene(args.frames):
            writer.write(frame)
    finally:
        writer.release()

    runs = []
    for i in range(args.runs):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        output, _ = api._run_subtitle_remover(source, AREA, options)
        if cuda:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        audit = json.loads(output.with_suffix(".json").read_text())
        if not audit["active_mask_frames"]:
            raise RuntimeError("No editable glyphs detected, refusing to time a file copy")
        runs.append(dict(phase="warm" if i else "cold", device=audit["device"],
                         seconds=round(seconds, 4), fps=round(args.frames / seconds, 3),
                         peak_rss_mib=round(peak_rss_mib(), 2),
                         torch_cuda_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2) if cuda else None,
                         active_frames=audit["active_mask_frames"], windows=len(audit["jobs"]),
                         **metrics(output, args.frames)))
    return dict(mode=args.mode, frames=args.frames, size=SIZE, source_fps=24,
                reference="uncompressed clean BGR (includes codec loss)", input=metrics(source, args.frames), runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--mode", choices=["sttn", "propainter"], default="sttn")
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if args.frames < 12 or args.runs < 1:
        parser.error("--frames must be >= 12 and --runs must be >= 1")
    with tempfile.TemporaryDirectory() as folder, redirect_stdout(sys.stderr):
        result = benchmark(args, Path(folder) / "source.mp4")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
