from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import benchmark_removal as bench


def test_synthetic_clip_has_moving_background_flash_and_two_continuous_lines():
    active, masks = [], []
    for i, (clean, frame, ink) in enumerate(bench.scene(12)):
        np.testing.assert_array_equal(ink, np.any(frame != clean, axis=2))
        if ink.any():
            active.append(i)
            masks.append(ink)
        if i == 0:
            start = clean
    assert not np.array_equal(start, clean)
    assert active == [3, 8, 9, 10, 11]
    assert not np.array_equal(masks[2], masks[3])


def test_metrics_are_channel_weighted_and_include_disappearing_text(monkeypatch):
    clean = np.zeros((2, 2, 3), np.uint8)
    masks = np.zeros((4, 2, 2), bool)
    masks[1, 0, 0] = masks[3, 0, 1] = True
    frames = [clean.copy() for _ in masks]
    frames[1][0, 0] = 10
    frames[3][0, 1] = 20
    frames[0][1, 1, 0] = 42
    monkeypatch.setattr(bench, "scene", lambda count: ((clean, clean, mask) for mask in masks))
    cap = Mock()
    cap.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
    monkeypatch.setattr(bench.cv2, "VideoCapture", lambda _: cap)
    assert bench.metrics(Path("test.mp4"), 4) == {
        "text_mae": 15, "nontext_mae": 1, "flash_mae": 20, "blank_mae": 1.75, "temporal_mae": 13.3333,
    }
    cap.release.assert_called_once()


@pytest.mark.parametrize("bad_read", [(False, None), (True, None), (True, np.zeros((1, 1, 3), np.uint8))])
def test_metrics_reject_truncated_or_invalid_frames(monkeypatch, bad_read):
    cap = Mock()
    cap.read.side_effect = [(True, next(bench.scene(12))[0]), bad_read]
    monkeypatch.setattr(bench.cv2, "VideoCapture", lambda _: cap)
    with pytest.raises(RuntimeError, match="invalid frame 2"):
        bench.metrics(Path("short.mp4"), 12)
    cap.release.assert_called_once()
