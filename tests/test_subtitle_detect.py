import os
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.config import config
from backend.job_control import JobCancelled, job_scope
from backend.tools import common_tools, subtitle_detect
from backend.tools.subtitle_detect import SubtitleDetect


@pytest.mark.parametrize("quota,expected", [
    ("max 100000", 6),
    ("150000 100000", 2),
    ("50000 100000", 1),
    ("100000 0", 6),
])
def test_ocr_threads_follow_affinity_and_container_quota(monkeypatch, quota, expected):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(6)), raising=False)
    monkeypatch.setattr(Path, "read_text", lambda path: quota)
    monkeypatch.setattr(common_tools, "_USER_OMP_THREADS", None)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # Paddle's implicit value after import.
    monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    assert common_tools.cpu_thread_limit() == expected


def test_thread_limit_respects_user_limits_without_affinity(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(Path, "read_text", Mock(side_effect=OSError))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    monkeypatch.setattr(common_tools, "_USER_OMP_THREADS", None)
    monkeypatch.setenv("OMP_THREAD_LIMIT", "invalid")
    monkeypatch.setenv("MKL_NUM_THREADS", "0")
    assert common_tools.cpu_thread_limit() == 32
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert common_tools.cpu_thread_limit() == 8
    monkeypatch.setattr(common_tools, "_USER_OMP_THREADS", "4,2")
    assert common_tools.cpu_thread_limit() == 4
    monkeypatch.setenv("MKL_NUM_THREADS", "3")
    assert common_tools.cpu_thread_limit() == 3
    monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
    assert common_tools.cpu_thread_limit() == 1


@pytest.mark.parametrize("enabled,compiled,count,device", [
    (False, True, 1, "cpu"),
    (True, False, 1, "cpu"),
    (True, True, 0, "cpu"),
    (True, True, 1, "gpu"),
])
def test_ocr_device_respects_hardware_switch_and_paddle(monkeypatch, enabled, compiled, count, device):
    paddle = Mock()
    paddle.device.is_compiled_with_cuda.return_value = compiled
    paddle.device.cuda.device_count.return_value = count
    model = Mock()
    monkeypatch.setattr(subtitle_detect, "ModelConfig", Mock())
    monkeypatch.setitem(sys.modules, "paddle", paddle)
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(TextDetection=model))
    monkeypatch.setattr(config.hardwareAcceleration, "value", enabled)
    monkeypatch.setattr(subtitle_detect, "cpu_thread_limit", lambda: 16)

    assert SubtitleDetect("unused", ocr_sample_step=1).text_detector is model.return_value
    assert model.call_args.kwargs["device"] == device
    assert model.call_args.kwargs.get("cpu_threads") == (10 if device == "cpu" else None)
    assert paddle.device.cuda.device_count.called == (enabled and compiled)


def test_similar_boxes_cover_all_edges_without_drift_or_crossing_gaps(monkeypatch):
    monkeypatch.setattr(config.subtitleAreaPixelToleranceXPixel, "value", 20)
    monkeypatch.setattr(config.subtitleAreaPixelToleranceYPixel, "value", 20)
    detector = SubtitleDetect("unused", ocr_sample_step=1)
    second = (80, 250, 150, 175)
    raw = {
        1: [(100, 200, 100, 120), second],
        2: [(115, 215, 95, 115), second],
        3: [(115, 230, 95, 115), second],
        7: [(135, 235, 95, 115), second],
        8: [(140, 240, 95, 115)],
        9: [(140, 240, 115, 135)],
    }
    result = detector.unify_regions(raw)
    assert result[1] == result[2] == [(100, 215, 95, 120), second]
    for frame in (3, 7, 8, 9):
        assert result[frame] == raw[frame]
    assert raw[1][0] == (100, 200, 100, 120)


@pytest.mark.parametrize("first,second", [
    ((10, 30, 10, 30), (10, 30, 29, 49)),  # Valid narrow captions would become too tall.
    ((10, 30, 10, 42), (24, 44, 10, 42)),  # Rejected vertical boxes would become wide enough.
])
def test_merging_preserves_shape_filter(monkeypatch, first, second):
    monkeypatch.setattr(config.subtitleYXAxisDifferencePixel, "value", 10)
    detector = SubtitleDetect("unused", ocr_sample_step=1)
    raw = {1: [(80, 140, 50, 70), first], 2: [(82, 142, 50, 70), second]}
    assert detector.unify_regions(raw) == raw


def test_sttn_editable_boxes_drops_empty_frames_without_mutating_ocr(monkeypatch):
    monkeypatch.setattr(config.subtitleYXAxisDifferencePixel, "value", 10)
    narrow = (10, 22, 20, 61)
    accepted = (100, 180, 20, 61)
    shared = [narrow, accepted]
    raw = {1: [narrow], 2: shared, 3: shared, 4: []}
    boxes = SubtitleDetect.editable_boxes(raw)
    assert boxes == {2: [accepted], 3: [accepted]}
    assert boxes[2] is boxes[3]
    assert raw[1] == [narrow] and raw[2] == [narrow, accepted]


def test_cancellation_stops_ocr_even_between_samples(monkeypatch):
    cap = Mock()
    cap.get.return_value = 8
    cap.grab.side_effect = [True] * 8 + [False]
    cap.retrieve.return_value = True, 1
    monkeypatch.setattr("cv2.VideoCapture", lambda _: cap)
    event = Event()
    detector = SubtitleDetect("unused", ocr_sample_step=3)
    detector.text_detector = Mock()
    detector.detect_subtitle = Mock(side_effect=lambda _: event.set())
    with job_scope(event), pytest.raises(JobCancelled):
        detector.find_subtitle_frame_no()
    assert cap.grab.call_count == 2
    cap.release.assert_called_once()
    assert "text_detector" not in detector.__dict__
    assert detector._frame_no_box_cache is None


@pytest.mark.parametrize("hits,sections,expected_samples,expected_frames", [
    ({6}, None, [1, 4, 6], [6]),
    (set(), None, [1, 4, 6], []),
    ({1, 4, 6}, [range(0, 1), range(2, 5)], [1, 4], [1, 4]),
])
def test_tail_sample_and_section_boundaries(monkeypatch, hits, sections, expected_samples, expected_frames):
    cap = Mock()
    cap.get.return_value = 6
    cap.grab.side_effect = [True] * 6 + [False]
    cap.retrieve.side_effect = lambda: (True, cap.grab.call_count)
    monkeypatch.setattr("cv2.VideoCapture", lambda _: cap)
    detector = SubtitleDetect("unused", ocr_sample_step=3)
    detector.detect_subtitle = Mock(side_effect=lambda i: [(0, 10, 0, 3)] if i in hits else [])
    result = detector.find_subtitle_frame_no(Mock(ab_sections=sections))
    assert list(result) == expected_frames
    assert [call.args[0] for call in detector.detect_subtitle.call_args_list] == expected_samples
    assert detector.decoded_frame_count == 6
