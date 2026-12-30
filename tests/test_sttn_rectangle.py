"""Detection-driven STTN tests with known OCR boxes and a clean background."""
from threading import Event
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from backend.config import InpaintMode, config
from backend.inpaint.sttn_det_inpaint import STTNDetInpaint
from backend.job_control import JobCancelled, job_scope
from backend.main import SubtitleRemover
from backend.tools.inpaint_tools import create_mask
from backend.tools.subtitle_detect import SubtitleDetect


@pytest.fixture
def sttn(monkeypatch):
    monkeypatch.setattr(config.inpaintMode, 'value', InpaintMode.STTN_DET)
    monkeypatch.setattr(config.sttnReferenceLength, 'value', 20)
    monkeypatch.setattr(config.subtitleTimelineBackwardFrameCount, 'value', 3)
    monkeypatch.setattr(config.subtitleTimelineForwardFrameCount, 'value', 3)
    monkeypatch.setattr(config.subtitleAreaDeviationPixelX, 'value', 4)
    monkeypatch.setattr(config.subtitleAreaDeviationPixelY, 'value', 4)
    model = object.__new__(STTNDetInpaint)
    model.model_input_width, model.model_input_height, model.band_margin = 240, 96, 10
    return model


def _remover(frames, boxes, model):
    remover = object.__new__(SubtitleRemover)
    remover.mask_size = frames[0].shape[:2]
    remover.frame_count = len(frames)
    remover.sub_detector = SubtitleDetect('unused', ocr_sample_step=1)
    remover.sub_detector.find_subtitle_frame_no = Mock(return_value=boxes)
    remover.video_cap = Mock()
    remover.video_cap.read.side_effect = [(True, f) for f in frames] + [(False, None)]
    remover.video_writer = Mock()
    remover.update_progress = Mock()
    remover._video_model = Mock(return_value=model)
    return remover


def _changing_captions():
    """Bilingual captions change position across a cut. Keep the vertical sign."""
    rng = np.random.default_rng(23)
    for i in range(8):
        if i in (0, 4):
            texture = rng.integers(20, 210, (96, 240, 3), dtype=np.uint8)
        clean = np.roll(texture, i, axis=1)
        for y, letter in zip((33, 53, 73), 'BUS'):
            cv2.putText(clean, letter, (110, y), 0, .5, (255, 255, 255))
        frame = clean.copy()
        left = 12 if i < 4 else 155
        words = ('Hello', 'Hola') if i < 4 else ('Bye', 'Adios')
        boxes = []
        for word, y in zip(words, (55, 78)):
            cv2.putText(frame, word, (left, y), 0, .55, (255, 255, 255), 1, cv2.LINE_AA)
            boxes.append((left, left+60, y-15, y+5))
        if i in (3, 4):
            frame = cv2.addWeighted(clean, .6, frame, .4, 0)
        yield clean, frame, boxes


def test_changing_captions_keep_shared_context_but_only_paint_current_boxes(sttn):
    clean, frames, boxes = zip(*_changing_captions())
    vertical = (109, 124, 16, 76)
    raw = {i: [vertical, *regions] for i, regions in enumerate(boxes, 1)}
    remover = _remover(frames, raw, sttn)

    def predict(crops, masks):
        # Model outputs deliberately differ outside the intended rectangle too.
        assert len(crops) == 8
        assert masks[0] is masks[3] and masks[4] is masks[7]
        assert masks[3] is not masks[4]
        predictions = []
        for crop, mask, reference, regions in zip(crops, masks, clean, boxes, strict=True):
            np.testing.assert_array_equal(mask, create_mask(remover.mask_size, regions))
            assert np.any(crop != reference)
            pred = reference[:, :, ::-1].copy()
            pred[:, 100:140] = 0
            predictions.append(pred)
        return predictions

    sttn.inpaint = Mock(side_effect=predict)
    remover.video_inpaint(Mock())
    sttn.inpaint.assert_called_once()
    output = [call.args[0] for call in remover.video_writer.write.call_args_list]
    # Allow rounding in the alpha feather, but no residue or changed sign.
    np.testing.assert_allclose(output, clean, atol=1)
    np.testing.assert_array_equal(np.array(output)[:, :, 100:140], np.array(clean)[:, :, 100:140])


def test_position_change_across_batches_preserves_timeline_padding(sttn, monkeypatch):
    monkeypatch.setattr(config, 'getSttnMaxLoadNum', lambda: 6)
    left, right = [(12, 62, 40, 60)], [(160, 210, 40, 60)]
    frames = [np.zeros((96, 240, 3), np.uint8) for _ in range(12)]
    remover = _remover(frames, {3: left, 4: left, 8: right, 9: right}, sttn)
    sttn.inpaint = Mock(side_effect=lambda crops, masks: [np.full_like(c, 255) for c in crops])
    remover.video_inpaint(Mock())
    assert [len(c.args[0]) for c in sttn.inpaint.call_args_list] == [6, 6]
    first = sttn.inpaint.call_args_list[0].args[1]
    assert all(mask is first[0] for mask in first)
    assert [int(f[50, 30, 0]) for f in frames] == [255] * 7 + [0] * 5
    assert [int(f[50, 180, 0]) for f in frames] == [0] * 7 + [255] * 5


def test_distant_bands_retain_clean_frames_as_context(sttn):
    top, bottom = [(15, 85, 30, 53)], [(100, 165, 405, 430)]
    frames = [np.zeros((480, 240, 3), np.uint8) for _ in range(2)]
    sttn.inpaint = Mock(side_effect=lambda crops, masks: [np.full_like(c, 255) for c in crops])
    output = sttn(frames, create_mask(frames[0].shape[:2], top + bottom), frame_boxes=[top, bottom])
    assert [[bool(m.any()) for m in c.args[1]] for c in sttn.inpaint.call_args_list] == [
        [True, False], [False, True],
    ]
    assert output[0][40, 35].all() and not output[1][40, 35].any()
    assert output[1][420, 135].all() and not output[0][420, 135].any()
    assert not np.any(frames)


def test_no_usable_boxes_never_loads_sttn(sttn):
    remover = _remover([np.zeros((96, 240, 3), np.uint8)], {1: [(10, 21, 12, 79)]}, sttn)
    with pytest.raises(ValueError, match='未检测到'):
        remover.video_inpaint(Mock())
    remover._video_model.assert_not_called()
    remover.video_writer.write.assert_not_called()


@pytest.mark.parametrize('allow_fallback', [False, True])
def test_sttn_api_treats_only_vertical_boxes_as_empty(tmp_path, monkeypatch, allow_fallback):
    import api

    source = tmp_path / 'clip.mp4'
    area = (10, 90, 0, 240)
    detector = Mock()
    detector.find_subtitle_frame_no.return_value = {1: [(10, 21, 12, 79)]}
    monkeypatch.setattr(api, '_removal_detector', Mock(return_value=detector))
    monkeypatch.setattr(api, '_probe_video_info', lambda path: {})
    remover = Mock(video_out_path=tmp_path / 'result.mp4')
    monkeypatch.setattr('backend.main.SubtitleRemover', Mock(return_value=remover))
    observed = []

    def run():
        observed.append(config.inpaintMode.value)
        remover.video_out_path.touch()

    remover.run.side_effect = run
    options = api._normalize_options({'empty_detection_full_inpaint': allow_fallback})
    if allow_fallback:
        assert api._run_subtitle_remover(source, area, options) == (remover.video_out_path, True)
        assert observed == [InpaintMode.STTN_AUTO]
    else:
        with pytest.raises(api.RequestError) as error:
            api._run_subtitle_remover(source, area, options)
        assert error.value.status == 422
        remover.run.assert_not_called()
    remover.video_cap.release.assert_called_once()


def test_cancel_during_batch_stops_before_writing(sttn):
    event = Event()
    remover = _remover([np.zeros((96, 240, 3), np.uint8)], {1: [(30, 110, 42, 60)]}, sttn)

    def cancel(crops, masks):
        event.set()
        return crops

    sttn.inpaint = cancel
    with job_scope(event), pytest.raises(JobCancelled):
        remover.video_inpaint(Mock())
    remover.video_writer.write.assert_not_called()
