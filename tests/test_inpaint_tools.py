"""Tests for backend.tools.inpaint_tools.create_mask.

Run with:
    python3 -m unittest tests.test_inpaint_tools -v
"""
import unittest

import numpy as np
import pytest

from backend.config import InpaintMode, config
from backend.tools.inpaint_tools import create_mask


class CreateMaskTest(unittest.TestCase):
    def setUp(self):
        for item in (config.subtitleAreaDeviationPixelX, config.subtitleAreaDeviationPixelY):
            self.addCleanup(config.set, item, item.value, save=False)

    def test_basic_xy_split_and_morphology(self):
        """dev_x=10 / dev_y=22: rectangle (90,28)-(210,102) filled, then
        vertical dilate (1, 5) iter=2 extends ±4 rows in Y and horizontal
        dilate (3, 1) iter=1 extends ±1 col in X.
        """
        config.set(config.subtitleAreaDeviationPixelX, 10, save=False)
        config.set(config.subtitleAreaDeviationPixelY, 22, save=False)

        # bbox: xmin=100, xmax=200, ymin=50, ymax=80
        coords = [(100, 200, 50, 80)]
        # generous frame so we don't clip
        mask = create_mask((200, 300, 3), coords)

        # Phase 1: rectangle (90, 28) - (210, 102) inclusive on both endpoints.
        # Phase 2 vertical: kernel (1, 1+2*max(1, 22//8)) = (1, 5), iter=2 →
        # Y range extends 4 rows above and below.
        # Phase 2 horizontal: kernel (1+2*max(1, 10//8), 1) = (3, 1), iter=1 →
        # X range extends 1 col each side.
        # Final Y range: 24..106 (4 extra above and below).
        # Final X range: 89..211 (1 extra each side).
        expected_y_start, expected_y_end = 24, 106
        expected_x_start, expected_x_end = 89, 211

        for y in range(expected_y_start, expected_y_end + 1):
            row = mask[y, expected_x_start:expected_x_end + 1, 0]
            self.assertTrue(
                np.all(row == 255),
                f"row {y} should be fully 255 in X range, got {row}",
            )

        # Just outside the morph-extended range:
        # row 23 should NOT be 255 in the X range
        self.assertFalse(np.any(mask[23, expected_x_start:expected_x_end + 1, 0] == 255))
        # row 107 should NOT be 255 in the X range
        self.assertFalse(np.any(mask[107, expected_x_start:expected_x_end + 1, 0] == 255))
        # col 88 should NOT be 255 in the Y range (1 col before the morph extent)
        self.assertFalse(np.any(mask[expected_y_start:expected_y_end + 1, 88, 0] == 255))
        # col 212 should NOT be 255 in the Y range
        self.assertFalse(np.any(mask[expected_y_start:expected_y_end + 1, 212, 0] == 255))

    def test_empty_coords_returns_zero_mask_without_morphology(self):
        """Empty coords_list returns all-zero mask. cv2.dilate must NOT be called."""
        from unittest.mock import patch

        config.set(config.subtitleAreaDeviationPixelX, 10, save=False)
        config.set(config.subtitleAreaDeviationPixelY, 22, save=False)

        with patch("backend.tools.inpaint_tools.cv2.dilate") as mock_dilate:
            mask = create_mask((50, 80, 3), [])

        self.assertEqual(mask.shape, (50, 80, 3))
        self.assertTrue(np.all(mask == 0))
        mock_dilate.assert_not_called()

    def test_boundary_clipping(self):
        """bbox that would expand past frame edges gets clipped to [0, h-1] / [0, w-1]."""
        config.set(config.subtitleAreaDeviationPixelX, 10, save=False)
        config.set(config.subtitleAreaDeviationPixelY, 22, save=False)

        # bbox right at top-left corner
        coords = [(0, 50, 0, 30)]
        mask = create_mask((100, 200, 3), coords)

        # After dev_y=22: y1 would be -22, clipped to 0; y2 = 30+22=52.
        # After dilate (1,5) iter=2: top can't extend above 0 (clipped), but
        # bottom extends 4 rows down to 56.
        # X: x1=0 (clipped), x2=50+10=60. After horizontal dilate (3,1)
        # iter=1: x2 extends to 61.
        # So filled region: rows 0..56, cols 0..61.
        self.assertTrue(np.all(mask[0:57, 0:62, 0] == 255))
        # col 62 should be all 0 across the filled Y range
        self.assertFalse(np.any(mask[0:57, 62, 0] == 255))
        # row 57 should be all 0 in cols 0..61
        self.assertFalse(np.any(mask[57, 0:62, 0] == 255))

    def test_y_zero_skips_vertical_morphology(self):
        """dev_y=0 skips the vertical dilate; horizontal dilate still runs
        (gated independently on dev_x).
        """
        from unittest.mock import patch
        import cv2 as real_cv2

        config.set(config.subtitleAreaDeviationPixelX, 10, save=False)
        config.set(config.subtitleAreaDeviationPixelY, 0, save=False)

        coords = [(100, 200, 50, 80)]
        # side_effect=real_cv2.dilate so the real morphology still runs
        # while mock_dilate records call counts. A naive patch would
        # replace dilate with a MagicMock and break the mask shape
        # assertions below.
        with patch("backend.tools.inpaint_tools.cv2.dilate", side_effect=real_cv2.dilate) as mock_dilate:
            mask = create_mask((200, 300, 3), coords)

        # dilate IS called (for the horizontal pass) but the vertical
        # kernel never gets used. We don't assert kernel shape here — the
        # call-count check below plus the test_x_zero_skips_horizontal
        # test cover both halves of the per-axis gating.
        self.assertGreaterEqual(mock_dilate.call_count, 1)
        # X range after dev_x=10 + horizontal dilate (3,1) iter=1: 89..211.
        # Y range with dev_y=0 + no vertical dilate: 50..80.
        self.assertTrue(np.all(mask[50:81, 89:212, 0] == 255))
        # Y=49 and Y=81 should be 0
        self.assertFalse(np.any(mask[49, 89:212, 0] == 255))
        self.assertFalse(np.any(mask[81, 89:212, 0] == 255))

    def test_x_zero_skips_horizontal_morphology(self):
        """dev_x=0 skips the horizontal dilate; vertical dilate still runs."""
        from unittest.mock import patch
        import cv2 as real_cv2

        config.set(config.subtitleAreaDeviationPixelX, 0, save=False)
        config.set(config.subtitleAreaDeviationPixelY, 22, save=False)

        coords = [(100, 200, 50, 80)]
        with patch("backend.tools.inpaint_tools.cv2.dilate", side_effect=real_cv2.dilate) as mock_dilate:
            mask = create_mask((200, 300, 3), coords)

        # dilate IS called (for the vertical pass) but the horizontal
        # kernel never gets used.
        self.assertGreaterEqual(mock_dilate.call_count, 1)
        # X range with dev_x=0 + no horizontal dilate: 100..200.
        # Y range after dev_y=22 + vertical dilate (1,5) iter=2: 24..106.
        self.assertTrue(np.all(mask[24:107, 100:201, 0] == 255))
        # col 99 and col 201 should be 0 (X dilate didn't run)
        self.assertFalse(np.any(mask[24:107, 99, 0] == 255))
        self.assertFalse(np.any(mask[24:107, 201, 0] == 255))

    def test_both_axes_zero_no_dilate(self):
        """dev_x=0 AND dev_y=0 → no dilate is called (per-axis gating
        both kick in).
        """
        from unittest.mock import patch

        config.set(config.subtitleAreaDeviationPixelX, 0, save=False)
        config.set(config.subtitleAreaDeviationPixelY, 0, save=False)

        coords = [(100, 200, 50, 80)]
        with patch("backend.tools.inpaint_tools.cv2.dilate") as mock_dilate:
            mask = create_mask((200, 300, 3), coords)

        mock_dilate.assert_not_called()
        # Tight rectangle, no morphology: 100..200 × 50..80.
        self.assertTrue(np.all(mask[50:81, 100:201, 0] == 255))

    def test_horizontal_morphology_does_not_affect_y(self):
        """Horizontal kernel is 1 row tall; Y is not affected by it."""
        config.set(config.subtitleAreaDeviationPixelX, 10, save=False)
        config.set(config.subtitleAreaDeviationPixelY, 22, save=False)

        coords = [(100, 200, 50, 80)]
        mask = create_mask((200, 300, 3), coords)

        # Row 23 (1 row above the vertical morph extent) must be 0 across X
        self.assertFalse(np.any(mask[23, :, 0] == 255))
        # Row 107 (1 row below) must be 0 across X
        self.assertFalse(np.any(mask[107, :, 0] == 255))


def test_batches_are_balanced_bounded_and_in_order():
    from backend.tools.inpaint_tools import batch_generator

    for total, limit, sizes in [(0, 4, []), (8, 4, [4, 4]), (9, 4, [3, 3, 3]), (5, 4, [3, 2])]:
        chunks = list(batch_generator(range(total), limit))
        assert [len(c) for c in chunks] == sizes
        assert [i for c in chunks for i in c] == list(range(total))


def test_ocr_retrieves_only_samples_and_reuses_peek(monkeypatch):
    from unittest.mock import Mock
    from backend.tools.subtitle_detect import SubtitleDetect

    cap = Mock()
    cap.get.return_value = 5
    cap.grab.side_effect = [True]*5 + [False]
    cap.retrieve.side_effect = [(True, i) for i in (1, 3, 5)]
    monkeypatch.setattr('cv2.VideoCapture', lambda _: cap)
    detector = SubtitleDetect('in.mp4', ocr_sample_step=2)
    detector.detect_subtitle = Mock(side_effect=lambda i: [(1, 5, 0, 3)] if i == 5 else [])
    boxes = detector.find_subtitle_frame_no()
    assert boxes == {5: [(1, 5, 0, 3)]}
    assert detector.find_subtitle_frame_no() is boxes
    assert cap.retrieve.call_count == 3
    cap.release.assert_called_once()


@pytest.mark.parametrize("mode,backward,expected", [
    (InpaintMode.STTN_DET, 3, [[4, 5], [6, 7]]),
    (InpaintMode.LAMA, 6, [[1, 2, 3, 4], [5, 6, 7]]),
    (InpaintMode.OPENCV, 3, [[4], [5], [6], [7]]),
])
def test_last_frame_mask_is_used_and_long_interval_is_streamed(monkeypatch, mode, backward, expected):
    from unittest.mock import Mock
    from backend.inpaint.lama_inpaint import LamaInpaint
    from backend.main import SubtitleRemover
    from backend.tools.subtitle_detect import SubtitleDetect

    remover = object.__new__(SubtitleRemover)
    remover.mask_size = (40, 80)
    remover.frame_count = 7
    remover.sub_detector = SubtitleDetect('in.mp4', ocr_sample_step=1)
    remover.sub_detector.find_subtitle_frame_no = lambda sub_remover: {7: [(20, 60, 10, 30)]}
    remover.video_writer = Mock()
    remover.video_cap = Mock()
    remover.update_progress = Mock()
    remover.video_cap.read.side_effect = [(True, i) for i in range(1, 8)] + [(False, None)]
    monkeypatch.setattr(config, 'getSttnMaxLoadNum', lambda: 2)
    monkeypatch.setattr(config.inpaintMode, 'value', mode)
    monkeypatch.setattr(config.subtitleTimelineBackwardFrameCount, 'value', backward)
    batches = []

    def model(frames, mask):
        assert mask[20, 40] == 255
        batches.append(frames)
        return frames

    model.batch_size = LamaInpaint.batch_size
    remover.video_inpaint(Mock(), model)
    assert batches == expected
    assert [call.args[0] for call in remover.video_writer.write.call_args_list] == list(range(1, 8))


def test_empty_ocr_does_not_load_video_model():
    from unittest.mock import Mock
    from backend.main import SubtitleRemover

    remover = object.__new__(SubtitleRemover)
    remover.sub_detector = Mock()
    remover.sub_detector.find_subtitle_frame_no.return_value = {}
    remover._video_model = Mock()
    with pytest.raises(ValueError, match="未检测到"):
        remover.video_inpaint(Mock())
    remover._video_model.assert_not_called()


def test_single_frame_propainter_uses_only_lama(monkeypatch):
    from unittest.mock import Mock
    from backend.main import SubtitleRemover

    monkeypatch.setattr(config.inpaintMode, 'value', InpaintMode.PROPAINTER)
    remover = object.__new__(SubtitleRemover)
    remover.video_path = 'input.mp4'
    remover.frame_count, remover.mask_size = 1, (40, 80)
    remover.sub_detector = Mock(decoded_frame_count=1)
    remover.sub_detector.find_subtitle_frame_no.return_value = {1: [(20, 60, 10, 30)]}
    remover.sub_detector.split_range_by_scene.return_value = [(1, 1)]
    remover._video_model = Mock()
    remover.video_writer, remover.video_cap, remover.lama_inpaint = Mock(), Mock(), Mock()
    remover.video_cap.read.side_effect = [(True, 1), (False, None)]
    remover.update_progress = Mock()
    remover.video_inpaint(Mock())
    remover._video_model.assert_not_called()
    remover.lama_inpaint.inpaint.assert_called_once()
    remover.video_writer.write.assert_called_once_with(remover.lama_inpaint.inpaint.return_value)


def test_overlapping_inplace_bands_read_original_pixels(monkeypatch):
    from backend.inpaint import sttn_det_inpaint

    areas = [(0, 60, 0, 80), (30, 90, 0, 80), (45, 105, 0, 80)]
    monkeypatch.setattr(sttn_det_inpaint, 'get_inpaint_area_by_mask', lambda *args: areas)
    model = object.__new__(sttn_det_inpaint.STTNDetInpaint)
    model.model_input_width, model.model_input_height, model.band_margin = 80, 60, 5
    frames = [np.full((105, 80, 3), value, np.uint8) for value in (1, 2)]
    mask = np.full((105, 80), 255, np.uint8)

    def predict(crops, masks):
        assert all((crop == value).all() for crop, value in zip(crops, (1, 2), strict=True))
        return [crop + 10 for crop in crops]

    model.inpaint = predict
    expected = model(frames, mask)
    assert model(frames, mask, inplace=True) is frames
    np.testing.assert_array_equal(frames, expected)


def test_mixed_resize_preserves_thin_strokes_on_either_axis():
    from backend.tools.inpaint_tools import resize_mask_coverage

    mask = np.zeros((4, 24), np.uint8)
    mask[1:3, 5] = 255
    mask[3, 23] = 1
    expected = np.zeros((8, 4), np.uint8)
    expected[2:6, 0] = expected[6:, 3] = 255
    np.testing.assert_array_equal(resize_mask_coverage(mask, (4, 8)), expected)
    np.testing.assert_array_equal(resize_mask_coverage(mask.T, (8, 4)), expected.T)


def test_sttn_duplicate_bands_paint_once_and_distant_lines_stay_separate(monkeypatch):
    from unittest.mock import Mock
    import cv2
    from backend.inpaint.sttn_det_inpaint import STTNDetInpaint

    monkeypatch.setattr(config.subtitleAreaDeviationPixelY, 'value', 16)
    frame = np.full((640, 100, 3), [10, 20, 30], np.uint8)
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[130:144, 18:29] = mask[193:207, 40:63] = mask[610:, 90:] = 255
    model = object.__new__(STTNDetInpaint)
    model.model_input_width, model.model_input_height, model.band_margin = 100, 240, 80
    fill = np.array([160, 80, 20], np.uint8)
    model.inpaint = Mock(side_effect=lambda frames, masks: [np.full_like(f, fill[::-1]) for f in frames])
    results = model([frame, frame], mask)
    assert model.inpaint.call_count == 2
    core = (mask > 0).astype(np.float32)
    alpha = np.maximum(core, cv2.GaussianBlur(core, (0, 0), 2))[:, :, None]
    expected = (alpha * fill + (1 - alpha) * frame).astype(np.uint8)
    for result in results:
        np.testing.assert_array_equal(result, expected)


def test_sttn_shared_and_per_frame_masks_preserve_rgb_and_blend_neighbors():
    from unittest.mock import Mock
    import torch
    from backend.inpaint.utils.sttn_utils import STTNInference

    model = object.__new__(STTNInference)
    model.device, model.neighbor_stride, model.ref_length = 'cpu', 1, 3
    model.model = Mock()
    model.model.encoder.side_effect = model.model.infer.side_effect = lambda x: x
    frames = [np.full((2, 4, 3), [8, 20, 40+i], np.uint8) for i in range(3)]
    empty = np.zeros((2, 4), np.uint8)
    mask = empty.copy()
    mask[:, 0] = 255
    clean = model.inpaint(frames, [empty] * 3)
    model.model.encoder.assert_not_called()
    np.testing.assert_array_equal(clean, np.array(frames)[:, :, :, ::-1])
    for masks in ([mask] * 3, [mask, empty, mask[:, ::-1]]):
        values = iter([100., -100., 100.])
        model.model.decoder.side_effect = lambda x: torch.full_like(x, next(values))
        output = model.inpaint(frames, masks)
        for i, value in enumerate([127.5, 191.25, 127.5]):
            expected = np.where(masks[i][:, :, None], value, frames[i][:, :, ::-1])
            np.testing.assert_array_equal(output[i], expected)


def test_sttn_encoder_batches_keep_distant_clean_reference(monkeypatch):
    from unittest.mock import Mock
    from backend.inpaint.utils.sttn_utils import STTNInference

    monkeypatch.setattr('backend.tools.hardware_accelerator.available_memory', lambda device: 8 << 30)
    model = object.__new__(STTNInference)
    model.device, model.neighbor_stride, model.ref_length = 'cpu', 1, 20
    model.model = Mock()
    model.model.encoder.side_effect = lambda x: x[:, :, :1, :1].clone()
    model.model.infer.side_effect = lambda x: x
    model.model.decoder.side_effect = lambda x: x.expand(-1, -1, 240, 432)
    frames = [np.full((240, 432, 3), i, np.uint8) for i in range(17)]
    masks = [np.zeros((240, 432), np.uint8) for _ in frames]
    masks[0][2, 3] = 255
    output = model.inpaint(frames, masks, extra_reference_indices=[16])
    assert [len(c.args[0]) for c in model.model.encoder.call_args_list] == [4]
    np.testing.assert_array_equal(output[13], frames[13][:, :, ::-1])
    contexts = [((c.args[0][:, 0, 0, 0]+1)*127.5).round().tolist() for c in model.model.infer.call_args_list]
    assert contexts == [[0, 1, 16], [0, 1, 2, 16]]
    model.model.reset_mock()
    masks[0], masks[-1] = masks[-1], masks[0]
    output = model.inpaint(frames, masks, extra_reference_indices=[6])
    contexts = [((c.args[0][:, 0, 0, 0]+1)*127.5).round().tolist() for c in model.model.infer.call_args_list]
    assert contexts == [[14, 15, 16, 0, 6], [15, 16, 0, 6]]
    model.model.reset_mock()
    dense = model.inpaint(frames, [masks[-1]] * len(frames))
    assert [len(c.args[0]) for c in model.model.encoder.call_args_list] == [16, 1]
    np.testing.assert_array_equal(output[-1], dense[-1])


def test_sttn_opaque_core_with_color_and_thin_mask():
    import torch
    from backend.inpaint.sttn_det_inpaint import STTNDetInpaint
    from backend.inpaint.utils.sttn_utils import frames_to_tensor

    frame = np.full((240, 1280, 3), [10, 20, 255], dtype=np.uint8)
    tensor = frames_to_tensor([frame], 'cpu')
    torch.testing.assert_close(tensor[0, :, 0, 0], torch.tensor([255., 20., 10.])/255*2-1)
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[100:120, 51] = 255
    model = object.__new__(STTNDetInpaint)
    model.model_input_width, model.model_input_height, model.band_margin = 432, 240, 80

    def predict(frames, masks):
        assert masks[0].any() and masks[0] is masks[1]
        return [np.full_like(frames[0], [15, 60, 90]) for _ in frames]

    model.inpaint = predict
    result = model([frame, frame], mask)
    np.testing.assert_array_equal(result[0][110, 51], [90, 60, 15])
    np.testing.assert_array_equal(result[0][110, 5], frame[110, 5])
    np.testing.assert_array_equal(frame[110, 51], [10, 20, 255])


def test_sttn_auto_preserves_pixels_outside_a_tall_selection():
    from unittest.mock import Mock
    from backend.inpaint.sttn_auto_inpaint import STTNAutoInpaint

    remover = Mock(mask_size=(40, 80), sub_areas=[(8, 38, 6, 45)], ab_sections=None)
    remover.hardware_accelerator.get_available_vram_mb.return_value = 0
    frame = np.zeros((40, 80, 3), np.uint8)
    remover.video_cap.read.side_effect = [(True, frame), (False, None)]
    model = object.__new__(STTNAutoInpaint)
    model.inpaint = lambda crops: [np.full_like(crop, [0, 0, 255]) for crop in crops]
    model(remover, Mock())
    expected = np.zeros_like(frame)
    expected[8:38, 6:45, 0] = 255
    remover.video_writer.write.assert_called_once()
    np.testing.assert_array_equal(remover.video_writer.write.call_args.args[0], expected)


def test_lama_batches_share_padded_masks_and_only_paint_inside():
    import torch
    from backend.inpaint.lama_inpaint import LamaInpaint

    batches = []

    def predict(images, masks):
        assert masks.shape == (len(images), 1, 32, 88)
        assert masks[0, 0, 0, 0] == 0 and masks[-1, 0, 29, 80] == 1
        batches.append(len(images))
        return torch.ones_like(images)

    model = object.__new__(LamaInpaint)
    model.device, model.model = 'cpu', predict
    frame = np.zeros((40, 81, 3), np.uint8)
    mask = np.zeros((40, 81), np.uint8)
    mask[10:, 20:] = 255
    output = model([frame] * 5, mask)
    assert batches == [4, 1] and not frame.any()
    for edited in output:
        np.testing.assert_array_equal(edited, np.repeat(mask[:, :, None], 3, axis=2))
    owned = [frame.copy()]
    assert model(owned, mask, inplace=True) is owned
    np.testing.assert_array_equal(owned[0], output[0])


def test_propainter_pads_small_and_unaligned_bands_without_losing_edges():
    from backend.inpaint.propainter_inpaint import PropainterInpaint

    model = object.__new__(PropainterInpaint)

    def predict(frames, mask):
        assert mask.shape == (128, 136)
        assert frames[0].shape[:2] == mask.shape
        return [np.repeat(mask[:, :, None], 3, axis=2) for _ in frames]

    model.inpaint = predict
    frame = np.zeros((90, 130, 3), np.uint8)
    mask = np.zeros((90, 130), np.uint8)
    mask[-10:, -10:] = 255
    result = model([frame, frame], mask)
    np.testing.assert_array_equal(result[1], np.repeat(mask[:, :, None], 3, axis=2))
    assert not frame.any()
    owned = [frame.copy(), frame.copy()]
    assert model(owned, mask, inplace=True) is owned
    np.testing.assert_array_equal(owned, result)


def test_model_merge_is_lazy_atomic_and_reuses_assembled_weights(tmp_path, monkeypatch):
    from hashlib import sha256

    from backend import model_store
    from backend.tools import model_config

    bundled = tmp_path / 'models'
    sttn = bundled / 'sttn-det'
    sttn.mkdir(parents=True)
    (sttn / 'sttn.pth').write_bytes(b'abc')
    spec = {'size': 3, 'sha256': sha256(b'abc').hexdigest()}
    monkeypatch.setattr(model_store, '_BUNDLED', bundled)
    monkeypatch.setattr(model_store, '_MODELS', {
        'sttn': {'directory': 'sttn-det', 'files': {'sttn.pth': spec}},
        'lama': {'directory': 'big-lama', 'files': {'big-lama.pt': {**spec, 'parts': {'a': 2, 'b': 1}}}},
    })
    config = model_config.ModelConfig()
    assert config.STTN_DET_MODEL_PATH.endswith('sttn.pth')
    root = tmp_path / 'models' / 'big-lama'
    root.mkdir(parents=True)
    (root / 'fs_manifest.csv').write_text('filename,filesize,encoding,header\na,2,,\nb,1,,\n')
    (root / 'a').write_bytes(b'ab')
    (root / 'b').write_bytes(b'')
    with pytest.raises(ValueError, match='size'):
        _ = config.LAMA_MODEL_DIR
    target = root / 'big-lama.pt'
    assert not target.exists()
    (root / 'b').write_bytes(b'c')
    assert config.LAMA_MODEL_DIR == str(root)
    (root / 'a').write_bytes(b'xy')
    assert model_config.ModelConfig().LAMA_MODEL_DIR == str(root)
    assert target.read_bytes() == b'abc'


def test_frame_batch_spills_without_shortening_and_cleans_up_on_failure(monkeypatch):
    import weakref
    from unittest.mock import Mock
    from backend.tools.video_io import FramePrefetcher

    monkeypatch.setattr('backend.tools.hardware_accelerator.available_memory', lambda device: 0)
    frames = [np.full((4, 8, 3), i, np.uint8) for i in range(3)]
    cap = Mock()
    cap.read.side_effect = [(True, f) for f in frames[1:]] + [(False, None)]
    reader = FramePrefetcher(cap)
    try:
        with pytest.raises(RuntimeError, match='model failed'):
            with reader.batch(5, (4, 8), frames[0]) as batch:
                np.testing.assert_array_equal(batch, frames)
                mapping = weakref.ref(batch[0]._mmap)
                crop = batch[1][:2]
                batch[1][:] = 10
                assert (batch[1] == 10).all()
                raise RuntimeError('model failed')
        assert (crop == 10).all()
        del crop
        assert mapping() is None
    finally:
        reader.release()


def test_frame_batch_checks_disk_before_spilling(monkeypatch):
    from unittest.mock import Mock
    from backend.tools.video_io import FramePrefetcher

    monkeypatch.setattr('backend.tools.hardware_accelerator.available_memory', lambda device: 0)
    monkeypatch.setattr('shutil.disk_usage', lambda path: Mock(free=0))
    frame = np.zeros((4, 8, 3), np.uint8)
    cap = Mock()
    cap.read.side_effect = [(True, frame), (False, None)]
    reader = FramePrefetcher(cap)
    try:
        with pytest.raises(OSError, match='temporary space'), reader.batch(2, (4, 8), frame):
            pytest.fail('Insufficient temporary space')
    finally:
        reader.release()


def test_prefetcher_remembers_eof_and_propagates_decode_errors():
    import pytest
    from unittest.mock import Mock
    from backend.tools.video_io import FramePrefetcher

    for end in [(False, None), ValueError('decoder failed')]:
        cap = Mock()
        cap.read.side_effect = [(True, 0), end]
        reader = FramePrefetcher(cap, buffer_size=1)
        try:
            assert reader.read() == (True, 0)
            if isinstance(end, Exception):
                with pytest.raises(ValueError, match='decoder failed'):
                    reader.read()
            else:
                assert reader.read() == end
            assert reader.read() == (False, None)
        finally:
            reader.release()
        assert not reader._thread.is_alive()
        cap.release.assert_called_once()
