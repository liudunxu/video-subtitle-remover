import tempfile
import unittest
from pathlib import Path
from http import HTTPStatus
from unittest.mock import Mock, patch

import api


class RemovalOptionsTest(unittest.TestCase):
    def test_invalid_request_body_is_rejected_before_processing(self):
        from io import BytesIO

        for length, body in [("-1", b"{}"), ("3", b"{}"), ("1", b"\xff")]:
            handler = Mock(headers={"Content-Length": length}, rfile=BytesIO(body))
            with self.assertRaises(api.RequestError) as caught:
                api._read_payload(handler)
            self.assertEqual(caught.exception.status, HTTPStatus.BAD_REQUEST)
            if length == "-1":
                self.assertEqual(handler.rfile.tell(), 0)

    def test_upload_path_only_comes_from_multipart_file(self):
        from io import BytesIO

        import requests

        payload = '{"_uploaded_video_path":"/untrusted.mp4"}'
        body = payload.encode()
        handler = Mock(headers={"Content-Length": str(len(body))}, rfile=BytesIO(body))
        assert "_uploaded_video_path" not in api._read_payload(handler)
        with tempfile.TemporaryDirectory() as temp:
            for include_file in (False, True):
                fields = {"payload": (None, payload)}
                if include_file:
                    fields["video"] = ("clip.mp4", b"video")
                req = requests.Request("POST", "http://localhost/", files=fields).prepare()
                handler = Mock(headers=req.headers, rfile=BytesIO(req.body), _async_receive_deadline=None)
                parsed = api._read_payload(handler, Path(temp))
                if include_file:
                    assert parsed["_uploaded_video_path"] == str(Path(temp) / "clip.mp4")
                else:
                    assert "_uploaded_video_path" not in parsed

    def test_default_request_uses_quality_parameters(self):
        options = api._normalize_options({})
        expected = {
            "mode": "sttn",
            "auto_detect_area": True,
            "sttn_skip_detection": False,
            "subtitle_area_deviation_pixel": 12,
            "subtitle_area_deviation_pixel_y": 16,
            "sttn_band_margin": 80,
            "post_lama_refine": False,
            "auto_residual_cleanup": False,
            "post_verify_blur": False,
            "empty_detection_full_inpaint": False,
        }
        self.assertEqual({key: options[key] for key in expected}, expected)

    def test_callers_can_restore_previous_defaults(self):
        previous = {
            "subtitle_area_deviation_pixel": 44,
            "subtitle_area_deviation_pixel_y": 44,
            "sttn_band_margin": 0,
            "post_lama_refine": True,
            "empty_detection_full_inpaint": True,
        }
        options = api._normalize_options({"options": previous})
        self.assertEqual({key: options[key] for key in previous}, previous)

    def test_oversize_sttn_input_falls_back_instead_of_enabling_maximum_size(self):
        from backend.tools.inpaint_tools import resolve_sttn_det_input_size

        options = api._normalize_options({"sttn_input_width": 999, "sttn_input_height": 555})
        self.assertEqual(resolve_sttn_det_input_size({
            "VSR_STTN_INPUT_WIDTH": options["sttn_input_width"],
            "VSR_STTN_INPUT_HEIGHT": options["sttn_input_height"],
        }), (432, 240))

    def test_refinement_mode_still_opts_in(self):
        options = api._normalize_options({"options": {"mode": "sttn_then_lama"}})
        self.assertEqual(options["mode"], "sttn")
        self.assertTrue(options["post_lama_refine"])

    def test_multiline_explicit_opt_out_is_preserved(self):
        options = api._normalize_options({"options": {
            "ocr_preset": "multiline",
            "post_lama_refine": False,
            "auto_residual_cleanup": False,
        }})
        self.assertTrue(options["_explicit_post_lama_refine"])
        self.assertTrue(options["_explicit_auto_residual_cleanup"])
        self.assertFalse(options["post_lama_refine"])
        self.assertFalse(options["auto_residual_cleanup"])

    def test_capabilities_matches_refinement_default(self):
        handler = object.__new__(api.RemoverAPIHandler)
        handler.headers = {}
        handler.path = "/api/capabilities"
        handler._send_json = Mock()
        handler.do_GET()
        status, payload = handler._send_json.call_args.args
        self.assertEqual(status, HTTPStatus.OK)
        self.assertEqual(
            payload["features"]["post_lama_refine_default"],
            api._normalize_options({})["post_lama_refine"],
        )


class SubAreaMarginTest(unittest.TestCase):
    def test_default_margin_is_zero(self):
        self.assertEqual(api._normalize_options({})["sub_area_margin"], 0)

    def test_top_level_key_is_whitelisted(self):
        self.assertEqual(api._normalize_options({"sub_area_margin": 24})["sub_area_margin"], 24)

    def test_margin_expands_all_sides(self):
        self.assertEqual(
            api._expand_sub_area((100, 200, 50, 300), 1920, 1080, 16),
            [84, 216, 34, 316],
        )

    def test_expansion_is_clamped_to_frame(self):
        self.assertEqual(
            api._expand_sub_area((4, 1076, 2, 1918), 1920, 1080, 40),
            [0, 1080, 0, 1920],
        )

    def test_zero_margin_still_clamps_out_of_bounds_area(self):
        self.assertEqual(
            api._expand_sub_area((100, 5000, 50, 300), 1920, 1080, 0),
            [100, 1080, 50, 300],
        )

    def test_area_outside_frame_is_rejected(self):
        for area, margin in [((2000, 3000, 50, 300), 0), ((1080, 1100, 50, 300), 16),
                             ((10, 100, 1920, 1950), 32)]:
            with self.subTest(area=area), self.assertRaises(api.RequestError) as ctx:
                api._expand_sub_area(area, 1920, 1080, margin)
            self.assertEqual(ctx.exception.status, HTTPStatus.BAD_REQUEST)


class RemovalAreaRoutingTest(unittest.TestCase):
    def test_automatic_area_spreads_hits_across_video_before_stopping(self):
        import numpy as np

        frame = np.zeros((800, 180, 3), np.uint8)
        for options, count in [({}, 8), ({"early_stop_hit_frames": 3}, 3),
                               ({"sample_count": 12, "early_stop_hit_frames": 0}, 12)]:
            payload = {"_uploaded_video_path": __file__, "detect_options": options}
            with (
                self.subTest(options=options),
                patch("cv2.VideoCapture") as capture,
                patch("backend.tools.subtitle_detect.SubtitleDetect.detect_subtitle") as ocr,
                patch.object(api, "_run_subtitle_remover", side_effect=api.RequestError(422, "model boundary")) as run,
            ):
                cap = capture.return_value
                cap.get.side_effect = [240, 25, 180, 800]
                cap.read.return_value = (True, frame)
                # Opening titles occupy a different band from the later dialogue.
                ocr.side_effect = lambda crop: [(20, 160, 20, 50) if cap.set.call_args.args[1] < 80
                                               else (20, 160, 300, 330)]
                with self.assertRaisesRegex(api.RequestError, "model boundary"):
                    api._process_removal(payload, "test", None, 0, "test", Mock())
                sampled = [c.args[1] for c in cap.set.call_args_list]
                self.assertEqual(ocr.call_count, count)
                self.assertEqual({index // 80 for index in sampled}, {0, 1, 2})
                self.assertGreaterEqual(run.call_args.args[1][1], 682)

    def test_automatic_area_checks_remaining_samples_once_if_too_few_hits(self):
        import numpy as np

        options = api._normalize_detect_options({"sample_count": 8, "early_stop_hit_frames": 3})
        with patch("cv2.VideoCapture") as capture, patch(
            "backend.tools.subtitle_detect.SubtitleDetect.detect_subtitle", return_value=[]
        ):
            cap = capture.return_value
            cap.get.side_effect = [80, 25, 180, 100]
            cap.read.return_value = (True, np.zeros((100, 180, 3), np.uint8))
            result = api._run_subtitle_area_detection("sample.mp4", None, options, for_removal=True)
            self.assertCountEqual(result["frames_sampled"], api._sample_frame_numbers(80, 8))
            self.assertIsNone(result["sub_area"])

    def test_glyph_auto_area_is_full_width_but_explicit_and_legacy_stay_unchanged(self):
        detected = [831, 1871, 108, 1066]
        explicit = [1400, 1600, 100, 980]
        cases = [
            ('sttn', 'glyph', None, True, [831, 1871, 0, 1080]),
            ('propainter', 'glyph', None, True, [831, 1871, 0, 1080]),
            ('sttn', 'rectangle', None, True, detected),
            ('sttn', 'glyph', explicit, True, explicit),
            ('propainter', 'glyph', explicit, True, explicit),
            ('sttn', 'glyph', None, False, None),
        ]
        for mode, strategy, supplied, auto, expected in cases:
            with self.subTest(mode=mode, strategy=strategy, supplied=supplied, auto=auto):
                with tempfile.TemporaryDirectory() as temp:
                    source = Path(temp)/'source.mp4'
                    source.touch()
                    payload = {'_uploaded_video_path': str(source), 'options': {
                        'mode': mode, 'mask_strategy': strategy, 'auto_detect_area': auto,
                    }}
                    if supplied is not None:
                        payload['sub_area'] = supplied
                    handler = object.__new__(api.RemoverAPIHandler)
                    handler.headers = {}
                    handler.path = '/api/remove-subtitle'
                    handler._send_json = Mock()
                    # Exercise the real request routing up to the model boundary.
                    with patch.object(api, 'WORK_DIR', Path(temp)), patch.object(
                        api, '_read_payload', return_value=payload
                    ), patch.object(api, '_sweep_stale_job_dirs'), patch.object(
                        api, '_set_job_progress'
                    ), patch.object(api, '_probe_video_stream_geometry', return_value={
                        'width': 1080, 'height': 1920,
                    }), patch.object(api, '_run_subtitle_area_detection', return_value={
                        'sub_area': detected, 'video_size': {'width': 1080, 'height': 1920},
                    }) as detect, patch.object(api, '_run_subtitle_remover', side_effect=
                        api.RequestError(HTTPStatus.UNPROCESSABLE_ENTITY, 'model boundary')
                    ) as run:
                        handler.do_POST()
                    run.assert_called_once()
                    area = run.call_args.args[1]
                    self.assertEqual(list(area) if area is not None else None, expected)
                    self.assertEqual(detect.call_count, int(supplied is None and auto))
                    self.assertEqual(handler._send_json.call_args.args,
                                     (HTTPStatus.UNPROCESSABLE_ENTITY, {'error': 'model boundary'}))


class RemovalExecutionTest(unittest.TestCase):
    def test_area_sampling_skips_seeks_for_adjacent_frames_and_stops_on_hits(self):
        import cv2
        import numpy as np

        frame = np.zeros((100, 180, 3), np.uint8)
        options = api._normalize_detect_options({"detect_options": {"sample_count": 4, "early_stop_hit_frames": 2}})
        for count, expected in [(0, [1, 2]), (4, [1, 2]), (16, [2, 6])]:
            with self.subTest(count=count), patch("cv2.VideoCapture") as capture, \
                    patch("backend.tools.subtitle_detect.SubtitleDetect.detect_subtitle",
                          return_value=[(32, 78, 19, 29), (82, 135, 19, 29)]):
                cap = capture.return_value
                cap.get.side_effect = [count, 25, 180, 100]
                cap.read.return_value = (True, frame)
                result = api._run_subtitle_area_detection("sample.mp4", None, options)
                self.assertEqual(result["frames_sampled"], expected)
                self.assertEqual([c.args for c in cap.set.call_args_list],
                                 [(cv2.CAP_PROP_POS_FRAMES, i-1) for i in expected if count == 16])
                capture.assert_called_once()
                cap.release.assert_called_once()

    def test_sttn_skip_does_not_disable_lama_or_propainter_ocr_options(self):
        for mode in ("lama", "propainter"):
            options = api._normalize_options({"mode": mode, "sttn_skip_detection": True, "ocr_preset": "fast"})
            with patch("backend.main.SubtitleRemover") as cls:
                remover = cls.return_value
                remover.run.side_effect = RuntimeError("model boundary")
                with self.assertRaisesRegex(RuntimeError, "model boundary"):
                    api._run_subtitle_remover(Path("unused"), None, options)
                self.assertIs(remover.sub_detector.crop_to_band, True)

    def test_speed_presets_crop_and_restore_y_before_filtering(self):
        import numpy as np

        frame = np.zeros((480, 800, 3), np.uint8)
        area = (300, 380, 50, 700)
        for preset, offset in [('default', 0), ('fuzzy', 0), ('fast', 268), ('turbo', 268)]:
            options = api._normalize_options({'ocr_preset': preset, 'ocr_sample_step': 1, 'ocr_bbox_y_pad': 2})
            detector = api._removal_detector('unused', area, options)
            detector.text_detector = Mock()
            boxes = np.array([[[x, 320], [x+50, 320], [x+50, 350], [x, 350]] for x in [10, 100]])
            boxes[:, :, 1] -= offset
            detector.text_detector.predict.return_value = [{'dt_polys': boxes}]
            self.assertEqual(detector.detect_subtitle(frame), [(100, 150, 318, 352)])
            self.assertEqual(detector.text_detector.predict.call_args.args[0].shape[0], 144 if offset else 480)

    def test_request_overrides_are_restored_on_model_failure(self):
        from backend import config
        cfg = config.config
        previous = (cfg.inpaintMode.value, cfg.sttnNeighborStride.value, getattr(config, 'STTN_BAND_MARGIN', None))
        options = api._normalize_options({'mode': 'lama', 'sttn_neighbor_stride': 9, 'sttn_band_margin': 123})
        with patch.object(api, '_run_rectangle_remover', side_effect=RuntimeError('failed')):
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                api._run_subtitle_remover(Path('unused'), None, options)
        self.assertEqual((cfg.inpaintMode.value, cfg.sttnNeighborStride.value, config.STTN_BAND_MARGIN), previous)

    def test_blur_keeps_box_order_and_zero_options(self):
        from contextlib import nullcontext
        import numpy as np
        import cv2

        frame = np.random.default_rng(0).integers(0, 256, (42, 100, 3), dtype=np.uint8)
        expected = frame.copy()
        expected[8:25, 52:87] = cv2.GaussianBlur(frame[8:25, 52:87], (5, 5), 0)
        options = api._normalize_options({'mode': 'blur_cover', 'blur_kernel': 5, 'blur_passes': 1,
                                         'blur_temporal_window': 0, 'blur_pad': 0, 'blur_feather': 0})
        with patch('backend.main.SubtitleRemover') as cls, patch.object(api, '_removal_detector') as detect:
            obj = cls.return_value
            obj.video_output.return_value = nullcontext()
            obj.video_out_path = "result.mp4"
            obj.video_cap.read.side_effect = [(True, frame), (False, None)]
            obj.frame_count = 1
            detect.return_value.find_subtitle_frame_no.return_value = {1: [(52, 87, 8, 25)], 2: [(5, 20, 8, 25)]}
            api._run_blur_cover('unused', None, options)
            np.testing.assert_array_equal(obj.video_writer.write.call_args.args[0], expected)

    def test_lama_alpha_and_fast_mode(self):
        from contextlib import nullcontext
        from backend import config
        import numpy as np

        for fast in (True, False):
            obj = Mock(frame_width=200, frame_height=140, mask_size=(140, 200), frame_count=1)
            obj.video_output.return_value = nullcontext()
            image = np.full((140, 200, 3), 10, np.uint8)
            obj.video_cap.read.side_effect = [(True, image), (False, None)]
            obj.lama_inpaint.inpaint.return_value = np.full_like(image, 123)
            with (
                patch.object(config, "LAMA_SUPER_FAST", fast, create=True),
                patch("cv2.inpaint", return_value=np.full_like(image, 80)) as telea,
            ):
                api._run_lama_area_remover(obj, (50, 90, 70, 130))
            self.assertEqual(telea.call_count, int(fast))
            self.assertEqual(obj.lama_inpaint.inpaint.call_count, int(not fast))
            output = obj.video_writer.write.call_args.args[0]
            self.assertEqual(int(output[70, 100, 0]), 80 if fast else 123)
            np.testing.assert_array_equal(output[0, 0], image[0, 0])

    def test_postprocess_masks_keep_glyphs_and_honor_zero_thresholds(self):
        import cv2
        import numpy as np

        frame = np.full((36, 80, 3), 50, np.uint8)
        expected = np.zeros(frame.shape[:2], np.uint8)
        expected[8:12, 10:14] = expected[20:24, 42:46] = 255
        frame[expected > 0] = 255
        frame[5, 30] = 255
        frame[16:22, 65] = 255
        options = api._normalize_options({
            "post_refine_diff_threshold": 0, "post_refine_dark_threshold": 0,
            "post_refine_edge_threshold": 0, "post_refine_dilate": 1,
            "residual_dark_nbhd_radius": 0, "residual_dark_vertical_strip_px": 0,
        })
        np.testing.assert_array_equal(api._residual_text_mask(frame, options), expected)
        with patch("cv2.Canny") as canny:
            trace = api._text_trace_mask(frame, frame, None, options)
            canny.assert_not_called()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        np.testing.assert_array_equal(trace, cv2.dilate(expected, kernel))

    def test_verification_uses_samples_once_and_includes_last_decoded_frame(self):
        from contextlib import nullcontext
        import numpy as np

        sample, render, write = Mock(), Mock(), Mock()
        sample.get.side_effect = [25, 80, 36, 3]  # Metadata undercounts the five actual frames.
        sample.grab.side_effect = [True] * 5 + [False]
        frames = [np.zeros((36, 80, 3), np.uint8) for _ in range(5)]
        frames[-1][12, 15] = 255
        sample.retrieve.side_effect = [(True, frame) for frame in frames[::2]]
        render.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
        options = api._normalize_options({"post_verify_blur_sample_every": 2,
                                          "post_verify_blur_boundary": 2, "post_verify_blur_kernel": 5})
        with (
            patch("cv2.VideoCapture", side_effect=[sample, render]),
            patch("backend.tools.subtitle_detect.SubtitleDetect") as detector,
            patch.object(api, "_postprocess_output", return_value=nullcontext(write)),
        ):
            detect = detector.return_value.detect_subtitle
            detect.side_effect = [[], [], [(5, 25, 5, 20)], []]
            result = api._run_post_verify_blur("test.mp4", None, options)
        self.assertEqual(result, Path("test_verified_blur.mp4"))
        self.assertEqual(sample.retrieve.call_count, 3)
        sample.release.assert_called_once()
        self.assertEqual(detect.call_count, 4)  # Only frame 4 needs another OCR call.
        self.assertEqual([c.args[1] for c in write.call_args_list], [False] * 4 + [True])
        self.assertLess(int(frames[-1][12, 15, 0]), 255)

    def test_verification_samples_off_stride_tail_and_accepts_exact_ratio(self):
        from contextlib import nullcontext
        import numpy as np

        for count, step, hits, limit in [(4, 2, 1, 25), (100, 1, 29, 29), (100, 1, 30, 29)]:
            sample, render, write = Mock(), Mock(), Mock()
            sample.get.side_effect = [25, 24, 16, count]
            sample.grab.side_effect = [True] * count + [False]
            frames = [np.zeros((16, 24, 3), np.uint8) for _ in range(count)]
            for frame in frames[-hits:]:
                frame[8, 10] = 255
            sample.retrieve.side_effect = lambda: (True, frames[sample.grab.call_count - 1])
            render.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
            options = api._normalize_options({"post_verify_blur_sample_every": step, "post_verify_blur_boundary": 0,
                                              "post_verify_blur_max_ratio": limit, "post_verify_blur_kernel": 5})
            with (
                self.subTest(count=count, hits=hits),
                patch("cv2.VideoCapture", side_effect=[sample, render]),
                patch("backend.tools.subtitle_detect.SubtitleDetect") as detector,
                patch.object(api, "_postprocess_output", return_value=nullcontext(write)),
            ):
                detect = detector.return_value.detect_subtitle
                detect.side_effect = lambda crop: [(5, 18, 4, 12)] if crop[8, 10, 0] else []
                result = api._run_post_verify_blur("test.mp4", None, options)
                self.assertEqual(detect.call_count, 3 if step == 2 else count)
                if 100 * hits > limit * count:
                    self.assertEqual(result, Path("test.mp4"))
                    render.read.assert_not_called()
                else:
                    self.assertEqual(result, Path("test_verified_blur.mp4"))
                    self.assertEqual([c.args[1] for c in write.call_args_list], [False] * (count - hits) + [True] * hits)

    def test_zero_verification_limit_skips_sampling(self):
        with patch("cv2.VideoCapture") as capture:
            cap = capture.return_value
            cap.get.side_effect = [25, 80, 36, 4]
            options = api._normalize_options({"post_verify_blur_max_ratio": 0})
            self.assertEqual(api._run_post_verify_blur("test.mp4", None, options), Path("test.mp4"))
            cap.grab.assert_not_called()
            cap.release.assert_called_once()

    def test_verification_retries_ocr_once_and_distinguishes_failure_from_empty(self):
        import numpy as np

        error = RuntimeError("private details")
        for results, success in [([[]], True), ([error, []], True), ([error, error], False), ([], False)]:
            with (
                self.subTest(results=results),
                patch("cv2.VideoCapture") as capture,
                patch("backend.tools.subtitle_detect.SubtitleDetect") as detector,
                patch("builtins.print") as log,
            ):
                cap = capture.return_value
                cap.get.side_effect = [25, 24, 16, 1]
                cap.grab.side_effect = [True, False] if results else [False]
                cap.retrieve.return_value = True, np.zeros((16, 24, 3), np.uint8)
                detect = detector.return_value.detect_subtitle
                detect.side_effect = results
                if success:
                    self.assertEqual(api._run_post_verify_blur("in.mp4", None, {}), Path("in.mp4"))
                else:
                    with self.assertRaises(api.RequestError) as caught:
                        api._run_post_verify_blur("in.mp4", None, {})
                    self.assertEqual(caught.exception.status, HTTPStatus.INTERNAL_SERVER_ERROR)
                    self.assertNotIn("private details", str(caught.exception))
                self.assertEqual(detect.call_count, len(results))
                self.assertNotIn("private details", str(log.call_args_list))
                cap.release.assert_called_once()

    def test_residual_cleanup_does_not_rescan_after_final_pass(self):
        from contextlib import nullcontext
        import numpy as np

        frame = np.zeros((40, 80, 3), np.uint8)
        frame[15:20, 20:30] = 255
        options = api._normalize_options({"residual_max_passes": 1, "residual_dilate_iters": 0})
        with (
            patch("cv2.VideoCapture") as capture,
            patch.object(api, "_postprocess_output", return_value=nullcontext(Mock())),
            patch.object(api, "_residual_text_mask", wraps=api._residual_text_mask) as mask,
        ):
            capture.return_value.get.side_effect = [80, 40, 25, 1]
            capture.return_value.read.side_effect = [(True, frame), (False, None)]
            result = api._run_residual_cleanup("in.mp4", "out.mp4", None, options)
            self.assertEqual(result, Path("out.mp4"))
            mask.assert_called_once()
            self.assertFalse(frame.any())

    def test_postprocess_skips_no_op_and_replays_prefix_only_once(self):
        source, output = Path('source.mp4'), Path('result.mp4')
        with patch('backend.tools.video_io.FFmpegVideoWriter') as writer, \
                patch('backend.tools.ffmpeg_cli.mux_audio_onto_video') as mux, patch('cv2.VideoCapture') as capture:
            with api._postprocess_output(Mock(), source, output, 25, (4, 4)) as write:
                write(1)
            writer.assert_not_called()
            mux.assert_not_called()
            capture.return_value.read.return_value = (True, 1)
            with api._postprocess_output(Mock(), source, output, 25, (4, 4)) as write:
                write(1)
                write(2, changed=True)
                write(3)
            self.assertEqual([c.args[0] for c in writer.return_value.write.call_args_list], [1, 2, 3])
            capture.return_value.release.assert_called_once()
            writer.return_value.release.assert_called_once()
            mux.assert_called_once()
            self.assertFalse(mux.call_args.args[0].exists())

    def test_postprocess_fails_and_cleans_up_on_encoder_failure(self):
        with patch('backend.tools.video_io.FFmpegVideoWriter') as writer, \
                patch('backend.tools.ffmpeg_cli.mux_audio_onto_video') as mux:
            writer.return_value.release.side_effect = RuntimeError("encoder failed")
            cap = Mock()
            with self.assertRaisesRegex(RuntimeError, "encoder failed"):
                with api._postprocess_output(cap, 'input', 'output', 25, (4, 4)) as write:
                    write(1, changed=True)
            cap.release.assert_called_once()
            mux.assert_not_called()
            self.assertFalse(Path(writer.call_args.args[0]).parent.exists())


if __name__ == "__main__":
    unittest.main()
