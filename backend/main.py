import multiprocessing
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path

import cv2
import torch
from tqdm import tqdm

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import config, InpaintMode, SubtitleDetectMode
from backend.job_control import check_cancelled
from backend.tools.hardware_accelerator import HardwareAccelerator, prefetch_limit
from backend.tools.common_tools import is_video_or_image, is_image_file, get_readable_path, read_image
from backend.tools.inpaint_tools import create_mask, batch_generator, expand_frame_ranges
from backend.tools.model_config import ModelConfig
from backend.tools.ffmpeg_cli import mux_audio_onto_video
from backend.tools.subtitle_detect import SubtitleDetect
from backend.tools.video_io import FramePrefetcher, FFmpegVideoWriter

_INPAINT_MODE_NAMES = {
    InpaintMode.STTN_AUTO: 'STTN智能擦除',
    InpaintMode.STTN_DET: 'STTN字幕检测',
    InpaintMode.LAMA: 'LAMA',
    InpaintMode.PROPAINTER: 'ProPainter',
    InpaintMode.OPENCV: 'OpenCV',
}

_SUBTITLE_DETECT_MODE_NAMES = {
    SubtitleDetectMode.PP_OCRv5_MOBILE: '快速',
    SubtitleDetectMode.PP_OCRv5_SERVER: '精准',
}


class SubtitleRemover:
    def __init__(self, vd_path, *, sub_area=None):
        self.sub_areas = [sub_area] if sub_area is not None else []
        self.hardware_accelerator = HardwareAccelerator.instance()
        self.hardware_accelerator.set_enabled(config.hardwareAcceleration.value)
        self.model_config = ModelConfig()
        self.video_path = vd_path
        self.video_cap = cv2.VideoCapture(get_readable_path(vd_path))
        self.frame_count = round(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.video_cap.get(cv2.CAP_PROP_FPS)
        self.frame_width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.size = (self.frame_width, self.frame_height)
        self.mask_size = (self.frame_height, self.frame_width)
        self.is_picture = is_image_file(vd_path)
        source = Path(vd_path).absolute()
        target = source.parent / 'no_sub' / source.name if self.is_picture else source.with_name(source.stem+'_no_sub.mp4')
        self.video_out_path = str(target)
        self.progress_total = 0
        self.ab_sections = None

    @contextmanager
    def video_output(self):
        """Start FFmpeg only for real edits and clean up failed encodes."""
        with tempfile.TemporaryDirectory() as folder:
            silent = Path(folder) / 'silent.mp4'
            try:
                self.video_writer = FFmpegVideoWriter(str(silent), self.fps, self.size)
                try:
                    yield
                finally:
                    self.video_writer.release()
            finally:
                self.video_cap.release()
            mux_audio_onto_video(silent, self.video_path, self.video_out_path)

    def update_progress(self, tbar, increment):
        tbar.update(increment)
        if tbar.total:
            # The OCR scan owns the first half of a detection-driven job.
            start = 0 if config.inpaintMode.value == InpaintMode.STTN_AUTO else 50
            self.progress_total = min(100, start + int((100-start) * tbar.n / tbar.total))

    def append_output(self, *args):
        print(*args)

    def sttn_auto_mode(self, tbar):
        from backend.inpaint.sttn_auto_inpaint import STTNAutoInpaint
        model = STTNAutoInpaint(self.hardware_accelerator.device, self.model_config.STTN_AUTO_MODEL_PATH)
        model(self, tbar)

    def _video_model(self):
        mode = config.inpaintMode.value
        if mode == InpaintMode.STTN_DET:
            from backend.inpaint.sttn_det_inpaint import STTNDetInpaint
            return STTNDetInpaint(self.hardware_accelerator.device, self.model_config.STTN_DET_MODEL_PATH)
        if mode == InpaintMode.LAMA:
            return self.lama_inpaint
        if mode == InpaintMode.PROPAINTER:
            from backend.inpaint.propainter_inpaint import PropainterInpaint
            device = self.hardware_accelerator.device if self.hardware_accelerator.has_cuda() else torch.device("cpu")
            return PropainterInpaint(device, self.model_config.PROPAINTER_MODEL_DIR, config.propainterMaxLoadNum.value)
        if mode == InpaintMode.OPENCV:
            from backend.inpaint.opencv_inpaint import OpenCVInpaint
            return OpenCVInpaint()
        raise ValueError(f'Unsupported inpaint mode: {mode}')

    def video_inpaint(self, tbar, model=None):
        detector = getattr(self, 'sub_detector', None) or SubtitleDetect(self.video_path, self.sub_areas)
        boxes = detector.find_subtitle_frame_no(sub_remover=self)
        mode = config.inpaintMode.value
        sttn = mode == InpaintMode.STTN_DET
        if sttn:
            boxes = SubtitleDetect.editable_boxes(boxes)
        if not boxes:
            raise ValueError('未检测到任何字幕，请检查文件和选区')
        intervals = detector.find_continuous_ranges_with_same_mask(boxes)
        propainter = mode == InpaintMode.PROPAINTER
        inplace = model is None and mode != InpaintMode.OPENCV
        if propainter:
            intervals = detector.split_range_by_scene(intervals, detector.get_scene_div_frame_no(self.video_path))
            limit = config.propainterMaxLoadNum.value
        else:
            if model is None:
                model = self._video_model()
            intervals = expand_frame_ranges(intervals, config.subtitleTimelineBackwardFrameCount.value,
                                            config.subtitleTimelineForwardFrameCount.value)
            intervals = detector.filter_and_merge_intervals(intervals, config.sttnReferenceLength.value,
                                                            frame_boxes=boxes if sttn else None)
            if mode == InpaintMode.LAMA:
                limit = model.batch_size
            elif mode == InpaintMode.OPENCV:
                limit = 1
            else:
                limit = config.getSttnMaxLoadNum()
        # The OCR scan counted actual frames. Container metadata may differ.
        count = getattr(detector, 'decoded_frame_count', self.frame_count)
        ends = {start: min(end, count) if count else end for start, end in intervals}
        reader = FramePrefetcher(self.video_cap, buffer_size=prefetch_limit(self.mask_size, limit))
        index = 0
        try:
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                index += 1
                if index not in ends:
                    self.video_writer.write(frame)
                    self.update_progress(tbar, 1)
                    continue

                # OCR intervals are one-based and inclusive. Batch indices before decoding.
                numbers = range(index, ends[index]+1)
                previous_coords = None
                if propainter:
                    mask = create_mask(self.mask_size, boxes[index])
                elif not sttn:
                    coords = list(dict.fromkeys(
                        tuple(box) for i in numbers for box in boxes.get(i, ()) if SubtitleDetect.passes_shape_filter(box)
                    ))
                    mask = create_mask(self.mask_size, coords)
                for chunk in batch_generator(numbers, limit):
                    check_cancelled()
                    frame_boxes = None
                    if sttn:
                        coords = boxes[chunk[0]]
                        if any(boxes[i] != coords for i in chunk):
                            # The union locates crop bands only. Each frame keeps its own holes.
                            frame_boxes = [boxes[i] for i in chunk]
                            coords = list(dict.fromkeys(tuple(box) for group in frame_boxes for box in group))
                        if previous_coords != coords:
                            mask = create_mask(self.mask_size, coords)
                            previous_coords = coords
                    first = frame if chunk[0] == index else None
                    with reader.batch(len(chunk), self.mask_size, first) as batch:
                        if len(batch) != len(chunk):
                            raise RuntimeError(f'Incomplete video while reading frame {chunk[len(batch)]}')
                        index = chunk[-1]
                        if propainter and len(batch) == 1:
                            results = [self.lama_inpaint.inpaint(batch[0], mask)]
                        elif frame_boxes is not None:
                            results = model(batch, mask, inplace=inplace, frame_boxes=frame_boxes)
                        else:
                            if model is None:
                                model = self._video_model()
                            results = model(batch, mask, inplace=True) if inplace else model(batch, mask)
                        check_cancelled()
                        if len(results) != len(batch):
                            raise RuntimeError('Model returned incomplete video frames')
                        for result in results:
                            self.video_writer.write(result)
                        self.update_progress(tbar, len(batch))
                        del batch, results, result
        finally:
            reader.stop()
        if index != getattr(detector, 'decoded_frame_count', index):
            raise RuntimeError('Frame count changed between OCR and inpainting')

    def run(self):
        start_time = time.monotonic()
        if not self.sub_areas:
            self.append_output('未设置字幕区域，将对全屏进行处理，最终效果可能不理想')
            self.sub_areas.append((0, self.frame_height, 0, self.frame_width))
        self.append_output(f'字幕区域: {self.sub_areas}')
        Path(self.video_out_path).parent.mkdir(parents=True, exist_ok=True)
        if self.is_picture:
            self.video_cap.release()
            image = read_image(self.video_path)
            if image is None:
                raise ValueError('读取图片失败')
            detector = getattr(self, 'sub_detector', None) or SubtitleDetect(self.video_path, self.sub_areas)
            boxes = detector.detect_subtitle(image)
            if boxes:
                image = self.lama_inpaint.inpaint(image, create_mask(image.shape[:2], boxes))
            cv2.imencode(Path(self.video_out_path).suffix, image)[1].tofile(self.video_out_path)
        else:
            self.log_model()
            mode = config.inpaintMode.value
            with tqdm(total=self.frame_count, unit='frame', file=sys.__stdout__, desc='Subtitle Removing') as tbar, self.video_output():
                if mode == InpaintMode.STTN_AUTO:
                    self.sttn_auto_mode(tbar)
                else:
                    self.video_inpaint(tbar)
        self.append_output(f'[完成] 字幕移除成功, 文件已保存到 {self.video_out_path}')
        self.append_output(f'处理时间: {round(time.monotonic() - start_time)}秒')
        self.progress_total = 100

    def log_model(self):
        model_friendly_name = _INPAINT_MODE_NAMES[config.inpaintMode.value]
        model_device = 'CPU'
        if config.inpaintMode.value != InpaintMode.OPENCV and self.hardware_accelerator.has_accelerator():
            accelerator_name = self.hardware_accelerator.accelerator_name
            if accelerator_name == 'DirectML' and config.inpaintMode.value in [InpaintMode.STTN_AUTO, InpaintMode.STTN_DET]:
                model_device = 'DirectML'
            if self.hardware_accelerator.has_cuda() or (
                    self.hardware_accelerator.has_mps() and config.inpaintMode.value != InpaintMode.PROPAINTER):
                model_device = accelerator_name
        self.append_output(f'去除字幕模型: {model_friendly_name} ({model_device})')
        providers = ", ".join(self.hardware_accelerator.onnx_providers)
        providers_str = f" ({providers})" if providers else ""
        detect_mode_name = _SUBTITLE_DETECT_MODE_NAMES[config.subtitleDetectMode.value]
        self.append_output(f'字幕检测模型: {detect_mode_name}{providers_str}')

    @cached_property
    def lama_inpaint(self):
        from backend.inpaint.lama_inpaint import LamaInpaint
        model_path = os.path.join(self.model_config.LAMA_MODEL_DIR, 'big-lama.pt')
        device = self.hardware_accelerator.device if self.hardware_accelerator.has_cuda() or self.hardware_accelerator.has_mps() else torch.device("cpu")
        return LamaInpaint(device, model_path)


def main():
    from backend.tools.args_handler import parse_args
    args = parse_args()
    if not is_video_or_image(args.input) or not Path(args.input).is_file():
        raise SystemExit('Input must be an existing video or image file')
    if args.output and Path(args.input).resolve() == Path(args.output).resolve():
        raise SystemExit('Output must be different from input')
    sr = SubtitleRemover(args.input)
    sr.sub_areas = args.subtitle_area_coords
    if args.output:
        sr.video_out_path = args.output
    config.inpaintMode.value = args.inpaint_mode
    sr.run()


if __name__ == '__main__':
    multiprocessing.set_start_method("spawn")
    main()
