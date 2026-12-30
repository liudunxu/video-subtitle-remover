import inspect
import sys
from functools import cached_property

import cv2
from tqdm import tqdm

from .model_config import ModelConfig
from .common_tools import cpu_thread_limit, get_readable_path
from .ocr import get_coordinates
from backend.config import config
from backend.job_control import check_cancelled, measure
from backend.scenedetect import scene_detect
from backend.scenedetect.detectors import ContentDetector
from backend.tools.inpaint_tools import is_frame_number_in_ab_sections

# OCR 阈值参数在不同 paddleocr 大版本下的构造参数名映射：
# 2.x 用 det_db_thresh / det_db_box_thresh / det_limit_side_len，
# 3.x（PaddleX 后端）改名为 thresh / box_thresh / limit_side_len。
_DET_PARAM_ALIASES = {
    "det_db_thresh": ("det_db_thresh", "thresh"),
    "det_db_box_thresh": ("det_db_box_thresh", "box_thresh"),
    "det_limit_side_len": ("det_limit_side_len", "limit_side_len"),
    "det_limit_type": ("det_limit_type", "limit_type"),
    "det_db_unclip_ratio": ("det_db_unclip_ratio", "unclip_ratio"),
}

def _accepted_init_params(cls):
    """返回 (形参名集合, 是否带 **kwargs)。取不到签名时保守返回带 **kwargs。"""
    try:
        parameters = inspect.signature(cls.__init__).parameters.values()
    except (TypeError, ValueError):
        return set(), True
    names = set()
    has_var_keyword = False
    for param in parameters:
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_keyword = True
        elif param.name != "self":
            names.add(param.name)
    return names, has_var_keyword


def _map_detector_threshold_kwargs(detector_cls, raw_kwargs):
    """把 det_db_* 形式的阈值 kwargs 映射为当前 paddleocr 版本
    TextDetection 真正接受的参数名。返回 (映射后的 dict, 被跳过的参数名列表)。
    """
    accepted, has_var_keyword = _accepted_init_params(detector_cls)
    mapped = {}
    skipped = []
    for legacy_name, (v2_name, v3_name) in _DET_PARAM_ALIASES.items():
        value = raw_kwargs.get(legacy_name)
        if value is None:
            continue
        if v3_name in accepted:
            mapped[v3_name] = value
        elif v2_name in accepted:
            mapped[v2_name] = value
        elif has_var_keyword:
            # 签名里看不到具体形参（只有 **kwargs）时按 3.x 命名传入，
            # 构造失败会在 text_detector 里回退到无阈值构造。
            mapped[v3_name] = value
        else:
            skipped.append(legacy_name)
    return mapped, skipped


class SubtitleDetect:
    """
    文本框检测类，用于检测视频帧中是否存在文本框
    """

    # 采样间隔，根据视频帧率在 _init_sample_step 中自适应设置
    SAMPLE_STEP = 3

    def __init__(self, video_path, sub_areas=None, sub_area=None,
                 bbox_min_inside_ratio=1.0, ocr_sample_step=0, crop_to_band=False, **kwargs):
        self.video_path = video_path
        self.sub_areas = sub_areas
        if sub_area is not None:
            self.sub_areas = [sub_area]
        # 检测框与字幕区域交集面积占比下限：1.0 = 完全落在区域内才保留（旧行为）
        if bbox_min_inside_ratio is None:
            bbox_min_inside_ratio = 1.0
        self.bbox_min_inside_ratio = max(0.0, min(1.0, float(bbox_min_inside_ratio)))
        # OCR 采样间隔覆盖：0 = 按帧率自适应（旧行为），>=1 时强制（1 = 逐帧）
        self.ocr_sample_step = max(0, int(ocr_sample_step or 0))
        self.crop_to_band = crop_to_band
        self._kwargs = kwargs
        # 构造 TextDetection 被拒收阈值时退化为 predict 层按 box_thresh 过滤低分框
        self._score_filter_min = None
        # find_subtitle_frame_no 结果缓存：同一 detector 实例的视频/区域/阈值
        # 不变，API 默认链路（detector peek + 主 inpaint 流程）会连续调用两次，
        # 缓存可省掉一整遍采样 OCR。
        self._frame_no_box_cache = None
        self._init_sample_step()

    def _init_sample_step(self):
        """根据视频帧率自适应设置采样间隔，保持每秒至少采样8帧。
        ocr_sample_step >= 1 时直接使用覆盖值。"""
        if self.ocr_sample_step >= 1:
            self.SAMPLE_STEP = self.ocr_sample_step
            return
        cap = cv2.VideoCapture(get_readable_path(self.video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps >= 60:
            self.SAMPLE_STEP = 4
        elif fps >= 30:
            self.SAMPLE_STEP = 3
        else:
            self.SAMPLE_STEP = 2

    @cached_property
    def text_detector(self):
        import paddle
        paddle.disable_signal_handler()
        from paddleocr import TextDetection
        model_config = ModelConfig()
        # PaddleX 的 HPI 路径依赖单独的高性能推理插件；普通
        # paddlepaddle-gpu 自带的 `paddle.inference` 不等价于该插件。
        # Vast GPU 镜像走常规 Paddle GPU 推理路径，避免 require_hpip()
        # 在未安装 HPI 插件时抛 DependencyError。
        enable_hpi = _hpi_plugin_available()
        # PaddlePaddle 自带的 CUDA 探测。注意：不能用 torch.cuda.is_available()，
        # PyTorch 有 CUDA 不代表 PaddlePaddle 也有——两者依赖各自绑定的 libcudart。
        # 只有装了 paddlepaddle-gpu（而非 paddlepaddle）时，is_compiled_with_cuda() 才为 True。
        # paddle 2.6.x 没有 paddle.device.is_available()，改用 paddle.device.cuda.device_count() > 0
        # 来探测运行时 GPU 是否真的可见（编译期有 CUDA ≠ 运行时能找到设备）。
        use_gpu = (config.hardwareAcceleration.value and paddle.device.is_compiled_with_cuda()
                   and paddle.device.cuda.device_count() > 0)
        device = "gpu" if use_gpu else "cpu"
        # 把 det_db_* 阈值映射为当前 paddleocr 版本真正接受的参数名
        # （2.x: det_db_thresh/det_db_box_thresh/det_limit_side_len；
        #  3.x: thresh/box_thresh/limit_side_len），否则阈值会被静默忽略，
        # 导致 OCR 灵敏度 preset 完全不生效。
        threshold_kwargs, skipped = _map_detector_threshold_kwargs(TextDetection, self._kwargs)
        if skipped:
            print(f"WARNING: SubtitleDetect thresholds not supported by this paddleocr version, ignored: {skipped}")
            if "det_db_box_thresh" in skipped:
                self._score_filter_min = self._kwargs["det_db_box_thresh"]
        base_kwargs = dict(
            model_name=model_config.DET_MODEL_NAME,
            model_dir=model_config.DET_MODEL_DIR,
            device=device,
            enable_hpi=enable_hpi,
        )
        if not use_gpu:
            accepted, has_kwargs = _accepted_init_params(TextDetection)
            if has_kwargs or "cpu_threads" in accepted:
                base_kwargs["cpu_threads"] = min(10, cpu_thread_limit())  # PaddleOCR defaults to 10.
        try:
            detector = TextDetection(**base_kwargs, **threshold_kwargs)
        except Exception as exc:
            if not threshold_kwargs:
                raise
            # 构造器拒收阈值（版本签名不匹配）：退回无阈值构造，
            # 并在 predict 层用 det_db_box_thresh 过滤低分框作为兜底。
            print(
                f"WARNING: TextDetection rejected OCR thresholds {threshold_kwargs} "
                f"({type(exc).__name__}: {exc}); falling back to model defaults "
                f"+ score filtering"
            )
            self._score_filter_min = self._kwargs.get("det_db_box_thresh")
            detector = TextDetection(**base_kwargs)
        # 验证阈值确实被底层 predictor 接受（paddlex 3.x 会把
        # thresh/box_thresh/limit_side_len 存为 predictor 属性）
        applied = {}
        for name in ("thresh", "box_thresh", "limit_side_len"):
            try:
                applied[name] = getattr(detector.paddlex_predictor, name, None)
            except Exception:
                applied[name] = "?"
        print(f"INFO: SubtitleDetect TextDetection init: device={device}, thresholds={threshold_kwargs or 'default'}, applied={applied}")
        return detector

    def release_model(self):
        """Keep cached boxes but drop the Paddle predictor before loading the repair model."""
        self.__dict__.pop("text_detector", None)
        self._score_filter_min = None

    @staticmethod
    def _box_inside_ratio(box, area):
        """检测框与字幕区域的交集面积 / 检测框面积。area 为 (ymin, ymax, xmin, xmax)。"""
        xmin, xmax, ymin, ymax = box
        s_ymin, s_ymax, s_xmin, s_xmax = area
        inter_w = max(0, min(xmax, s_xmax) - max(xmin, s_xmin))
        inter_h = max(0, min(ymax, s_ymax) - max(ymin, s_ymin))
        box_area = max(1, (xmax - xmin) * (ymax - ymin))
        return (inter_w * inter_h) / float(box_area)

    def _filter_scores(self, res, dt_polys):
        """构造器阈值被拒时的兜底：按 det_db_box_thresh 过滤低分框。"""
        if self._score_filter_min is None or dt_polys is None or len(dt_polys) == 0:
            return dt_polys
        try:
            scores = res["dt_scores"]
        except Exception:
            return dt_polys
        if scores is None or len(scores) != len(dt_polys):
            return dt_polys
        keep = [i for i, score in enumerate(scores) if float(score) >= float(self._score_filter_min)]
        return dt_polys[keep]

    @measure('ocr')
    def detect_subtitle(self, img):
        temp_list = []
        areas = self.sub_areas or []
        offset = 0
        if self.crop_to_band and len(areas) == 1 and self.bbox_min_inside_ratio > 0:
            # Keep context above and below the selection, including for tight boxes.
            top, bottom, _, _ = areas[0]
            offset = max(0, top - 32)
            img = img[offset:bottom + 32]
        for res in self.text_detector.predict(img):
            dt_polys = res['dt_polys']
            dt_polys = self._filter_scores(res, dt_polys)
            if dt_polys is None or len(dt_polys) == 0:
                continue
            for x0, x1, y0, y1 in get_coordinates(dt_polys.tolist()):
                coord = (x0, x1, y0 + offset, y1 + offset)
                if not areas or any(self._box_inside_ratio(coord, a) >= self.bbox_min_inside_ratio for a in areas):
                    temp_list.append(coord)
        return temp_list

    def find_subtitle_frame_no(self, sub_remover=None):
        if self._frame_no_box_cache is not None:
            return self._frame_no_box_cache
        video_cap = cv2.VideoCapture(get_readable_path(self.video_path))
        frame_count = video_cap.get(cv2.CAP_PROP_FRAME_COUNT)
        tbar = tqdm(total=int(frame_count), unit='frame', position=0, file=sys.__stdout__, desc='Subtitle Finding')
        current_frame_no = 0
        # 阶段1：按步长采样，额外检查未落在采样点的末帧。
        sampled_results = {}  # frame_no -> temp_list
        if sub_remover:
            sub_remover.append_output('[处理中] 开始查找字幕...')
        sections = sub_remover.ab_sections if sub_remover else None
        try:
            while video_cap.grab():
                check_cancelled()
                index = current_frame_no
                current_frame_no += 1
                tbar.update(1)
                if not is_frame_number_in_ab_sections(index, sections):
                    continue
                if index % self.SAMPLE_STEP == 0 or current_frame_no == frame_count:
                    ok, frame = video_cap.retrieve()
                    if not ok or frame is None:
                        raise RuntimeError(f'Could not retrieve OCR frame {current_frame_no}')
                    boxes = self.detect_subtitle(frame)
                    if boxes:
                        sampled_results[current_frame_no] = boxes
                if sub_remover and frame_count:
                    sub_remover.progress_total = (100 * current_frame_no / frame_count) // 2
        finally:
            video_cap.release()
            tbar.close()
            self.release_model()
        self.decoded_frame_count = current_frame_no
        # 阶段2：插值填充 — 两个采样帧之间都有字幕时，中间帧也标记为有字幕
        subtitle_frame_no_box_dict = {}
        detected_nos = sorted(sampled_results.keys())
        max_gap = self.SAMPLE_STEP * 2
        for f, next_f in zip(detected_nos, detected_nos[1:]):
            subtitle_frame_no_box_dict[f] = sampled_results[f]
            if next_f - f <= max_gap:
                fill_mask = sampled_results[f]
                for fill_f in range(f + 1, next_f):
                    if not is_frame_number_in_ab_sections(fill_f - 1, sections):
                        break
                    subtitle_frame_no_box_dict[fill_f] = fill_mask
        # 添加最后一个检测帧
        if detected_nos:
            subtitle_frame_no_box_dict[detected_nos[-1]] = sampled_results[detected_nos[-1]]
        subtitle_frame_no_box_dict = self.unify_regions(subtitle_frame_no_box_dict)
        if sub_remover:
            sub_remover.append_output('[结束] 查找字幕完成...')
        self._frame_no_box_cache = subtitle_frame_no_box_dict
        return subtitle_frame_no_box_dict

    @staticmethod
    def split_range_by_scene(intervals, points):
        # 确保离散值列表是有序的
        points.sort()
        # 用于存储结果区间的列表
        result_intervals = []
        # 遍历区间
        for start, end in intervals:
            # 在当前区间内的点
            current_points = [p for p in points if start <= p <= end]

            # 遍历当前区间内的离散点
            for p in current_points:
                # 如果当前离散点不是区间的起始点，添加从区间开始到离散点前一个数字的区间
                if start < p:
                    result_intervals.append((start, p - 1))
                # 更新区间开始为当前离散点
                start = p
            # 添加从最后一个离散点或区间开始到区间结束的区间
            result_intervals.append((start, end))
        # 输出结果
        return result_intervals

    @staticmethod
    def get_scene_div_frame_no(v_path):
        """
        获取发生场景切换的帧号
        """
        scene_div_frame_no_list = []
        scene_list = scene_detect(v_path, ContentDetector())
        for scene in scene_list:
            start, end = scene
            if start.frame_num == 0:
                pass
            else:
                scene_div_frame_no_list.append(start.frame_num + 1)
        return scene_div_frame_no_list

    @staticmethod
    def are_similar(region1, region2):
        """判断两个区域是否相似。"""
        xmin1, xmax1, ymin1, ymax1 = region1
        xmin2, xmax2, ymin2, ymax2 = region2

        return (max(xmin1, xmin2) < min(xmax1, xmax2) and max(ymin1, ymin2) < min(ymax1, ymax2)
                and max(abs(xmin1 - xmin2), abs(xmax1 - xmax2)) <= config.subtitleAreaPixelToleranceXPixel.value
                and max(abs(ymin1 - ymin2), abs(ymax1 - ymax2)) <= config.subtitleAreaPixelToleranceYPixel.value)

    @staticmethod
    def passes_shape_filter(box):
        x0, x1, y0, y1 = box
        return y1-y0 - (x1-x0) <= config.subtitleYXAxisDifferencePixel.value

    @staticmethod
    def editable_boxes(boxes):
        """Keep only frames STTN can edit, without changing the cached OCR result."""
        editable = {}
        previous = accepted = None
        for number, regions in boxes.items():
            # unify_regions shares the same list throughout each stable run.
            if regions is not previous:
                accepted = [box for box in regions if SubtitleDetect.passes_shape_filter(box)]
                previous = regions
            if accepted:
                editable[number] = accepted
        return editable

    def unify_regions(self, raw_regions):
        """连续相似帧逐框取并集，始终用该段首帧判断偏移，避免逐帧漂移。"""
        unified = {}
        anchor = []
        accepted = self.passes_shape_filter
        for key in sorted(raw_regions):
            boxes = raw_regions[key]
            previous = unified.get(key - 1)
            if (previous is not None and len(boxes) == len(anchor)
                    and all(self.are_similar(box, first) for box, first in zip(boxes, anchor))):
                merged = [(min(left, x0), max(right, x1), min(top, y0), max(bottom, y1))
                          for (left, right, top, bottom), (x0, x1, y0, y1) in zip(previous, boxes)]
                # 同段各帧共享一份列表，确认合并不改变长宽筛选结果后再更新。
                if all(accepted(a) == accepted(b) == accepted(c) for a, b, c in zip(previous, boxes, merged)):
                    previous[:] = merged
                    unified[key] = previous
                    continue
            anchor = boxes
            unified[key] = list(boxes)
        return unified

    @staticmethod
    def find_continuous_ranges_with_same_mask(subtitle_frame_no_box_dict):
        ranges = []
        for number in sorted(subtitle_frame_no_box_dict):
            if (ranges and ranges[-1][1] == number-1
                    and subtitle_frame_no_box_dict[number] == subtitle_frame_no_box_dict[number-1]):
                ranges[-1] = (ranges[-1][0], number)
            else:
                ranges.append((number, number))
        return ranges

    @staticmethod
    def filter_and_merge_intervals(intervals, target_length, *, frame_boxes=None):
        """
        合并传入的字幕起始区间，确保区间大小最低为STTN_REFERENCE_LENGTH
        传入 STTN 帧框字典时，先为扩展帧补上所属字幕段的框，再合并推理区间。
        复杂度 O(n log n)，补帧额外遍历扩展区间。
        """
        if not intervals:
            return []
        intervals = sorted(intervals, key=lambda x: x[0])
        # 一次遍历：扩展单点区间，利用排序后的相邻关系 O(n)
        expanded = []
        for i, (start, end) in enumerate(intervals):
            if start == end:  # 单点区间
                prev_end = expanded[-1][1] if expanded else float('-inf')
                next_start = intervals[i + 1][0] if i + 1 < len(intervals) else float('inf')
                half = (target_length - 1) // 2
                new_start = max(1, start - half, prev_end + 1)
                new_end = min(start + half, next_start - 1)
                if new_end < new_start:
                    new_start, new_end = start, start
                expanded.append((new_start, new_end))
            else:
                expanded.append((start, end))
        if frame_boxes is not None:
            for start, end in expanded:
                numbers = range(start, end + 1)
                regions = next(frame_boxes[i] for i in numbers if i in frame_boxes)
                for i in numbers:
                    frame_boxes.setdefault(i, regions)
        # 一次遍历：合并重叠或相邻的短区间 O(n)
        merged = [expanded[0]]
        for start, end in expanded[1:]:
            last_start, last_end = merged[-1]
            last_len = last_end - last_start + 1
            cur_len = end - start + 1
            if (start <= last_end or start == last_end + 1) and (cur_len < target_length or last_len < target_length):
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        return merged


def _hpi_plugin_available() -> bool:
    """Return whether PaddleX high-performance inference should be enabled.

    PaddleOCR 3.x's ``enable_hpi=True`` path goes through PaddleX's HPIP, which is
    a separate C++ binding (shipped via the ``paddle_inference`` wheel) — *not* the
    same as the regular ``paddlepaddle`` / ``paddlepaddle-gpu`` wheel. If it isn't
    installed, enabling HPI raises ``paddlex.utils.deps.DependencyError: The
    high-performance inference plugin is not available``. Keep it disabled in the
    Vast GPU image and use PaddleOCR's regular Paddle GPU path.
    """
    return False
