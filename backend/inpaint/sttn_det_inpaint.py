import os
from typing import List

import cv2
import numpy as np

from backend.inpaint.sttn.network_sttn import InpaintGenerator
from backend.inpaint.utils.sttn_utils import STTNInference
from backend.tools.inpaint_tools import (
    get_inpaint_area_by_mask, get_band_driven_split_h, resize_mask_coverage, resolve_sttn_det_input_size,
)
from backend.tools.video_io import original_bands

FEATHER_SIGMA = 2.0


class STTNDetInpaint(STTNInference):
    def __init__(self, device, model_path):
        super().__init__(device, model_path, InpaintGenerator)
        # 模型输入用的宽和高（请求级 sttn_input_width/height 优先，其次
        # env VSR_STTN_INPUT_WIDTH/HEIGHT；受 STTN 注意力 patch 网格约束，
        # 仅允许 432/240 的整数倍且封顶 864x480）。
        # 注意：api.py 的动态覆盖是 setattr 到 backend.config **模块**上的
        # （与 STTN_SKIP_DETECTION/LAMA_SUPER_FAST 同模式），必须读模块属性，
        # 读 config 单例会静默落空（曾导致 864 选项实际跑 432）。
        import backend.config as _config_module
        _size_environ = dict(os.environ)
        for _env_name, _attr in (
            ("VSR_STTN_INPUT_WIDTH", "STTN_INPUT_WIDTH"),
            ("VSR_STTN_INPUT_HEIGHT", "STTN_INPUT_HEIGHT"),
        ):
            _val = getattr(_config_module, _attr, None)
            if _val:
                _size_environ[_env_name] = str(_val)
        self.model_input_width, self.model_input_height = resolve_sttn_det_input_size(_size_environ)
        # mask 驱动的 crop 带高余量（请求级 sttn_band_margin 优先，其次
        # env VSR_STTN_BAND_MARGIN）。余量越大，模型能"看到"的周边纹理
        # 上下文越多，大片结构纹理（如针织）的合成越自然。
        _margin_override = getattr(_config_module, "STTN_BAND_MARGIN", None)
        try:
            self.band_margin = max(0, min(400, int(
                _margin_override if _margin_override is not None
                else os.environ.get("VSR_STTN_BAND_MARGIN", "40")
            )))
        except (TypeError, ValueError):
            self.band_margin = 40

    def __call__(self, input_frames: List[np.ndarray], input_mask: np.ndarray, *, inplace=False):
        """
        :param input_frames: 原视频帧
        :param mask: 字幕区域mask
        """
        height, width = input_mask.shape
        split_h = get_band_driven_split_h(input_mask, height, width, self.band_margin)
        split_h = min(max(split_h, self.model_input_height), height)
        areas = get_inpaint_area_by_mask(width, height, split_h, input_mask)
        size = (self.model_input_width, self.model_input_height)
        output = input_frames if inplace else [frame.copy() for frame in input_frames]
        for y0, y1, frames in original_bands(input_frames, areas, inplace, size):
            # The whole batch shares this mask. Keep thin strokes when downsampling.
            mask = input_mask[y0:y1]
            scaled_mask = resize_mask_coverage(mask, size)
            predictions = self.inpaint(frames, [scaled_mask] * len(frames))
            core = (mask > 127).astype(np.float32)
            alpha = np.maximum(core, cv2.GaussianBlur(core, (0, 0), FEATHER_SIGMA))[:, :, None]
            x, y, w, h = cv2.boundingRect((alpha[:, :, 0] > 0).astype(np.uint8))
            alpha = alpha[y:y+h, x:x+w]
            background = 1 - alpha
            for frame, prediction in zip(output, predictions, strict=True):
                fill = cv2.resize(prediction, (width, y1-y0))[y:y+h, x:x+w]
                fill = cv2.cvtColor(fill.astype(np.uint8, copy=False), cv2.COLOR_RGB2BGR)
                region = frame[y0+y:y0+y+h, x:x+w]
                region[:] = alpha * fill + background * region
        return output
