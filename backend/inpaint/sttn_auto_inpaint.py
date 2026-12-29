import cv2
import numpy as np

from backend.config import config
from backend.inpaint.sttn.auto_sttn import InpaintGenerator
from backend.inpaint.utils.sttn_utils import STTNInference
from backend.tools.hardware_accelerator import prefetch_limit
from backend.tools.inpaint_tools import get_band_driven_split_h, get_inpaint_area_by_mask, is_frame_number_in_ab_sections
from backend.tools.video_io import FramePrefetcher


class STTNAutoInpaint(STTNInference):
    """Stream selected bands through the automatic STTN checkpoint."""

    def __init__(self, device, model_path):
        super().__init__(device, model_path, InpaintGenerator)

    def __call__(self, remover, tbar):
        # The selection itself is the mask. OCR box expansion does not apply.
        mask = np.zeros(remover.mask_size, np.uint8)
        for top, bottom, left, right in remover.sub_areas:
            mask[max(0, top):max(0, bottom), max(0, left):max(0, right)] = 255
        height, width = mask.shape
        split_h = get_band_driven_split_h(mask, height, width, margin=1, min_h=int(width * 3 / 16))
        split_h = min(height, max(1, split_h))
        areas = get_inpaint_area_by_mask(width, height, split_h, mask)
        if not areas:
            raise ValueError('No usable STTN selection inside the frame')
        limit = config.getSttnMaxLoadNum()
        vram_mb = remover.hardware_accelerator.get_available_vram_mb()
        if vram_mb > 0:
            capacity = int(vram_mb * 1024 * 1024 / (width * height * 12))
            limit = min(limit, max(10, capacity))

        reader = FramePrefetcher(remover.video_cap, buffer_size=prefetch_limit(mask.shape, limit))
        index = 0
        try:
            while True:
                batch, selected = [], []
                for _ in range(limit):
                    ok, frame = reader.read()
                    if not ok:
                        break
                    batch.append(frame)
                    if is_frame_number_in_ab_sections(index, remover.ab_sections):
                        selected.append(frame)
                    index += 1
                if not batch:
                    break
                if selected:
                    for y0, y1, _, _ in areas:
                        crops = [cv2.resize(frame[y0:y1], (640, 120)) for frame in selected]
                        for frame, prediction in zip(selected, self.inpaint(crops), strict=True):
                            fill = cv2.resize(prediction, (width, y1-y0))
                            fill = cv2.cvtColor(fill.astype('uint8', copy=False), cv2.COLOR_RGB2BGR)
                            cv2.copyTo(fill, mask[y0:y1], frame[y0:y1])
                for frame in batch:
                    remover.video_writer.write(frame)
                remover.update_progress(tbar, len(batch))
        finally:
            reader.stop()
