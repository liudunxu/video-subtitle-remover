import cv2
from typing import Union, List
import torch
import numpy as np
from PIL import Image
from backend.inpaint.model_cache import load_weights
from backend.job_control import check_cancelled, measure
from backend.inpaint.utils.lama_util import prepare_img_and_mask, get_image, pad_img_to_modulo
from backend.tools.inpaint_tools import get_inpaint_area_by_mask
from backend.tools.hardware_accelerator import memory_limited_batch
from backend.tools.video_io import original_bands

class LamaInpaint:
    batch_size = 4

    def __init__(self, device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"), model_path='big-lama.pt') -> None:
        self.model = load_weights(device, LamaInpaint, [model_path],
                                  lambda: torch.jit.load(model_path, map_location=device).eval())
        self.device = device

    @measure("inference")
    def inpaint(self, image: Union[Image.Image, np.ndarray], mask: Union[Image.Image, np.ndarray]):
        if isinstance(image, np.ndarray):
            orig_height, orig_width = image.shape[:2]
        else:
            orig_height, orig_width = np.array(image).shape[:2]
        image, mask = prepare_img_and_mask(image, mask, self.device)
        with torch.inference_mode():
            inpainted = self.model(image, mask)
            cur_res = inpainted[0].permute(1, 2, 0).detach().cpu().numpy()
            cur_res = np.clip(cur_res * 255, 0, 255).astype('uint8')
            cur_res = cur_res[:orig_height, :orig_width]
            return cur_res

    @measure("inference")
    @torch.inference_mode()
    def __call__(self, input_frames: List[np.ndarray], input_mask: np.ndarray, *, inplace=False):
        height, width = input_mask.shape
        areas = get_inpaint_area_by_mask(width, height, min(height, max(1, width * 3 // 16)), input_mask)
        output = input_frames if inplace else [frame.copy() for frame in input_frames]
        for y0, y1, frames in original_bands(input_frames, areas, inplace):
            mask = input_mask[y0:y1]
            # Reuse the same padded mask across bounded model batches.
            padded = pad_img_to_modulo(get_image(mask), 8)
            tensor = torch.from_numpy(padded > 0).to(self.device, dtype=torch.long)
            limit = memory_limited_batch(self.device, self.batch_size, padded.size * 1024)
            for start in range(0, len(frames), limit):
                check_cancelled()
                batch = frames[start:start+limit]
                images = np.stack([pad_img_to_modulo(get_image(frame), 8) for frame in batch])
                inputs = torch.from_numpy(images).to(self.device)
                prediction = self.model(inputs, tensor.expand(len(batch), -1, -1, -1))
                prediction = prediction[:, :, :y1-y0, :width].permute(0, 2, 3, 1)
                filled = prediction.mul(255).clamp_(0, 255).to(torch.uint8).cpu().numpy()
                for frame, fill in zip(output[start:start+limit], filled, strict=True):
                    cv2.copyTo(fill, mask, frame[y0:y1])
        return output
