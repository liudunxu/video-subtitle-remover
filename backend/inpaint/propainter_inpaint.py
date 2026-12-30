# -*- coding: utf-8 -*-
import os
import cv2
import numpy as np
import scipy.ndimage
from PIL import Image
from typing import List

import torch

from backend.inpaint.video.model.modules.flow_comp_raft import RAFT_bi
from backend.inpaint.video.model.recurrent_flow_completion import RecurrentFlowCompleteNet
from backend.inpaint.video.model.propainter import InpaintGenerator
from backend.inpaint.model_cache import load_weights
from backend.job_control import check_cancelled, measure
from backend.inpaint.utils.sttn_utils import frames_to_tensor
from backend.tools.hardware_accelerator import memory_limited_batch
from backend.tools.inpaint_tools import get_inpaint_area_by_mask
from backend.tools.video_io import original_bands


def binary_mask(mask, th=0.1):
    mask[mask > th] = 1
    mask[mask <= th] = 0
    return mask


# read frame-wise masks
def read_mask(mpath, length, size, flow_mask_dilates=8, mask_dilates=5):
    # Explicit per-frame masks are already in model coordinates. Keep legacy
    # single-mask/path behavior below, including its historical threshold.
    if isinstance(mpath, (list, tuple)):
        if len(mpath) != length:
            raise ValueError('Expected one mask per video frame')
        flow_masks, masks_dilated = [], []
        for mask in mpath:
            mask = np.asarray(mask)
            if mask.shape != (size[1], size[0]):
                raise ValueError('Per-frame mask geometry must match model input')
            binary = mask > 127
            flow = scipy.ndimage.binary_dilation(binary, iterations=flow_mask_dilates) if flow_mask_dilates > 0 else binary
            flow_masks.append(Image.fromarray(flow.astype(np.uint8)*255))
            if flow_mask_dilates == mask_dilates:
                masks_dilated.append(flow_masks[-1])
            else:
                fill = scipy.ndimage.binary_dilation(binary, iterations=mask_dilates) if mask_dilates > 0 else binary
                masks_dilated.append(Image.fromarray(fill.astype(np.uint8)*255))
        return flow_masks, masks_dilated
    masks_img = []
    masks_dilated = []
    flow_masks = []
    # 如果传入的直接为numpy array
    if isinstance(mpath, np.ndarray):
        if mpath.ndim == 3 and mpath.shape[2] == 1:
            mpath = mpath.squeeze(2)  # 从 (H,W,1) 转为 (H,W)
        elif mpath.ndim == 3 and mpath.shape[2] == 3:
            # 如果是彩色图像，转为灰度
            mpath = cv2.cvtColor(mpath, cv2.COLOR_BGR2GRAY)
        masks_img = [Image.fromarray(mpath)]
    # input single img path
    else:
        if isinstance(mpath, str):
            if mpath.endswith(('jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG')):
                masks_img = [Image.open(mpath)]
        else:
            mnames = sorted(os.listdir(mpath))
            for mp in mnames:
                masks_img.append(Image.open(os.path.join(mpath, mp)))

    for mask_img in masks_img:
        mask_img = np.array(mask_img.convert('L'))

        # Dilate 8 pixel so that all known pixel is trustworthy
        if flow_mask_dilates > 0:
            flow_mask_img = scipy.ndimage.binary_dilation(mask_img, iterations=flow_mask_dilates).astype(np.uint8)
        else:
            flow_mask_img = binary_mask(mask_img).astype(np.uint8)
        flow_masks.append(Image.fromarray(flow_mask_img * 255))
        if flow_mask_dilates == mask_dilates:
            masks_dilated.append(flow_masks[-1])
            continue

        if mask_dilates > 0:
            mask_img = scipy.ndimage.binary_dilation(mask_img, iterations=mask_dilates).astype(np.uint8)
        else:
            mask_img = binary_mask(mask_img).astype(np.uint8)
        masks_dilated.append(Image.fromarray(mask_img * 255))

    if len(masks_img) == 1:
        flow_masks = flow_masks * length
        masks_dilated = masks_dilated * length

    return flow_masks, masks_dilated


def get_ref_index(mid_neighbor_id, neighbor_ids, length, ref_stride=10, ref_num=-1):
    ref_index = []
    if ref_num == -1:
        for i in range(0, length, ref_stride):
            if i not in neighbor_ids:
                ref_index.append(i)
    else:
        start_idx = max(0, mid_neighbor_id - ref_stride * (ref_num // 2))
        end_idx = min(length, mid_neighbor_id + ref_stride * (ref_num // 2))
        for i in range(start_idx, end_idx, ref_stride):
            if i not in neighbor_ids:
                if len(ref_index) > ref_num:
                    break
                ref_index.append(i)
    return ref_index


class PropainterInpaint:
    def __init__(self, device, model_dir, sub_video_length=80, use_fp16=True):
        self.device = device
        self.model_dir = model_dir
        self.use_fp16 = use_fp16
        self.use_half = True if self.use_fp16 else False
        if self.device == torch.device('cpu'):
            self.use_half = False
        # Length of sub-video for long video inference.
        self.sub_video_length = sub_video_length
        # Length of local neighboring frames.'
        self.neighbor_length = 10
        # Mask dilation for video and flow masking
        self.mask_dilation = 4
        # Stride of global reference frames
        self.ref_stride = 10
        # Iterations for RAFT inference
        self.raft_iter = 20
        paths = [os.path.join(model_dir, name) for name in
                 ('raft-things.pth', 'recurrent_flow_completion.pth', 'ProPainter.pth')]
        self.fix_raft, self.fix_flow_complete, self.model = load_weights(
            device, (PropainterInpaint, self.use_half), paths,
            lambda: (self.init_raft_model(), self.init_fix_flow_model(), self.init_inpaint_model()))

    def init_raft_model(self):
        # set up RAFT and flow competition model
        return RAFT_bi(os.path.join(self.model_dir, 'raft-things.pth'), self.device)

    def init_fix_flow_model(self):
        fix_flow_complete_model = RecurrentFlowCompleteNet(
            os.path.join(self.model_dir, 'recurrent_flow_completion.pth'))
        for p in fix_flow_complete_model.parameters():
            p.requires_grad = False
            
        if self.use_half:
            fix_flow_complete_model = fix_flow_complete_model.half()
        fix_flow_complete_model.to(self.device)
        fix_flow_complete_model.eval()
        return fix_flow_complete_model

    def init_inpaint_model(self):
        # set up ProPainter model
        model = InpaintGenerator(init_weights=False, model_path=os.path.join(self.model_dir, 'ProPainter.pth'))
        if self.use_half:
            model = model.half()
        model = model.to(self.device).eval()
        return model

    @measure("inference")
    @torch.inference_mode()
    def inpaint(self, frames, mask):
        if not isinstance(frames[0], np.ndarray):
            frames = [np.asarray(f)[:, :, ::-1] for f in frames]
        h, w = frames[0].shape[:2]
        video_length = len(frames)
        masks = read_mask(mask, video_length, (w, h), self.mask_dilation, self.mask_dilation)[1]
        binary_masks = np.stack(masks) > 127
        del masks
        if binary_masks.shape != (video_length, h, w):
            raise ValueError('Expected one matching mask per video frame')
        active = binary_masks.any(axis=(1, 2))
        if not active.any():
            return [frame.copy() for frame in frames]
        ori_frames = frames
        frames = frames_to_tensor(frames, self.device).unsqueeze(0)
        masks_dilated = torch.from_numpy(binary_masks).to(self.device).float()[None, :, None]
        with torch.no_grad():
            # ---- compute flow ----
            if frames.size(-1) <= 640:
                short_clip_len = 12
            elif frames.size(-1) <= 720:
                short_clip_len = 8
            elif frames.size(-1) <= 1280:
                short_clip_len = 4
            else:
                short_clip_len = 2

            # FP32 RAFT builds an all-pairs correlation volume on the 1/8 grid.
            pair_bytes = 8 * ((h // 8) * (w // 8)) ** 2 + 512 * h * w
            pairs = memory_limited_batch(self.device, short_clip_len, pair_bytes)
            if video_length - 1 > pairs:
                shape = (1, video_length - 1, 2, h, w)
                gt_flows_bi = (frames.new_empty(shape), frames.new_empty(shape))
                for start in range(0, video_length - 1, pairs):
                    check_cancelled()
                    stop = min(video_length - 1, start + pairs)
                    gt_flows_bi[0][:, start:stop], gt_flows_bi[1][:, start:stop] = self.fix_raft(
                        frames[:, start:stop+1], iters=self.raft_iter)
            else:
                gt_flows_bi = self.fix_raft(frames, iters=self.raft_iter)

            if self.use_half:
                frames, masks_dilated = frames.half(), masks_dilated.half()
                gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())

            # Both stages use the same dilation and read the mask without modifying it.
            flow_masks = masks_dilated
            check_cancelled()
            flow_length = gt_flows_bi[0].size(1)
            if flow_length > self.sub_video_length:
                pred_flows_f, pred_flows_b = [], []
                pad_len = 5
                for f in range(0, flow_length, self.sub_video_length):
                    check_cancelled()
                    s_f = max(0, f - pad_len)
                    e_f = min(flow_length, f + self.sub_video_length + pad_len)
                    pad_len_s = max(0, f) - s_f
                    pad_len_e = e_f - min(flow_length, f + self.sub_video_length)
                    pred_flows_bi_sub, _ = self.fix_flow_complete.forward_bidirect_flow(
                        (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                        flow_masks[:, s_f:e_f + 1])
                    pred_flows_bi_sub = self.fix_flow_complete.combine_flow(
                        (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                        pred_flows_bi_sub,
                        flow_masks[:, s_f:e_f + 1])

                    pred_flows_f.append(pred_flows_bi_sub[0][:, pad_len_s:e_f - s_f - pad_len_e])
                    pred_flows_b.append(pred_flows_bi_sub[1][:, pad_len_s:e_f - s_f - pad_len_e])

                pred_flows_bi = (torch.cat(pred_flows_f, dim=1), torch.cat(pred_flows_b, dim=1))
                del pred_flows_f, pred_flows_b, pred_flows_bi_sub
            else:
                pred_flows_bi, _ = self.fix_flow_complete.forward_bidirect_flow(gt_flows_bi, flow_masks)
                pred_flows_bi = self.fix_flow_complete.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks)
            del gt_flows_bi

            # ---- image propagation ----
            check_cancelled()
            masked_frames = frames.mul_(1 - masks_dilated)
            del frames
            # ensure a minimum of 100 frames for image propagation
            subvideo_length_img_prop = min(100, self.sub_video_length)
            if video_length > subvideo_length_img_prop:
                updated_frames, updated_masks = [], []
                pad_len = 10
                for f in range(0, video_length, subvideo_length_img_prop):
                    check_cancelled()
                    s_f = max(0, f - pad_len)
                    e_f = min(video_length, f + subvideo_length_img_prop + pad_len)
                    pad_len_s = max(0, f) - s_f
                    pad_len_e = e_f - min(video_length, f + subvideo_length_img_prop)

                    b, t, _, _, _ = masks_dilated[:, s_f:e_f].size()
                    pred_flows_bi_sub = (pred_flows_bi[0][:, s_f:e_f - 1], pred_flows_bi[1][:, s_f:e_f - 1])
                    prop_imgs_sub, updated_local_masks_sub = self.model.img_propagation(masked_frames[:, s_f:e_f],
                                                                                        pred_flows_bi_sub,
                                                                                        masks_dilated[:, s_f:e_f],
                                                                                        'nearest')
                    updated_frames_sub = masked_frames[:, s_f:e_f] + prop_imgs_sub.view(b, t, 3, h, w) * masks_dilated[:, s_f:e_f]
                    updated_masks_sub = updated_local_masks_sub.view(b, t, 1, h, w)
                    updated_frames.append(updated_frames_sub[:, pad_len_s:e_f - s_f - pad_len_e])
                    updated_masks.append(updated_masks_sub[:, pad_len_s:e_f - s_f - pad_len_e])
                    del prop_imgs_sub, updated_local_masks_sub, updated_frames_sub, updated_masks_sub

                updated_frames = torch.cat(updated_frames, dim=1)
                updated_masks = torch.cat(updated_masks, dim=1)
            else:
                b, t, _, _, _ = masks_dilated.size()
                prop_imgs, updated_local_masks = self.model.img_propagation(masked_frames, pred_flows_bi, masks_dilated,
                                                                       'nearest')
                updated_frames = masked_frames.add_(prop_imgs.view(b, t, 3, h, w) * masks_dilated)
                updated_masks = updated_local_masks.view(b, t, 1, h, w)
                del prop_imgs
            del masked_frames

        comp_frames = [None] * video_length

        neighbor_stride = self.neighbor_length // 2
        if video_length > self.sub_video_length:
            ref_num = self.sub_video_length // self.ref_stride
        else:
            ref_num = -1

        # ---- feature propagation + transformer ----
        for f in range(0, video_length, neighbor_stride):
            check_cancelled()
            start = max(0, f - neighbor_stride)
            stop = min(video_length, f + neighbor_stride + 1)
            targets = [i for i in range(start, stop) if active[i]]
            if not targets:
                continue
            # Keep all neighbors and references as context, even when clean.
            neighbor_ids = list(range(start, stop))
            ref_ids = get_ref_index(f, neighbor_ids, video_length, self.ref_stride, ref_num)
            indices = neighbor_ids + ref_ids
            flows = tuple(flow[:, start:stop-1] for flow in pred_flows_bi)
            output_indices = None if len(targets) == len(neighbor_ids) else [i-start for i in targets]
            pred = self.model(updated_frames[:, indices], flows, masks_dilated[:, indices],
                              updated_masks[:, indices], len(neighbor_ids),
                              output_indices=output_indices).view(-1, 3, h, w)
            rgb = ((pred + 1) / 2 * 255).to(torch.uint8).cpu().permute(0, 2, 3, 1).numpy()
            del pred
            for i, image in zip(targets, rgb, strict=True):
                if comp_frames[i] is not None:
                    # Preserve the original truncation after each pairwise average.
                    image = (np.add(comp_frames[i], image, dtype=np.uint16) // 2).astype(np.uint8)
                comp_frames[i] = image
        return [np.where(binary_masks[i, :, :, None], image[:, :, ::-1], ori_frames[i])
                if active[i] else ori_frames[i].copy() for i, image in enumerate(comp_frames)]

    def __call__(self, input_frames: List[np.ndarray], input_mask: np.ndarray, *, inplace=False):
        """
        :param input_frames: 原视频帧
        :param input_mask: 字幕区域mask
        """
        height, width = input_mask.shape
        # RAFT needs a 2x2 grid after 8x downsampling and three pooling steps.
        areas = get_inpaint_area_by_mask(width, height, max(128, width * 3 // 16), input_mask)
        output = input_frames if inplace else [frame.copy() for frame in input_frames]
        for y0, y1, frames in original_bands(input_frames, areas, inplace):
            mask = input_mask[y0:y1]
            bottom = max(128 - (y1-y0), (y0-y1) % 8)
            right = max(128 - width, -width % 8)
            if bottom or right:
                frames = [cv2.copyMakeBorder(f, 0, bottom, 0, right, cv2.BORDER_REPLICATE) for f in frames]
                mask = cv2.copyMakeBorder(mask, 0, bottom, 0, right, cv2.BORDER_REPLICATE)
            predictions = self.inpaint(frames, mask)
            for frame, prediction in zip(output, predictions, strict=True):
                frame[y0:y1] = prediction[:y1-y0, :width]
        return output
