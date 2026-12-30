"""Shared STTN inference. Training transforms live in tools/train."""
import time
from weakref import WeakKeyDictionary

import numpy as np
import torch

from backend.config import config
from backend.job_control import check_cancelled, measure
from backend.inpaint.model_cache import load_weights
from backend.tools.hardware_accelerator import memory_limited_batch

# One observation per live layer. Never retain weights or input tensors.
_batch_limits = WeakKeyDictionary()


def _batch_time(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()
    return time.perf_counter()


def frames_to_tensor(frames, device):
    """BGR uint8 -> contiguous RGB NCHW, normalized to [-1, 1]."""
    rgb = np.stack([frame.transpose(2, 0, 1)[::-1] for frame in frames])
    return torch.from_numpy(rgb).contiguous().to(device).float().div_(255).mul_(2).sub_(1)


def frame_batches(layer, frames, pixels, *, decode=False):
    """Bound frame-local convolution buffers without splitting temporal attention."""
    # The CPU decoder's full-resolution convolutions need larger workspaces.
    count = 4 if decode and frames.device.type == 'cpu' else 16
    # Allow for FP32 feature maps, upsampling and convolution workspaces.
    maximum = max(1, (count * 432 * 240) // pixels)
    limit = memory_limited_batch(frames.device, maximum, pixels * (1024 if decode else 256))
    key = (frames.device, frames.dtype, frames.shape[1:], pixels, decode)
    previous, tested, ceiling = _batch_limits.get(layer, (None, 0, 0))
    full = limit
    measure_at = None
    if previous == key and limit <= tested:
        limit = min(limit, ceiling)
    elif frames.device.type in ('cpu', 'cuda', 'mps') and limit >= 2 and len(frames) >= 3 * limit:
        # Warm each size on real frames, then time the next batch of that size.
        measure_at = limit
    start = 0
    while start < len(frames):
        stop = min(len(frames), start + limit)
        try:
            if start == measure_at:
                before = _batch_time(frames.device)
            batch = layer(frames[start:stop])
            if start == measure_at:
                per_frame = (_batch_time(frames.device) - before) / limit
                if limit == full:
                    full_time = per_frame
                    limit = full // 2
                    measure_at = stop + limit
                else:
                    if per_frame >= full_time * .9:
                        limit = full
                    _batch_limits[layer] = key, full, limit
                    measure_at = None
        except torch.cuda.OutOfMemoryError:
            if stop - start == 1:
                raise
            limit = (stop - start) // 2
            _batch_limits[layer] = key, maximum, limit
            measure_at = None
            continue
        if start == 0 and stop == len(frames):
            return batch
        if start == 0:
            result = batch.new_empty((len(frames), *batch.shape[1:]))
        result[start:stop] = batch
        start = stop
        del batch
    return result


class STTNInference:
    def __init__(self, device, model_path, generator):
        self.device = device

        def load():
            model = generator(init_weights=False)
            model.load_state_dict(torch.load(model_path, map_location='cpu')['netG'])
            return model.to(device).eval()

        self.model = load_weights(device, generator, [model_path], load)
        self.neighbor_stride = config.sttnNeighborStride.value
        self.ref_length = config.sttnReferenceLength.value

    @measure("inference")
    @torch.inference_mode()
    def inpaint(self, frames, masks=None, extra_reference_indices=()):
        """Return RGB predictions. Clean frames still contribute temporal context."""
        length = len(frames)
        refs = set(range(0, length, self.ref_length))
        for i in extra_reference_indices:
            if not isinstance(i, int) or not 0 <= i < length:
                raise ValueError('Reference index outside the current model window')
            refs.add(i)

        if masks is not None:
            if len(masks) != length:
                raise ValueError('Expected one mask per video frame')
            # Stable rectangle batches share a single mask on the device.
            shared = all(m is masks[0] for m in masks)
            holes = masks[0][None] > 127 if shared else np.stack(masks) > 127
            active = np.broadcast_to(holes.any(axis=(1, 2)), (length,))
            if not active.any():
                return [frame[:, :, ::-1] for frame in frames]
        else:
            active = [True] * length
        # Encode only frames that an active neighborhood or its references use.
        windows = []
        needed = refs.copy()
        stride = self.neighbor_stride
        for center in range(0, length, stride):
            neighbors = range(max(0, center-stride), min(length, center+stride+1))
            targets = [i for i in neighbors if active[i]]
            if targets:
                windows.append((neighbors, targets))
                needed.update(neighbors)
        selected = sorted(needed) if len(needed) < length else None
        if selected:
            positions = {i: k for k, i in enumerate(selected)}
        inputs = frames_to_tensor([frames[i] for i in selected] if selected else frames, self.device)
        if masks is not None:
            mask = holes[selected] if selected else holes
            inputs.masked_fill_(torch.from_numpy(mask).to(self.device)[:, None], 0)
            del mask
            holes = np.broadcast_to(holes, (length, *holes.shape[1:]))
        pixels = inputs.size(2) * inputs.size(3)
        feats = frame_batches(self.model.encoder, inputs, pixels)
        del inputs
        output = [None if active[i] else frames[i][:, :, ::-1] for i in range(length)]
        for neighbors, targets in windows:
            check_cancelled()
            indices = list(neighbors) + sorted(refs.difference(neighbors))
            if selected:
                indices = [positions[i] for i in indices]
            context = feats if len(neighbors) == length else feats[indices]
            pred = self.model.infer(context)
            del context
            if len(targets) == len(neighbors):
                pred = pred[:len(neighbors)]
            else:
                pred = pred[[i-neighbors.start for i in targets]]
            rgb = torch.tanh(frame_batches(self.model.decoder, pred, pixels, decode=True))
            del pred
            rgb = rgb.add_(1).mul_(127.5).to(torch.uint8).cpu().permute(0, 2, 3, 1).numpy()
            for i, image in zip(targets, rgb, strict=True):
                if output[i] is None:
                    output[i] = image
                else:
                    output[i] = np.add(output[i], image, dtype=np.float32)
                    output[i] *= .5
        if masks is not None:
            for i, image in enumerate(output):
                if active[i]:
                    np.copyto(image, frames[i][:, :, ::-1], where=~holes[i, :, :, None])
        return output
