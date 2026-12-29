"""Shared STTN inference. Training transforms live in tools/train."""
import numpy as np
import torch

from backend.config import config
from backend.tools.hardware_accelerator import memory_limited_batch


def frames_to_tensor(frames, device):
    """BGR uint8 -> contiguous RGB NCHW, normalized to [-1, 1]."""
    rgb = np.stack([frame.transpose(2, 0, 1)[::-1] for frame in frames])
    return torch.from_numpy(rgb).contiguous().to(device).float().div_(255).mul_(2).sub_(1)


def frame_batches(layer, frames, pixels, *, decode=False):
    """Bound frame-local convolution buffers without splitting temporal attention."""
    # The CPU decoder's full-resolution convolutions need larger workspaces.
    count = 4 if decode and frames.device.type == 'cpu' else 16
    # Allow for FP32 feature maps, upsampling and convolution workspaces.
    limit = memory_limited_batch(frames.device, (count * 432 * 240) // pixels,
                                 pixels * (1024 if decode else 256))
    start = 0
    while start < len(frames):
        stop = min(len(frames), start + limit)
        try:
            batch = layer(frames[start:stop])
        except torch.cuda.OutOfMemoryError:
            if stop - start == 1:
                raise
            limit = (stop - start) // 2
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
        self.model = generator(init_weights=False)
        self.model.load_state_dict(torch.load(model_path, map_location='cpu')['netG'])
        self.model.to(device).eval()
        self.neighbor_stride = config.sttnNeighborStride.value
        self.ref_length = config.sttnReferenceLength.value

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
            # Rectangle batches share one mask. Broadcast it on the device.
            shared = all(m is masks[0] for m in masks)
            holes = masks[0][None] > 127 if shared else np.stack(masks) > 127
            active = np.broadcast_to(holes.any(axis=(1, 2)), (length,))
            if not active.any():
                return [frame[:, :, ::-1] for frame in frames]
        else:
            active = [True] * length
        inputs = frames_to_tensor(frames, self.device)
        if masks is not None:
            inputs.masked_fill_(torch.from_numpy(holes).to(self.device)[:, None], 0)
            holes = np.broadcast_to(holes, (length, *holes.shape[1:]))
        pixels = inputs.size(2) * inputs.size(3)
        feats = frame_batches(self.model.encoder, inputs, pixels)
        del inputs
        output = [None if active[i] else frames[i][:, :, ::-1] for i in range(length)]
        stride = self.neighbor_stride
        for center in range(0, length, stride):
            neighbors = range(max(0, center-stride), min(length, center+stride+1))
            targets = [i for i in neighbors if active[i]]
            if not targets:
                continue
            indices = list(neighbors) + sorted(refs.difference(neighbors))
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
