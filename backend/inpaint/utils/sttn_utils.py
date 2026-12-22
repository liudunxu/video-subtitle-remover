"""Shared STTN inference. Training transforms live in tools/train."""
import numpy as np
import torch

from backend.config import config


def frames_to_tensor(frames, device):
    """BGR uint8 -> contiguous RGB NCHW, normalized to [-1, 1]."""
    rgb = np.stack([frame.transpose(2, 0, 1)[::-1] for frame in frames])
    return torch.from_numpy(rgb).contiguous().to(device).float().div_(255).mul_(2).sub_(1)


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

        inputs = frames_to_tensor(frames, self.device)
        if masks is not None:
            if len(masks) != length:
                raise ValueError('Expected one mask per video frame')
            holes = np.stack(masks) > 127
            inputs.masked_fill_(torch.from_numpy(holes).to(self.device)[:, None], 0)
            active = holes.any(axis=(1, 2))
        else:
            active = [True] * length
        feats = self.model.encoder(inputs)
        output = [None if active[i] else frames[i][:, :, ::-1] for i in range(length)]
        stride = self.neighbor_stride
        for center in range(0, length, stride):
            neighbors = range(max(0, center-stride), min(length, center+stride+1))
            targets = [i for i in neighbors if active[i]]
            if not targets:
                continue
            indices = list(neighbors) + sorted(refs.difference(neighbors))
            pred = self.model.infer(feats[indices])
            if len(targets) == len(neighbors):
                pred = pred[:len(neighbors)]
            else:
                pred = pred[[i-neighbors.start for i in targets]]
            rgb = torch.tanh(self.model.decoder(pred))
            rgb = rgb.add_(1).mul_(127.5).to(torch.uint8).cpu().permute(0, 2, 3, 1).numpy()
            for i, image in zip(targets, rgb, strict=True):
                if masks is not None:
                    image = np.where(holes[i, :, :, None], image, frames[i][:, :, ::-1])
                if output[i] is None:
                    output[i] = image
                else:
                    output[i] = (output[i].astype(np.float32) + image) * .5
        return output
