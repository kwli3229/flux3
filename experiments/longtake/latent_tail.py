"""Experimental Comfy node: freeze an aligned H3 AV prefix during stage 1."""
import os
from pathlib import Path

import torch
from comfy.nested_tensor import NestedTensor
from safetensors.torch import load_file


class LongtakePrefix:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'latent': ('LATENT',)},
                'optional': {'overlap_frames': ('INT', {'default': 5, 'min': 5, 'step': 17})}}

    RETURN_TYPES = ('LATENT',)
    FUNCTION = 'apply'
    CATEGORY = 'flux3/experimental'

    def apply(self, latent, overlap_frames=5):
        return self.from_file(latent, overlap_frames, Path(os.environ['FLUX3_LONGTAKE_STAGE1']))

    def from_file(self, latent, overlap_frames, path):
        if overlap_frames < 5 or (overlap_frames - 5) % 17:
            raise ValueError('H3 overlap must be 5 + 17*k decoded frames')
        video_steps = 2 + 5 * ((overlap_frames - 5) // 17)
        audio_steps = round(overlap_frames * 40 / 24)
        # Runner resolves the immutable parent's stage-1 path before starting Comfy.
        saved = load_file(str(path))
        video, audio = (t.clone() for t in latent['samples'].tensors)
        mv, ma = torch.ones_like(video), torch.ones_like(audio)
        for target, mask, source, axis, count in (
            (video, mv, saved['.samples.0'], 2, video_steps),
            (audio, ma, saved['.samples.1'], 3, audio_steps),
        ):
            if target.shape[axis] <= count:
                raise ValueError('child must extend beyond the overlap')
            prefix = target.narrow(axis, 0, count)
            tail = source.narrow(axis, source.shape[axis] - count, count)
            if prefix.shape != tail.shape:
                raise ValueError('incompatible parent and child latent geometry')
            prefix.copy_(tail)
            mask.narrow(axis, 0, count).zero_()
        return ({**latent, 'samples': NestedTensor((video, audio)),
                 'noise_mask': NestedTensor((mv, ma))},)


NODE_CLASS_MAPPINGS = {'Flux3LongtakePrefix': LongtakePrefix}
