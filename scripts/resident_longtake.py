"""Resident continuation nodes. Parent IDs are graph inputs, not process state."""
import os
import re
from pathlib import Path
from safetensors import safe_open
from .anchored import MMH3UltimateUpscale
from .prefix import LongtakePrefix


def tensor_path(stage_id):
    if not re.fullmatch(r'ckpt_[0-9a-f]{32}', stage_id):
        raise ValueError('invalid checkpoint ID')
    return Path(os.environ.get('FLUX3_CHECKPOINT_DIR', '~/.cache/flux3/checkpoints')).expanduser() / stage_id / 'tensors.safetensors'


class ResidentPrefix(LongtakePrefix):
    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs['required']['checkpoint'] = ('STRING',)
        return inputs

    def apply(self, latent, checkpoint, overlap_frames):
        return self.from_file(latent, overlap_frames, tensor_path(checkpoint))


class ParentTail:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'checkpoint': ('STRING',), 'overlap_frames': ('INT', {'default': 22})}}
    RETURN_TYPES = ('LATENT',)
    FUNCTION = 'load'

    def load(self, checkpoint, overlap_frames):
        ticks = 2 + 5 * ((overlap_frames - 5) // 17)
        with safe_open(tensor_path(checkpoint), framework='pt') as f:
            tail = f.get_slice('.samples.0')[:, :, -ticks:]
        return ({'samples': tail},)


class AnchoredMMH3(MMH3UltimateUpscale):
    @classmethod
    def define_schema(cls):
        from comfy_api.latest import io
        schema = super().define_schema()
        schema.node_id = 'Flux3AnchoredMMH3'
        schema.inputs.append(io.Latent.Input('parent_tail'))
        return schema

    @classmethod
    def execute(cls, parent_tail, spatial_split_param, **kwargs):
        return super().execute(spatial_split_param={**spatial_split_param, 'flux3_tail': parent_tail['samples']}, **kwargs)


NODE_CLASS_MAPPINGS = {'Flux3ResidentPrefix': ResidentPrefix, 'Flux3ParentTail': ParentTail,
                       'Flux3AnchoredMMH3': AnchoredMMH3}
