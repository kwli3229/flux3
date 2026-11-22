"""Patch an isolated copy of the MMH3 tile sampler for the 22-frame probe.

Never install into the live Comfy tree. Assumes one temporal chunk, dynamic
fade off, brightness matching off. Only the video prefix is locked in stage 2.
"""
from pathlib import Path


def patch_private_copy(path: Path):
    text = path.read_text()
    marker = '            ma = torch.zeros((1, 32, 2, ta),'
    assert text.count(marker) == 1
    code = '''            # Parent's seven trailing video ticks cover a nominal 22 frames.
            import os
            from safetensors import safe_open
            with safe_open(os.environ['FLUX3_LONGTAKE_REFINED'], framework='pt') as f:
                parent = f.get_slice('.samples.0')
                shape = parent.get_shape()
                assert shape[-2:] == [h, w] and shape[2] >= 7 and t > 7
                tail = parent[:, :, -7:, r0:r0 + tr, c0:c0 + tc]
            tile[:, :, :7, :tr, :tc].copy_(tail)
            mv = mv.expand(1, 1, t, tr_s, tc_s).clone()
            mv[:, :, :7].zero_()
'''
    path.write_text(text.replace(marker, code + marker))
