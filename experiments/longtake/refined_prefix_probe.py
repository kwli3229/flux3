"""Patch an isolated copy of the MMH3 tile sampler for the 22-frame probe.

Never install into the live Comfy tree. Assumes one temporal chunk, dynamic
fade off, brightness matching off. Only the video prefix is locked in stage 2.
"""
from pathlib import Path


def patch_private_copy(path: Path, overlap_frames=22):
    if overlap_frames not in (22, 39, 56):
        raise ValueError('expected 22, 39 or 56 overlap frames')
    ticks = 2 + 5 * ((overlap_frames - 5) // 17)
    text = path.read_text()
    marker = '            ma = torch.zeros((1, 32, 2, ta),'
    assert text.count(marker) == 1
    code = f'''            # Freeze the parent tail during refinement.
            prefix_ticks = {ticks}
            import os
            from safetensors import safe_open
            with safe_open(os.environ['FLUX3_LONGTAKE_REFINED'], framework='pt') as f:
                parent = f.get_slice('.samples.0')
                shape = parent.get_shape()
                assert shape[-2:] == [h, w] and shape[2] >= prefix_ticks and t > prefix_ticks
                tail = parent[:, :, -prefix_ticks:, r0:r0 + tr, c0:c0 + tc]
            tile[:, :, :prefix_ticks, :tr, :tc].copy_(tail)
            mv = mv.expand(1, 1, t, tr_s, tc_s).clone()
            mv[:, :, :prefix_ticks].zero_()
'''
    path.write_text(text.replace(marker, code + marker))
