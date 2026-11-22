"""Build the resident Longtake node package without changing the original MMH3 plugin."""
from pathlib import Path
import shutil
import sys


def install(nodes):
    dest = nodes / 'flux3_longtake'
    dest.mkdir(exist_ok=True)
    here = Path(__file__).resolve().parent
    upstream = nodes / 'Comfyui-MMH3-UltimateUpscale/nodes'
    code = (upstream / 'nodes.py').read_text()
    marker = '            ma = torch.zeros((1, 32, 2, ta),'
    if code.count(marker) != 1:
        raise ValueError('incompatible MMH3 spatial sampler; Longtake not installed')
    insert = '''            parent = sp['flux3_tail']
            ticks = parent.shape[2]
            if parent.shape[-2:] != (h, w) or not 0 < ticks < t:
                raise ValueError('incompatible refined checkpoint geometry')
            tile[:, :, :ticks, :tr, :tc].copy_(parent[:, :, :, r0:r0+tr, c0:c0+tc])
            mv = mv.expand(1, 1, t, tr_s, tc_s).clone()
            mv[:, :, :ticks].zero_()
'''
    (dest / 'anchored.py').write_text(code.replace(marker, insert + marker))
    shutil.copyfile(upstream / 'h3_latent_upscaler.py', dest / 'h3_latent_upscaler.py')
    shutil.copyfile(here.parent / 'experiments/longtake/latent_tail.py', dest / 'prefix.py')
    shutil.copyfile(here / 'resident_longtake.py', dest / '__init__.py')


if __name__ == '__main__':
    install(Path(sys.argv[1]))
