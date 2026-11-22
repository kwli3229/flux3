"""SyncTile with Flux3's existing H3 upscaler and checkpoint format."""
import importlib.util
from pathlib import Path

from .sync import SyncTileRefine
from .save import SyncTileStreamSave


class UpscaleVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'latent': ('LATENT',), 'params': ('H3_UPSCALE_PARAM',)}}

    RETURN_TYPES = ('LATENT',)
    FUNCTION = 'run'

    def run(self, latent, params):
        path = Path(__file__).parent.parent / 'Comfyui-MMH3-UltimateUpscale/nodes/h3_latent_upscaler.py'
        spec = importlib.util.spec_from_file_location('flux3_h3_upscaler', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        try:
            video, _, _ = module.upscale_video(latent['samples'], params)
            return ({'samples': video.cpu()},)
        finally:
            module.unload_upscale_model(params['model_name'], params['device'], params['precision'])


NODE_CLASS_MAPPINGS = {'Flux3SyncUpscale': UpscaleVideo, 'Flux3SyncTile': SyncTileRefine,
                       'Flux3SyncSave': SyncTileStreamSave}
