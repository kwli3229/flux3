"""Install synchronized stage-two refinement into the existing 10Eros graph."""


from flux3.constants import DEFAULT_LONGTAKE_OVERLAP


def configure_synctile(graph, *, anchor_frames=0, parent=None):
    def node(key, kind, **inputs):
        graph[key] = {'class_type': kind, 'inputs': inputs}

    spatial = graph['162']['inputs']
    layout = dict(tile_width=spatial['tile_width'], tile_height=spatial['tile_height'],
                  overlap_px=max(spatial['spatial_w_overlap'], spatial['spatial_h_overlap']),
                  window_frames=73)
    if parent and 'sync' in parent:
        layout = {k: parent['sync']['inputs'][k] for k in layout}
    node('split', 'LTXVSeparateAVLatent', av_latent=['125', 0])
    node('up', 'Flux3SyncUpscale', latent=['split', 0], params=['160', 0])
    node('guide', 'BasicGuider', model=['173', 0], conditioning=['164', 0])
    node('sync', 'Flux3SyncTile', guider=['guide', 0], sampler=['175', 0], sigmas=['167', 0],
         video_latent=['up', 0], audio_latent=['split', 1], seed=graph['165']['inputs']['noise_seed'],
         anchor_frames=anchor_frames, window_overlap=anchor_frames or DEFAULT_LONGTAKE_OVERLAP, **layout)
    node('163', 'LTXVConcatAVLatent', video_latent=['sync', 0], audio_latent=['split', 1])
    node('92', 'Flux3SyncSave', vae=['119', 0], samples=['sync', 0], audio=['171', 0],
         filename_prefix='video/SyncTileUltimateUpscale', fps=24, crf=16)
    # Avoid decoding the full stage-one video to an unused diagnostic MP4.
    graph.pop('155', None)
