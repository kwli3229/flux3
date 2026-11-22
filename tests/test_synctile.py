from flux3.comfy_client import load_workflow, patch_workflow
from flux3.stack import load_stack
from flux3.synctile import configure_synctile


def test_synctile_graph_preserves_checkpoints_and_parent_layout():
    stack = load_stack('10eros-max-turbo-beta7')
    assert stack.comfy.refiner == 'synctile'
    def graph():
        return patch_workflow(load_workflow(stack.workflow_path()), prompt='canoe', width=2048,
                              height=1080, frames=362, steps=6, seed=20)
    parent = graph()
    configure_synctile(parent)
    spec = parent['sync']['inputs']
    assert (spec['tile_width'], spec['tile_height'], spec['overlap_px']) == (1088,1088,128)
    assert spec['anchor_frames'] == 0 and spec['window_frames'] == 73
    assert parent['177']['inputs']['latent'] == ['163',0]
    assert parent['163']['inputs'] == {'video_latent':['sync',0], 'audio_latent':['split',1]}
    assert parent['176']['inputs']['latent'] == ['125',0]
    assert parent['92']['class_type'] == 'Flux3SyncSave'
    assert parent['167']['inputs']['denoise'] == 0.18
    assert spec['window_overlap'] == 22
    spec.update(overlap_px=256,tile_width=1152)
    for inherited, requested in ((39, 22), (56, 39), (22, 56)):
        spec['window_overlap'] = inherited
        child = graph()
        configure_synctile(child, anchor_frames=requested, parent=parent)
        assert child['sync']['inputs'] == {**spec, 'anchor_frames': requested, 'window_overlap': requested}
