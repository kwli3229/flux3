import json

import pytest

from flux3.longtake import Segments


def test_reference_follows_only_parent_line(tmp_path):
    store = Segments(tmp_path)
    root, child, other = ('seg_' + ch * 32 for ch in 'abc')
    for sid, parent in ((root, None), (child, root), (other, root)):
        (tmp_path / sid).mkdir()
        (tmp_path / sid / 'segment.json').write_text(json.dumps({'segment_id': sid, 'parent_segment_id': parent}))
    assert store.ancestor(store.get(child), root)['segment_id'] == root
    for invalid in (child, other):
        with pytest.raises(ValueError, match='ancestor'):
            store.ancestor(store.get(child), invalid)
    with pytest.raises(ValueError, match='invalid segment ID'):
        store.get('../bad')
