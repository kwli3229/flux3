from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image
from flux3.longtake_refs import select_stills


def png(n):
    buf = BytesIO(); Image.new('RGB', (2, 2), (n,0,0)).save(buf, 'PNG'); return buf.getvalue()


@pytest.mark.parametrize('count,depth,preserve,expected', [
    (0,None,True,['preserved']), (0,None,False,[]), (0,1,True,['preserved','C']),
    (0,2,False,['C','B']), (6,'all',True,['preserved','A','C']),
    (7,'all',True,['preserved','A']), (8,'all',True,['preserved']),
])
def test_budget(tmp_path, monkeypatch, count, depth, preserve, expected):
    nodes = {s:dict(segment_id=s,parent_segment_id=p,source_id=s) for s,p in zip('ABCD',[None,'A','B','C'])}
    monkeypatch.setattr('flux3.longtake_refs.frame_png',lambda _,r,f:png(ord(r['segment_id'])))
    home=tmp_path/'D'; home.mkdir(); (home/'portrait').write_bytes(png(50))
    refs=[]
    for i in range(count):
        path=tmp_path/str(i);path.write_bytes(png(i));refs.extend([path,path])
    m={'inputs':[{'name':'portrait','stored_name':'portrait'}, {'name':'old','stored_name':'not-read'}],
       'metadata':{'longtake':{'stills':[{'name':'portrait','kind':'new'},{'name':'old','kind':'ancestor'}]}}}
    selection=select_stills(nodes,SimpleNamespace(root=tmp_path),nodes['D'],m,refs,preserve,depth)
    assert [r.get('segment_id',r['kind']) for _,r in selection]==['new']*count+expected


def test_exclusion_removes_duplicate_new_and_inherited_without_mutating_source(tmp_path):
    from hashlib import sha256
    from flux3.longtake_api import Continuation
    raw = png(42)
    digest = sha256(raw).hexdigest()
    source = tmp_path / 'parent'; source.mkdir()
    photo = source / 'photo.png'; photo.write_bytes(raw)
    parent = {'source_id': 'parent', 'segment_id': 'parent', 'parent_segment_id': None}
    manifest = {'metadata': {}, 'inputs': [{'name': 'photo', 'stored_name': 'photo.png'}]}
    assert select_stills({}, SimpleNamespace(root=tmp_path), parent, manifest,
                         [photo], excluded=[digest]) == []
    assert photo.read_bytes() == raw
    assert len(select_stills({}, SimpleNamespace(root=tmp_path), parent, manifest)) == 1
    assert Continuation(prompt='continue', excluded_references=[digest]).excluded_references == [digest]
    with pytest.raises(ValueError):
        Continuation(prompt='continue', excluded_references=['invalid'])
