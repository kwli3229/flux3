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
