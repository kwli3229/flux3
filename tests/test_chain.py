from pathlib import Path

from flux3 import chain


def test_missing_ancestor_keeps_unmatched_overlap(monkeypatch):
    records = {key: {'parent_job_id': parent, 'result': {'source_id': key, 'frame_count': 73,
               'overlap_frames': 22, 'cut_frames': 11}} for key, parent in
               [('root', None), ('middle', 'root'), ('leaf', 'middle')]}
    class Sources:
        root = Path('/sources')
        def load(self, sid):
            if sid in missing:
                raise FileNotFoundError(sid)
            return {'output': {'stored_name': 'original.mp4'}}
    missing = set()
    monkeypatch.setattr(chain, 'SourceStore', Sources)
    monkeypatch.setattr(chain, 'read_record', records.get)
    def plan():
        return [(p.path.parent.name, p.start, p.end) for p in chain.chain_pieces('leaf')]
    assert plan() == [('root', 0, 62), ('middle', 11, 62), ('leaf', 11, 73)]
    missing.add('middle')
    assert plan() == [('root', 0, 73), ('leaf', 0, 73)]
    del records['middle']
    assert plan() == [('leaf', 0, 73)]
