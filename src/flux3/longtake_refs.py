"""Select extension stills before starting the render worker."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess

from PIL import Image


def frame_png(sources, segment, frame):
    m = sources.load(segment['source_id'])
    if not 0 <= frame < m['metadata']['frames']:
        raise ValueError('reference frame outside segment')
    path = sources.root / segment['source_id'] / m['output']['stored_name']
    return subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-vf',
        f'select=eq(n\\,{frame})', '-frames:v', '1', '-f', 'image2pipe', '-c:v', 'png', '-threads', '1', '-'])


def select_stills(store, sources, parent, manifest, new=(), preserve=True, depth=None, pinned=None, frame=0, excluded=()):
    if depth not in (None, 1, 2, 'all') or isinstance(depth, bool):
        raise ValueError('ancestor depth must be null, 1, 2, or all')
    if pinned and depth is not None:
        raise ValueError('choose explicit ancestor or ancestor depth, not both')
    selected = []; seen = set()

    def add(raw, origin):
        with Image.open(BytesIO(raw)) as im:
            buf = BytesIO(); im.convert('RGB').save(buf, format='PNG')
        png = buf.getvalue(); digest = sha256(png).hexdigest()
        if digest not in seen and digest not in excluded:
            selected.append((png, {**origin, 'sha256': digest})); seen.add(digest)

    for path in new:
        add(Path(path).read_bytes(), {'kind': 'new'})
        if len(selected) == 9: return selected
    if preserve:
        lineage = manifest['metadata'].get('longtake', {})
        origins = {r['name']: r for r in lineage.get('stills', [])}
        for item in manifest['inputs']:
            origin = origins.get(item['name'], {})
            if origin.get('kind') == 'ancestor' or (not origins and lineage.get('reference')):
                continue  # Includes legacy single-ancestor source packages.
            raw = (sources.root / parent['source_id'] / item['stored_name']).read_bytes()
            add(raw, {'kind': 'preserved', 'from_segment': parent['segment_id'], 'from_input': item['name']})
            if len(selected) == 9: return selected
    eligible = []
    if pinned:
        eligible.append(store.ancestor(parent, pinned))
    else:
        sid = parent['parent_segment_id']
        while sid and depth is not None and (depth == 'all' or len(eligible) < depth):
            rec = store.get(sid); eligible.append(rec); sid = rec['parent_segment_id']
    # Reserve a slot for the root only if it is eligible, then take closest first.
    if eligible and eligible[-1]['parent_segment_id'] is None:
        eligible.insert(0, eligible.pop())
    for rec in eligible:
        add(frame_png(sources, rec, frame), {'kind': 'ancestor', 'segment_id': rec['segment_id'], 'frame': frame})
        if len(selected) == 9: break
    return selected
