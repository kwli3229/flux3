"""Local, single-GPU Longtake backend. Run with python -m flux3.longtake."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import fcntl
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from uuid import uuid4

import httpx
from PIL import Image

from flux3.checkpoints import checkpoint_root, load_checkpoint
from flux3.comfy_client import ComfyClient, _comfy_root, load_workflow, patch_workflow
from flux3.longtake_refs import select_stills
from flux3.source import SourceStore
from flux3.stack import load_stack, repo_root
from flux3.supervisor import free_localhost_port

STACK = '10eros-max-turbo-beta7'
from flux3.constants import DEFAULT_LONGTAKE_OVERLAP as OVERLAP


class Segments:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get('FLUX3_SEGMENT_DIR', '~/.cache/flux3/segments')).expanduser()

    def get(self, segment_id):
        if not re.fullmatch(r'seg_[0-9a-f]{32}', segment_id):
            raise ValueError('invalid segment ID')
        return json.loads((self.root / segment_id / 'segment.json').read_text())

    def ancestor(self, parent, ref):
        # Optional history input must precede the immediate latent parent.
        current = parent['parent_segment_id']
        while current:
            segment = self.get(current)
            if current == ref:
                return segment
            current = segment['parent_segment_id']
        raise ValueError('reference must be an ancestor of the selected parent')

    def from_source(self, source_id):
        """Reuse the original child lineage or atomically register a standalone root."""
        if not re.fullmatch(r'src_[0-9a-f]{32}', source_id):
            raise ValueError('invalid source ID')
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root/'.roots.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # CLI-created records predate the API; recognize those too.
            for path in self.root.glob('seg_*/segment.json'):
                record = json.loads(path.read_text())
                if record['source_id'] == source_id:
                    return record
            source = SourceStore().load(source_id)
            if source['metadata'].get('longtake'):
                raise ValueError('original segment record unavailable for continuation source')
            return self.publish(source_id)

    def publish(self, source_id, parent=None, reference=None):
        m = SourceStore().load(source_id)
        meta = m['metadata']
        if meta['stack'] != STACK or 'output' not in m:
            raise ValueError('expected a standalone 10Eros video source')
        checkpoint = meta['checkpoint_id']
        stages = stage_paths(checkpoint)
        if set(stages) != {'stage1', 'refined'}:
            raise ValueError('expected both stages')
        segment_id = 'seg_' + uuid4().hex
        record = dict(segment_id=segment_id, parent_segment_id=parent, source_id=source_id,
                      checkpoint_id=checkpoint, reference=reference, fps=24,
                      overlap_frames=meta['longtake']['overlap_frames'] if parent else 0,
                      cut_frames=meta['longtake']['cut_frames'] if parent else 0)
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            d = Path(tmp) / segment_id
            d.mkdir(); (d / 'segment.json').write_text(json.dumps(record, indent=2))
            d.rename(self.root / segment_id)
        return record


def stage_paths(checkpoint):
    paths = {}
    for sid in load_checkpoint(checkpoint)['stages']:
        stage = load_checkpoint(sid)
        paths[stage['metadata']['stage']] = stage['tensors_path']
    return paths


@contextmanager
def private_worker(paths, overlap_frames=OVERLAP):
    from importlib.util import module_from_spec, spec_from_file_location
    root = _comfy_root().resolve()
    exp = repo_root() / 'experiments/longtake'
    spec = spec_from_file_location('longtake_patch', exp / 'refined_prefix_probe.py')
    module = module_from_spec(spec); spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix='flux3-longtake-') as tmp:
        base = Path(tmp); nodes = base / 'custom_nodes'; nodes.mkdir()
        for name in ('MiniMax_H3_Semantic_Bridge', 'Flux3Checkpoint.py'):
            (nodes / name).symlink_to((root / 'custom_nodes' / name).resolve(strict=True))
        shutil.copytree(exp.parent.parent / 'scripts/flux3_synctile', nodes / 'flux3_synctile')
        up = 'Comfyui-MMH3-UltimateUpscale'
        shutil.copytree(root / 'custom_nodes' / up, nodes / up, ignore=shutil.ignore_patterns('.git', '__pycache__'))
        module.patch_private_copy(nodes / up / 'nodes/nodes.py', overlap_frames)
        shutil.copy(exp / 'latent_tail.py', nodes / 'longtake.py')
        port = free_localhost_port(); url = f'http://127.0.0.1:{port}'
        env = {**os.environ, 'FLUX3_LONGTAKE_STAGE1': str(paths['stage1']),
               'FLUX3_LONGTAKE_REFINED': str(paths['refined']),
               'FLUX3_CHECKPOINT_DIR': str(checkpoint_root().resolve())}
        proc = subprocess.Popen([root / '.venv/bin/python', root / 'main.py', '--base-directory', base,
                                 '--listen', '127.0.0.1', '--port', str(port), '--disable-auto-launch'],
                                cwd=root, env=env, stdout=__import__('sys').stderr)
        # This is a dedicated CLI process, never the live Studio process.
        previous = os.environ.get('FLUX3_COMFY_OUTPUT_DIR'); os.environ['FLUX3_COMFY_OUTPUT_DIR'] = str(base / 'output')
        try:
            with httpx.Client(base_url=url, trust_env=False, timeout=30) as http:
                for _ in range(120):
                    if proc.poll() is not None: raise RuntimeError('test worker exited')
                    try:
                        if 'Flux3LongtakePrefix' in http.get('/object_info/Flux3LongtakePrefix').json(): break
                    except httpx.TransportError: pass
                    time.sleep(1)
                else: raise TimeoutError('Longtake worker not ready')
                yield ComfyClient(url, load_stack(STACK), http=http)
        finally:
            if previous is None: os.environ.pop('FLUX3_COMFY_OUTPUT_DIR', None)
            else: os.environ['FLUX3_COMFY_OUTPUT_DIR'] = previous
            proc.terminate()
            try: proc.wait(30)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()


def append(store, parent_id, prompt, frames=73, seed=None, ref=None, frame=0, *,
           stills=(), preserve_parent_stills=True, ancestor_depth=None, overlap_frames=OVERLAP,
           extension_prompt=None, refiner=None, refiner_steps=None, resident_client=None, excluded_references=()):
    if overlap_frames not in (22, 39, 56) or frames <= overlap_frames:
        raise ValueError('choose 22, 39 or 56 overlap frames and a longer child')
    if not prompt.strip() or not (39 <= frames <= 362 and (frames-5) % 17 == 0):
        raise ValueError('supply a prompt and an H3 length of 39 + 17*k, at most 362')
    parent = store.get(parent_id); sources = SourceStore(); m = sources.load(parent['source_id'])
    if m['metadata']['frames'] < overlap_frames: raise ValueError('parent shorter than overlap')
    if seed is None: seed = secrets.randbits(53)
    selected = select_stills(store, sources, parent, m, stills, preserve_parent_stills, ancestor_depth, ref, frame, excluded=excluded_references)
    reference = next(({'segment_id': r['segment_id'], 'frame': r['frame']} for _, r in selected
                      if ref and r['kind'] == 'ancestor'), None)
    paths = stage_paths(parent['checkpoint_id'])
    worker = nullcontext(resident_client) if resident_client is not None else private_worker(paths, overlap_frames)
    with worker as client:
        inputs=[]; names=[]; origins=[]
        for index, (png, origin) in enumerate(selected):
            with Image.open(BytesIO(png)) as image:
                name,data=client._upload_image(image, f'longtake-{index}.png')
            names.append(name); inputs.append((name,data)); origins.append({**origin, 'name':name})
        stack = load_stack(STACK); path = stack.workflow_path(); old = m['workflow']; dims=old['164']['inputs']
        g=patch_workflow(load_workflow(path), prompt=prompt,width=dims['width'],height=dims['height'],
                         steps=old['124']['inputs']['steps'],frames=frames,seed=seed,
                         mode='reference' if names else 'generate',ref_image_names=names,ref_image_size='match',
                         refiner_steps=stack.comfy.refiner_steps if refiner_steps is None else refiner_steps)
        # Retain the parent's configured model-only style chain, independent of its image conditioning.
        model_link = old['173']['inputs']['model']
        style_nodes = []
        while old[model_link[0]]['class_type'] == 'LoraLoaderModelOnly':
            style = old[model_link[0]]['inputs']; style_nodes.append(style)
            model_link = style['model']
        for i, style in enumerate(reversed(style_nodes)):
            key = f'longtake_style_{i}'
            g[key] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {**style, 'model': model_link}}
            model_link = [key, 0]
        g['173']['inputs']['model'] = model_link
        g['prefix']={'class_type':'Flux3LongtakePrefix','inputs':{'latent':g['125']['inputs']['latent_image'],'overlap_frames':overlap_frames}}
        g['125']['inputs']['latent_image']=['prefix',0]
        if (refiner or ('synctile' if 'sync' in old else 'mmh3')) == 'synctile':
            from flux3.synctile import configure_synctile
            configure_synctile(g, anchor_frames=overlap_frames, parent=old)
        if resident_client is not None:
            g['prefix']['class_type'] = 'Flux3ResidentPrefix'
            g['prefix']['inputs']['checkpoint'] = paths['stage1'].parent.name
            g['tail'] = {'class_type': 'Flux3ParentTail', 'inputs': {
                'checkpoint': paths['refined'].parent.name, 'overlap_frames': overlap_frames}}
            if 'sync' in g:
                g['sync']['inputs']['parent_tail'] = ['tail', 0]
            else:
                g['163']['class_type'] = 'Flux3AnchoredMMH3'
                g['163']['inputs']['parent_tail'] = ['tail', 0]
        lineage={'parent_segment_id':parent_id,'parent_checkpoint_id':parent['checkpoint_id'],
                 'overlap_frames':overlap_frames,'cut_frames':overlap_frames//2,'reference':reference,
                 'preserve_parent_stills':preserve_parent_stills,'ancestor_depth':ancestor_depth,'stills':origins,
                                  'excluded_references':list(excluded_references)}
        if extension_prompt is not None:
            lineage.update(parent_source_id=parent['source_id'], extension_prompt=extension_prompt)
        client._render_graph(g,inputs,prompt,seed,frames,path,source_metadata={'longtake':lineage})
        return store.publish(client.last_source_id,parent_id,reference)


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('root').add_argument('source_id'); sub.add_parser('show').add_argument('segment_id')
    p=sub.add_parser('append'); p.add_argument('parent_segment_id'); p.add_argument('prompt'); p.add_argument('--frames',type=int,default=73); p.add_argument('--seed',type=int); p.add_argument('--ref'); p.add_argument('--frame',type=int,default=0)
    p.add_argument('--overlap-frames', type=int, choices=(22,39,56), default=OVERLAP)
    p.add_argument('--still', action='append', default=[])
    p.add_argument('--preserve-parent-stills', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--ancestor-depth', choices=('1','2','all'))
    args=parser.parse_args(); store=Segments()
    if args.cmd=='root': record=store.publish(args.source_id)
    elif args.cmd=='show': record=store.get(args.segment_id)
    else:
        store.root.mkdir(parents=True,exist_ok=True)
        with (store.root/'.render.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            depth = {'1':1,'2':2}.get(args.ancestor_depth, args.ancestor_depth)
            record=append(store,args.parent_segment_id,args.prompt,args.frames,args.seed,args.ref,args.frame,
                          stills=args.still,preserve_parent_stills=args.preserve_parent_stills,ancestor_depth=depth,
                          overlap_frames=args.overlap_frames)
    print(json.dumps(record,indent=2))

if __name__=='__main__': main()
