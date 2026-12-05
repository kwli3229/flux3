"""Checkpointed, provider-neutral loop runner. One SQLite file per run."""
import json
import re
import sqlite3
from pathlib import Path


KEY = re.compile(r'[a-z][a-z0-9_]*\Z')


def definition(name):
    if not KEY.fullmatch(name):
        raise ValueError('invalid loop name')
    roots = (Path(__file__).parent / 'loop_defs', Path(__file__).resolve().parents[2] / 'loops')
    file = next((r / name / 'loop.json' for r in roots if (r / name / 'loop.json').is_file()), None)
    if not file:
        raise ValueError(f'unknown loop: {name}')
    spec = json.loads(file.read_text())
    validate(spec)
    return spec


def validate(spec):
    def keyed(items):
        if not isinstance(items, list) or not items:
            raise ValueError('expected nonempty keyed array')
        keys = [x['key'] for x in items]
        if not all(KEY.fullmatch(k) for k in keys) or len(set(keys)) != len(keys):
            raise ValueError('invalid or duplicate key')
        return items
    if not spec['goal'] or not spec['constraints']:
        raise ValueError('goal and constraints required')
    for c in keyed(spec['cycles']):
        steps = keyed(c['steps'])
        if steps[0]['role'] != 'reviewer' or steps[-1]['role'] != 'reviewer':
            raise ValueError('cycle must start and finish with review')
        for step in steps:
            if step['role'] not in ('worker', 'reviewer') or step.get('for_each') not in (None, 'angles'):
                raise ValueError('unknown role or expansion')


def start(path, name, reference, budget, routes):
    spec = definition(name)
    if not reference or budget < 1 or any(not routes.get(r) for r in ('reviewer', 'worker')):
        raise ValueError('reference, positive triangle budget and both routes required')
    state = dict(definition=spec, reference=reference, triangle_budget=budget, routes=routes,
                 pending=[c['key'] for c in spec['cycles']], step=0, item=0, pass_id=1,
                 accepted={}, outputs={}, history=[])
    # Exclusive creation: never replace an existing run, even on parallel starts.
    with Path(path).open('xb'):
        pass
    with sqlite3.connect(path) as db:
        db.execute('create table checkpoint (state text not null)')
        db.execute('insert into checkpoint values (?)', (json.dumps(state),))
    return state


def transact(path, operation=None):
    with sqlite3.connect(Path(path).resolve().as_uri() + '?mode=rw', uri=True) as db:
        if operation:
            db.execute('begin immediate')
        state = json.loads(db.execute('select state from checkpoint').fetchone()[0])
        if operation:
            operation(state)
            db.execute('update checkpoint set state=?', (json.dumps(state),))
        return state


def task(s):
    if not s['pending']:
        return None
    cycle = next(c for c in s['definition']['cycles'] if c['key'] == s['pending'][0])
    step = cycle['steps'][s['step']]
    result = dict(id=f"{s['pass_id']}:{cycle['key']}:{step['key']}:{s['item']}", cycle=cycle['key'],
                  step=step['key'], role=step['role'], route=s['routes'][step['role']],
                  goal=s['definition']['goal'], constraints=s['definition']['constraints'],
                  reference=s['reference'], triangle_budget=s['triangle_budget'], accepted=s['accepted'],
                  inputs=s['outputs'])
    if 'for_each' in step:
        result['angle'] = s['outputs']['choose_angles']['angles'][s['item']]
    return result


def complete(s, task_id, output):
    t = task(s)
    if not t or t['id'] != task_id:
        raise ValueError('stale or unknown task')
    if not isinstance(output, dict) or not output:
        raise ValueError('expected nonempty output object')
    cycle = next(c for c in s['definition']['cycles'] if c['key'] == t['cycle'])
    key = t['step']
    if key == 'choose_angles':
        angles = output.get('angles')
        if not isinstance(angles, list) or not angles or not all(isinstance(a, str) and a.strip() for a in angles) or len(set(angles)) != len(angles):
            raise ValueError('expected distinct named angles')
    if t['role'] == 'worker' and not isinstance(output.get('artifact'), str):
        raise ValueError('worker must return an artifact reference')
    if t['role'] == 'worker' and not output['artifact'].strip():
        raise ValueError('empty artifact reference')
    final = s['step'] == len(cycle['steps']) - 1
    if final:
        if output.get('verdict') not in ('accept', 'reject') or not output.get('evidence'):
            raise ValueError('final review requires accept/reject and evidence')
        if output['verdict'] == 'accept':
            if t['cycle'] == 'refine_polygon':
                triangles = output.get('triangles')
                if type(triangles) is not int or not 0 < triangles <= s['triangle_budget'] or output.get('geometry_ok') is not True:
                    raise ValueError('acceptance requires passing geometry checks and in-budget triangle count')
                s['accepted'][t['cycle']] = s['outputs']['edit_model']['artifact']
            else:
                s['accepted'][t['cycle']] = s['outputs'].copy()
    if 'angle' in t:
        s['outputs'].setdefault(key, {})[t['angle']] = output
        s['item'] += 1
        if s['item'] < len(s['outputs']['choose_angles']['angles']):
            return
    else:
        s['outputs'][key] = output
    s['item'] = 0
    if not final:
        s['step'] += 1
        return
    s['history'].append(dict(cycle=t['cycle'], outputs=s['outputs']))
    s['pending'].pop(0)
    s.update(outputs={}, step=0, pass_id=s['pass_id'] + 1)


def reloop(s, key, count):
    if s['pending'] or count < 1 or key not in [c['key'] for c in s['definition']['cycles']]:
        raise ValueError('re-loop requires a finished run, known cycle and positive count')
    s['pending'].extend([key] * count)
