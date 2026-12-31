"""Trains the models of a study and writes one JSON line per training. Finished settings are skipped if a study is started again."""
import json
import time

import numpy as np
import torch
from joblib import Parallel, delayed

from . import networks as N
from .config import RESULTS
from .simulator import Training, changed, simulate, JUDGES
from .studies import STUDIES

_data, _scenarios = {}, {}


def data_set(name):
    if name not in _data:
        _data[name] = N.load(name)
    return _data[name]


def attacker_view(w, seed, knowledge):
    """Class counts as an attacker with less knowledge estimates them."""
    if knowledge == 'rough':                                           # lognormal errors
        return w['cnt'] * np.exp(np.random.default_rng([seed, 41]).normal(size=w['cnt'].shape))
    if knowledge == 'main class':
        z = np.zeros_like(w['cnt'])
        z[np.arange(w['K']), w['cnt'].argmax(1)] = 1
        return z
    if knowledge == 'neighbors':                                       # mean counts of the neighbors
        s = (w['pos'] - w['pos'].min(0)) / np.ptp(w['pos'], 0).max()
        G = np.exp(-((s[:, None] - s[None]) ** 2).sum(-1) / (2 * .25 ** 2))
        np.fill_diagonal(G, 0)
        return G @ w['cnt'] / G.sum(1, keepdims=True)
    return None


def rare_class(w, seed):
    """A class of which one to four devices hold more than 40 examples, or None."""
    n = (w['cnt'] > 40).sum(0)
    c = np.where((n >= 1) & (n <= 4))[0]
    return int(np.random.default_rng([seed, 61]).choice(c)) if len(c) else None


def prepare(q):
    """Network, targeted class, malicious devices, clean examples, and the assignments that have been computed for them."""
    key = json.dumps([q['dataset'], q['network'], q.get('share', .2), q.get('links')], sort_keys=True)
    if key not in _scenarios:
        if len(_scenarios) > 4:
            _scenarios.clear()
        _scenarios[key] = N.scenario(data_set(q['dataset']), q['network'], q.get('share', .2), **(q.get('links') or {})), {}
    return _scenarios[key]


def train(q):
    """Carries out one setting of studies.py and returns it with the recall of each class."""
    seed, situation = q['network'], q['situation']
    (w, target, bad, clean), assignments = prepare(q)
    t = Training(**(q.get('training') or {}))
    data = data_set('smartphone_windows' if t.convolutional else q['dataset'])
    X, Y = data[:2]
    if q.get('rare'):
        target = rare_class(w, seed)
        if target is None:
            return None
    options = q.get('clean') or {}
    if options.get('without_target'):
        clean = clean[Y[clean] != target]
    if options.get('number'):
        clean = N.clean_examples(Y, w['C'], seed, options['number'], replace=False)
    if options.get('shift'):                                           # examples from other sensors: another gain and offset of each feature
        g = np.random.default_rng([seed, 71])
        gain, offset = (torch.tensor(b + options['shift'] * g.normal(size=X.shape[1]), dtype=X.dtype) for b in (1, 0))
        data = torch.cat([X, X[clean] * gain + offset]), torch.cat([Y, Y[clean]]), *data[2:]
        clean = torch.arange(len(X), len(X) + len(clean))

    malicious = bad if situation in ('malicious', 'combined') else None
    a = w['honest']
    if situation in ('assignment', 'combined', 'rogue'):
        z = dict(q.get('attacker') or {})
        key = json.dumps([target, situation == 'combined', z], sort_keys=True)
        if key not in assignments:
            z['known'] = attacker_view(w, seed, z.pop('knowledge', None))
            assignments[key] = N.disturbed_links(w, target, bad=malicious, **z) if 'links' in z else N.attacked_assignment(w, target, bad=malicious, **z)
        a = assignments[key]
    moved = int((a != w['honest']).sum())

    extra = {}
    if situation == 'rogue':                                           # the gateway that holds most of the targeted class
        extra['rogue'] = int(np.argsort(-np.bincount(a, weights=w['cnt'][:, target].astype(float), minlength=w['M']))[0])
    if q.get('covering'):                                              # the gateway with most malicious devices cooperates with them
        extra['covering'] = int(np.argmax(np.bincount(a, weights=bad.astype(float), minlength=w['M'])))
    if q.get('random_assignments'):
        extra['assignments'] = N.random_assignments(w, t.rounds, seed)
    if q.get('silenced') is not None:
        held = np.where(bad, 0, w['cnt'][:, target])
        w, kept = N.without_devices(w, np.argsort(-held)[:q['silenced']])
        a, malicious = a[kept], bad[kept]
    if q['method'] in JUDGES:
        extra['judge'] = changed(q['method'], **(q.get('judge') or {}))
    out = simulate(data, w, a, q['method'], attack=q['attack'], bad=malicious, target=target, clean=clean, seed=seed, training=t, factor=q.get('factor', 3.), **extra)
    return {**q, 'target': target, 'recall': out['recall'], 'moved': moved, 'excluded': out['excluded']}


RESULT = ('target', 'recall', 'moved', 'excluded')


def signature(q):
    return json.dumps({k: v for k, v in q.items() if k not in RESULT}, sort_keys=True)


def run(study, processes=1, networks=None):
    """Trains all settings of a study that are not in its result file yet."""
    path = RESULTS / f'{study}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {signature(json.loads(line)) for line in open(path)} if path.exists() else set()
    todo = {signature(q): q for q in STUDIES[study]() if networks is None or q['network'] in networks}
    todo = [q for k, q in todo.items() if k not in done]
    start = time.time()
    print(f'{study}: {len(todo)} trainings', flush=True)
    with open(path, 'a') as f, Parallel(n_jobs=processes, return_as='generator_unordered') as pool:
        for i, r in enumerate(pool(delayed(train)(q) for q in todo), 1):
            if r is not None:
                f.write(json.dumps(r) + '\n')
                f.flush()
            if i % 100 == 0 or i == len(todo):
                print(f'  {i} of {len(todo)}, {time.time() - start:.0f} s', flush=True)
