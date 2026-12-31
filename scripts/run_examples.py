"""Data of Figs. 1 and 5(a), (b): single networks with the course of the training. Result: results/examples.json

usage: python scripts/run_examples.py [--processes N]"""
import argparse
import json
from itertools import product

import numpy as np
from joblib import Parallel, delayed

import _path  # noqa: F401
from recount import networks as N
from recount.config import DATASETS, RESULTS
from recount.simulator import Training, simulate


def attack_example():
    """The Antwerp network with the motor data whose loss of the median rule is closest to the mean loss among those that fit the drawing area."""
    data, found = N.load('motor'), []
    for s in range(60, 67):
        w, c, bad, _ = N.scenario(data, s, city='antwerp', devices=100)
        a = N.attacked_assignment(w, c, bad=bad)
        x = [100 * simulate(data, w, m, 'Median', 'min_max', bad, c, seed=s)['recall'][c] for m in (w['honest'], a)]
        found.append((s, x[0] - x[1], w['pos'][:, 0].min() >= -3))
    mean = np.mean([q[1] for q in found])
    s = min((q for q in found if q[2]), key=lambda q: abs(q[1] - mean))[0]
    w, c, bad, _ = N.scenario(data, s, city='antwerp', devices=100)
    h, a, M = w['honest'], N.attacked_assignment(w, c, bad=bad), w['M']
    held = w['cnt'][:, c].astype(float)
    of_honest = np.where(bad, 0, held)
    return dict(seed=s, target=c, position=(w['pos'] + np.random.default_rng(1).normal(0, .03, w['pos'].shape)).tolist(), gateway=w['gateway'].tolist(),       # small shifts, since several devices can share a place
                honest=h.tolist(), attacked=a.tolist(), malicious=bad.astype(int).tolist(), class_share_of_device=(held / 400.).tolist(),
                share=[(100 * np.bincount(m, weights=of_honest, minlength=M) / of_honest.sum()).tolist() for m in (h, a)],
                recall={r: {n: [100 * q[c] for q in simulate(data, w, m, r, 'min_max', bad, c, seed=s, trace=True)['course']['recall']] for n, m in (('honest', h), ('attacked', a))}
                        for r in ('Median', 'NNM', 'MultiKrum', 'RECOUNT')})


def course(ds, s, attack, rounds=30):
    data = N.load(ds)
    w, c, bad, _ = N.scenario(data, s)
    return w, c, bad, simulate(data, w, w['honest'], 'RECOUNT', attack, bad, c, seed=s, training=Training(rounds=rounds), trace=True)['course']


def matrix_example(ds, s, attack):
    w, c, bad, o = course(ds, s, attack)
    main = w['cnt'].argmax(1)
    order = np.r_[np.where(~bad)[0][np.argsort(main[~bad], kind='stable')], np.where(bad)[0]]
    return dict(dataset=ds, seed=s, attack=attack, main=main[order].tolist(), bad=bad[order].astype(int).tolist(), approval=np.round(o['approval'][19][order][:, order], 2).tolist(),
                added=np.round(np.array(o['added'])[:, order], 3).tolist())


def votes_and_uniqueness(ds, s, attack):
    # a training with 20 rounds: the schedule of the learning rate follows the number of rounds
    _, _, bad, o = course(ds, s, attack, 20)
    return dict(attack=attack, uniqueness=np.round(o['uniqueness'][-1], 3).tolist(), vote=np.round(o['vote'][-1], 3).tolist(), bad=bad.astype(int).tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--processes', type=int, default=1)
    P = Parallel(n_jobs=p.parse_args().processes)
    RESULTS.mkdir(parents=True, exist_ok=True)
    json.dump(dict(attack=attack_example(), matrices=[matrix_example('activity', 31, a) for a in ('reversed', 'push')],
                   scatter=P(delayed(votes_and_uniqueness)(ds, s, a) for ds, s, a in product(DATASETS, range(30, 34), ('reversed', 'push')))), open(RESULTS / 'examples.json', 'w'))
