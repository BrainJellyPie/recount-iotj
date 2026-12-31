"""Tables S-I and S-XXX: numerical checks of the stated properties and votes for models of different size. Results: results/checks.json, results/model_size.json

usage: python scripts/run_checks.py [--processes N]"""
import argparse
import json
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed

import _path  # noqa: F401
from recount import networks as N
from recount.attacks import ESTABLISHED
from recount.config import DATASETS, RESULTS
from recount.models import MLP
from recount.simulator import Training, simulate


def independence(ds, s=40):
    """RECOUNT and the median rule for seven assignments: relative difference of the parameters and share of different predictions."""
    data = N.load(ds)
    w, c, bad, _ = N.scenario(data, s)
    out, first = [], {}
    for a in [w['honest'], *N.random_assignments(w, 4, s), N.attacked_assignment(w, c), N.attacked_assignment(w, c, bad=bad)]:
        row = {}
        for m in ('RECOUNT', 'Median'):
            o = simulate(data, w, a, m, 'min_max', bad, c, seed=s, trace=True)
            f = first.setdefault(m, o)
            row[m] = float((o['model'] - f['model']).norm() / f['model'].norm()), float((o['predicted'] != f['predicted']).mean())
        out.append(row)
    return out[1:]


def approval(ds, s, rounds):
    """Pairs of devices: cosine of their complete updates and change of the loss of one device after a small step along the update of the other one."""
    data = N.load(ds)
    X, Y = data[:2]
    w, c, _, _ = N.scenario(data, s)
    K, idx = w['K'], w['idx']
    model, net = simulate(data, w, w['honest'], 'RECOUNT', target=c, seed=s, training=Training(rounds=rounds), trace=True)['model'], MLP(X.shape[1], 64, w['C'])
    b = torch.gather(idx[None].expand(10, -1, -1), 2, torch.randint(0, 400, (10, K, 32), generator=torch.Generator().manual_seed(s)))
    U = net.steps(model.repeat(K, 1), X, Y, b, .1) - model
    Z, step = U / U.norm(dim=1, keepdim=True), .1 * float(U.norm(dim=1).median())
    x, y = X[idx.reshape(-1)], Y[idx.reshape(-1)]

    def loss(v):
        return F.cross_entropy(net.predict(v, x), y, reduction='none').view(K, -1).mean(1)
    before = loss(model)
    L = torch.stack([loss(model + step * Z[i]) - before for i in range(K)]).numpy()
    pairs = ~np.eye(K, dtype=bool)
    return dict(dataset=ds, cosine=(Z @ Z.T).numpy()[pairs].tolist(), change=(L / (np.abs(L).mean() + 1e-12))[pairs].tolist())


def rogue(ds, s):
    """Exclusions if one gateway falsifies its sum: (round, gateway)."""
    data = N.load(ds)
    w, c, _, _ = N.scenario(data, s)
    o = simulate(data, w, N.attacked_assignment(w, c), 'RECOUNT', target=c, seed=s, rogue=s % w['M'], trace=True)
    return dict(rogue=s % w['M'], excluded=o['course']['excluded'])


def weights(ds, s, attack):
    """Weights of the honest devices and share of the honest devices that satisfy the condition of Proposition S-2(a)."""
    data = N.load(ds)
    w, c, bad, _ = N.scenario(data, s)
    o = simulate(data, w, w['honest'], 'RECOUNT', attack, bad, c, seed=s, trace=True)['course']
    bad = bad if attack else np.zeros(w['K'], bool)
    honest, W, V = ~bad, np.array(o['weight']), np.clip(np.array(o['approval']) / .2, -1, 1)
    others, met = 1 - np.eye(w['K']), []
    for r in range(1, len(W)):
        v = W[r - 1] * np.array(o['uniqueness'][r]) ** .5
        wh, wb = (v * honest)[None] * others, (v * bad)[None] * others
        share = wb.sum(1) / np.maximum(wh.sum(1) + wb.sum(1), 1e-9)
        h = (V[r] * wh).sum(1) / np.maximum(wh.sum(1), 1e-9)
        met.append((h >= (share - .1) / (1 - share))[honest].mean())
    return dict(attack=attack or 'none', honest=float(W[:, honest].mean()), holders=float(W[:, (w['cnt'][:, c] > 40) & honest].mean()), condition=float(np.mean(met)))


def size(ds, hidden, s=40):
    """Approval between honest devices and mean votes after 12 rounds with 20 % colluding devices."""
    data = N.load(ds)
    w, c, bad, _ = N.scenario(data, s)
    o = simulate(data, w, w['honest'], 'RECOUNT', 'min_max', bad, c, seed=s, training=Training(rounds=12, hidden=hidden), trace=True)['course']
    A, b, main = o['approval'][-1], o['vote'][-1], w['cnt'].argmax(1)
    pairs, same = (~bad)[:, None] & (~bad)[None] & ~np.eye(w['K'], dtype=bool), main[:, None] == main[None]
    return dict(dataset=ds, hidden=hidden, parameters=(data[0].shape[1] + 1) * hidden + (hidden + 1) * w['C'], same_class=float(np.median(A[pairs & same])),
                other_class=float(np.median(A[pairs & ~same])), vote_honest=float(b[~bad].mean()), vote_malicious=float(b[bad].mean()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--processes', type=int, default=1)
    P = Parallel(n_jobs=p.parse_args().processes)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = dict(independence=sum(P(delayed(independence)(ds) for ds in DATASETS), []), approval=P(delayed(approval)(ds, s, T) for ds, s, T in product(DATASETS, (40, 41), (1, 5, 15))),
               rogue=P(delayed(rogue)(ds, s) for ds, s in product(DATASETS, range(40, 46))),
               weights=P(delayed(weights)(ds, s, a) for ds, s, a in product(DATASETS, range(8), [None] + ESTABLISHED)))
    json.dump(out, open(RESULTS / 'checks.json', 'w'))
    json.dump(P(delayed(size)(ds, h) for ds, h in product(('motor', 'smartphone', 'activity'), (16, 64, 256, 1024, 4096))), open(RESULTS / 'model_size.json', 'w'))
