"""Section S-VI: test for attacked assignments in 60 networks with four honest planners. Result: results/detection.jsonl

usage: python scripts/run_detection.py [--processes N]"""
import argparse
import json
from itertools import product

import numpy as np
from joblib import Parallel, delayed

import _path  # noqa: F401
from recount import networks as N
from recount.config import RESULTS
from recount.detection import Separation, early_products, p_value

PLANNERS = [0., .05, .2, 'honest']                                     # preference for strong links, or the honest assignment of the article


def examine(ds, s):
    data = N.load(ds)
    w, target, _, _ = N.scenario(data, s)
    r = np.random.default_rng([s, 31])
    target = int(r.choice(np.where((w['cnt'] > 40).sum(0) >= 5)[0]))
    statistic, out = Separation(early_products(data, w, s), w['M']), []
    for planner in PLANNERS:
        start = w['honest'] if planner == 'honest' else N.random_assignments(w, 1, 1000 + s, beta=planner, burn=6000)[0]
        z = {**w, 'honest': start}
        tested = [('honest', start)] + [(f'at most {m} moved', N.attacked_assignment(z, target, moves=m)) for m in (4, 8, 12, 16)] + [('without limit', N.attacked_assignment(z, target))]
        for name, a in tested:
            held = np.sort(np.bincount(a, weights=w['cnt'][:, target].astype(float), minlength=w['M']))[::-1]
            out.append(dict(dataset=ds, network=s, planner=str(planner), assignment=name, moved=int((a != start).sum()), behind_two_gateways=float(held[:2].sum() / held.sum()), p=float(p_value(w, a, statistic, s))))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--processes', type=int, default=1)
    a = p.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / 'detection.jsonl', 'w') as f:
        for rows in Parallel(n_jobs=a.processes, return_as='generator')(delayed(examine)(ds, s) for s, ds in product(range(50, 70), ('motor', 'activity', 'indoor'))):
            f.writelines(json.dumps(r) + '\n' for r in rows)
            f.flush()
