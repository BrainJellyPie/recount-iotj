"""Properties of the networks and models that need no training (Sections IV-J, V-A, S-II, S-VII). Result: results/tables/networks.csv

usage: python scripts/describe_networks.py"""
import numpy as np
import pandas as pd

import _path  # noqa: F401
from recount import networks as N
from recount.config import DATASETS, RESULTS
from recount.models import CNN, MLP
from recount.studies import MAIN


def describe(ds):
    data, out = N.load(ds), []
    C = int(data[1].max()) + 1
    for s in MAIN:                                                     # networks of the main comparison
        w, _, _, clean = N.scenario(data, s)
        used = [np.unique(i) for i in w['idx'].numpy()]
        example, times = np.unique(np.concatenate(used), return_counts=True)
        out.append({'used examples that occur in more than one device (%)': 100 * (times > 1).mean(), 'clean examples that also occur in a device (%)': 100 * np.isin(clean.numpy(), example).mean(),
                    'clean examples': len(clean), 'different clean examples, smallest': len(set(clean.tolist())), 'devices': w['K'], 'gateways': w['M'], 'reach': w['ok'].sum(1).mean()})
    q = pd.DataFrame(out)
    t = q.mean()
    t['different clean examples, smallest'] = q['different clean examples, smallest'].min()
    P = MLP(data[0].shape[1], 64, C).size
    return {**t, 'classes': C, 'features': data[0].shape[1], 'training examples': len(data[1]), 'test examples': len(data[3]), 'parameters': P, 'parameters with 2048 hidden units': MLP(data[0].shape[1], 2048, C).size,
            'traffic between gateways and server, share of all updates (%)': 100 * ((t['gateways'] + 1) / t['devices'] + 145 / P)}


if __name__ == '__main__':
    t = pd.DataFrame({ds: describe(ds) for ds in DATASETS})
    X = N.load('smartphone_windows')[0]
    t.loc['parameters of the convolutional model', 'smartphone'] = CNN(X.shape[1], 6).size
    (RESULTS / 'tables').mkdir(parents=True, exist_ok=True)
    t.round(2).to_csv(RESULTS / 'tables' / 'networks.csv')
    print(t.round(2).to_string())
