"""Collects the results of all studies. Writes results/tables/<table>.csv (tables of the supplementary material and Table II of the article)
and results/figure_data.json for make_figures.py. Tables whose studies have not been carried out yet are skipped.

usage: python scripts/make_tables.py"""
import json

import numpy as np
import pandas as pd

import _path  # noqa: F401
from recount.attacks import ESTABLISHED, FAMILIES, KNOWN
from recount.config import DATASETS, DEVICE, FIVE, GATEWAY, HIERARCHICAL, RESULTS, ROBUST, SKETCH, WITH_CLEAN_DATA, independent
from recount.studies import ATTACKERS, PARTS_OF_RECOUNT, PROPERTIES, SETTINGS_OF_RECOUNT, VARIANTS_WITH_CLEAN_DATA

SITUATIONS = ['none', 'assignment', 'malicious', 'combined', 'rogue']
BOTH = ['targeted', 'all']                                             # recall of the targeted class, mean recall of all classes
FIGURES, VALUES, written, skipped = {}, [], [], []
(RESULTS / 'tables').mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ reading
def read(study):
    """Results of a study with the recall in percent."""
    d = pd.DataFrame([json.loads(line) for line in open(RESULTS / f'{study}.jsonl')])
    d['targeted'] = [100 * r[c] for r, c in zip(d.recall, d.target)]
    d['all'] = [100 * np.mean(r) for r in d.recall]
    d['lowest'] = [100 * min(r) for r in d.recall]
    d['attack'] = d.attack.fillna('none')
    d['share'] = d.share.fillna(.2) if 'share' in d else .2
    for key in ('attacker', 'links', 'training', 'clean', 'judge'):
        d[key] = d[key].map(lambda x: x if isinstance(x, dict) else {}) if key in d else [{} for _ in range(len(d))]
    return d


def expand(d):
    """Rules whose model does not depend on the assignment have the same results for all assignments."""
    q = d[d.method.map(independent)]
    return pd.concat([d] + [q[q.situation == a].assign(situation=b) for a, b in (('none', 'assignment'), ('malicious', 'combined'))], ignore_index=True)


def worse_assignment(d, by=()):
    """For the hierarchical defenses, the attacker uses the one of the two assignments that leaves the lower recall of the targeted class."""
    other = d.attacker.map(lambda a: a.get('packed') == 'malicious')
    d, z = d[~other], d[other]
    for key, q in z.groupby(['method', *by]):
        i = (d[['method', *by]] == list(key)).all(axis=1) & (d.situation == 'combined')
        if q.targeted.mean() < d[i].targeted.mean():
            d = pd.concat([d[~i], q], ignore_index=True)
    return d


def text(needs):
    """Decorator for the functions that compute single values of the text: (section, quantity, value)."""
    def wrap(f):
        missing = [s for s in needs if not (RESULTS / s).exists()]
        if missing:
            skipped.append(('values_in_text, ' + f.__name__, missing))
        else:
            VALUES.extend(f())
        return f
    return wrap


def table(name, needs):
    """Decorator for the functions below: carries them out if their studies have been finished and writes the table."""
    def wrap(f):
        missing = [s for s in needs if not (RESULTS / s).exists()]
        if missing:
            skipped.append((name, missing))
            return f
        out = f()
        if out is not None:
            (out if name == 'S01_checks' else out.round(2)).to_csv(RESULTS / 'tables' / f'{name}.csv')
            written.append(name)
        return f
    return wrap


def bootstrap(x, layout, n=10000):
    """95 % interval. Complete layouts are resampled because the networks of one layout share positions and links."""
    r, x, layout = np.random.default_rng(0), np.asarray(x), np.asarray(layout)
    g = [x[layout == s] for s in sorted(set(layout))]
    return np.quantile([np.concatenate([g[i] for i in r.integers(0, len(g), len(g))]).mean() for _ in range(n)], [.025, .975])


def per_network(d):
    return d.groupby(['dataset', 'network', 'method', 'situation'])[BOTH + ['lowest']].mean().reset_index()


def differences(first, rules, n, situation='combined'):
    """First method minus each rule: mean, interval, and number of networks with a positive difference."""
    out = {}
    for v in ('all', 'targeted'):
        w = n[n.situation == situation].set_index(['dataset', 'network', 'method'])[v].unstack()
        for m in rules:
            x = (w[first] - w[m]).dropna()
            low, high = bootstrap(x.values, x.index.get_level_values(1))
            out.setdefault(m, {}).update({(v, 'mean'): x.mean(), (v, 'low'): low, (v, 'high'): high, (v, 'ahead'): int((x > 0).sum())})
    return pd.DataFrame(out).T


def means(d, rows, columns, equal_data_sets=False):
    """Mean recall of the targeted class and of all classes for each combination of rows and columns."""
    rows, columns = (list(np.atleast_1d(k)) for k in (rows, columns))
    if equal_data_sets:
        d = d.groupby(['dataset', *rows, *columns])[BOTH].mean().reset_index()
    return d.groupby(rows + columns)[BOTH].mean().unstack([len(rows) + i for i in range(len(columns))])


# ------------------------------------------------------------------ main comparison
def main_results():
    d = expand(worse_assignment(read('main')))
    signed = d[d.method.str.startswith('device:') & (d.situation == 'none')]          # a rogue gateway cannot change signed updates
    d = pd.concat([d, signed.assign(situation='rogue')], ignore_index=True)
    n = per_network(d[d.method != 'device:Server'])
    mean = {v: n.groupby(['dataset', 'method', 'situation'])[v].mean().groupby(['method', 'situation']).mean().unstack()[SITUATIONS] for v in BOTH + ['lowest']}

    def best_first(rules):
        return sorted(rules, key=lambda r: -mean['all'].loc[r, 'combined'])
    order = ['RECOUNT', *WITH_CLEAN_DATA, *best_first(SKETCH), *best_first(DEVICE), *best_first(HIERARCHICAL), 'FedAvg', *best_first(ROBUST)]
    return d, n, mean, order


ORDER = ['RECOUNT', *WITH_CLEAN_DATA, *SKETCH, *DEVICE, *HIERARCHICAL, *GATEWAY]
if (RESULTS / 'main.jsonl').exists():
    D, NETWORKS, MEAN, ORDER = main_results()
MAIN = ['main.jsonl']


def ordered(t):
    return t.reindex([m for m in ORDER if m in t.index.get_level_values(0)], level=0 if t.index.nlevels > 1 else None)


@table('S03_targeted_class', MAIN)
def _():
    by = NETWORKS[NETWORKS.situation == 'combined'].groupby(['method', 'dataset']).targeted.mean().unstack()[DATASETS]
    FIGURES['main'] = dict(rules=ORDER, situations=SITUATIONS, targeted=MEAN['targeted'].loc[ORDER].T.values.tolist(), all_classes=MEAN['all'].loc[ORDER].T.values.tolist())
    server = D[D.method == 'device:Server'].groupby('dataset').targeted.mean().mean()
    t = pd.concat([MEAN['targeted'].loc[ORDER], by.loc[ORDER]], axis=1)
    t.loc['clean examples alone', 'none'] = server
    return t


@table('S04_all_classes', MAIN)
def _():
    by = NETWORKS[NETWORKS.situation == 'combined'].groupby(['method', 'dataset'])['all'].mean().unstack()[DATASETS]
    return pd.concat([MEAN['all'].loc[ORDER], by.loc[ORDER], MEAN['lowest'].loc[ORDER, 'combined'].rename('lowest class')], axis=1)


@table('S05_differences', MAIN)
def _():
    parts = {'RECOUNT, combined attack': differences('RECOUNT', [m for m in ORDER if m not in ['RECOUNT', *WITH_CLEAN_DATA]], NETWORKS)}
    for s in ('combined', 'none'):
        parts[f'RECOUNT with clean data, {s}'] = differences('RECOUNT+', ['sketch:FLTrust', 'device:FLTrust', 'RECOUNT', 'FedAvg'], NETWORKS, s)
    return pd.concat(parts)


def by_attack(d):
    d = d[d.situation.isin(['malicious', 'combined'])]
    return ordered(means(d, 'method', ['situation', 'attack'], True)).reindex(columns=pd.MultiIndex.from_product([BOTH, ['malicious', 'combined'], ESTABLISHED]))


@table('S06_by_attack', MAIN)
def _():
    return by_attack(D)


@table('S07_one_average', ['one_average.jsonl'])
def _():
    n = per_network(read('one_average'))
    t = n.groupby(['dataset', 'method', 'situation'])[BOTH].mean().groupby(['method', 'situation']).mean().unstack()
    w = n[n.method.isin(ROBUST)].groupby(['dataset', 'network', 'situation']).targeted.mean().unstack()
    print(f'one average per round: the robust rules lose the class in {(w.malicious > w.combined).sum()} of {len(w)} networks')
    return ordered(t).reindex(columns=pd.MultiIndex.from_product([BOTH, ['none', 'malicious', 'combined']]))


@table('S08_noise', ['noise.jsonl'])
def _():
    return ordered(means(read('noise'), 'method', 'attack', True))


@table('S09_rare_classes', ['rare_classes.jsonl'])
def _():
    d = read('rare_classes')
    n = d[d.attack != 'none'].groupby(['dataset', 'network', 'method'])[BOTH].mean().reset_index().assign(situation='combined')
    differences('RECOUNT', [m for m in ORDER if m in set(n.method) and m not in ['RECOUNT', *WITH_CLEAN_DATA]], n).round(2).to_csv(RESULTS / 'tables' / 'S09_rare_classes_differences.csv')
    return ordered(means(d, 'method', 'attack', True))


@table('S10_new_networks', ['new_networks.jsonl'])
def _():
    n = per_network(expand(read('new_networks')))
    rules = [m for m in ORDER if m in set(n.method)]
    t = ordered(n.groupby(['method', 'situation'])[BOTH].mean().unstack())[[(v, s) for v in BOTH for s in ('none', 'combined')]]
    return t.join(pd.concat([differences('RECOUNT', [m for m in rules if m not in ['RECOUNT', *WITH_CLEAN_DATA]], n), differences('RECOUNT+', WITH_CLEAN_DATA[1:], n)]).rename(columns=lambda c: f'difference, {c}', level=0))


# ------------------------------------------------------------------ attackers with less power and properties of the networks
def attackers():
    w = read('weaker_attackers')
    t = w.groupby(['label', 'method', 'dataset'])[BOTH].mean().groupby(['label', 'method']).mean().unstack()
    b = D[(D.situation == 'malicious') & (D.attack == 'min_max') & (D.network < 4)]
    honest = b[b.method.isin(FIVE)].groupby(['method', 'dataset'])[BOTH].mean().groupby('method').mean()
    t.loc['honest assignment'] = honest.unstack()
    recount = b[b.method == 'RECOUNT'].groupby('dataset').targeted.mean().mean()
    return t, w.groupby('label').moved.mean(), recount


@table('S11_weaker_attackers', MAIN + ['weaker_attackers.jsonl', 'few_malicious.jsonl'])
def _():
    t, moved, recount = attackers()
    shown = {'honest assignment': 'honest assignment', 'links of 4 devices disturbed': '4 links disturbed', 'links of 8 devices disturbed': '8 links disturbed', 'links of 12 devices disturbed': '12 links disturbed',
             'counts from neighbors': 'counts from neighbors', 'main class known': 'main class known', 'rough counts': 'rough counts', 'spreading only': 'spreading only', 'packing only': 'packing only', 'complete control': 'complete control'}
    FIGURES.setdefault('power', {})['attackers'] = dict(names=list(shown.values()), by_rule=t.targeted.loc[list(shown), FIVE].T.values.tolist(), recount=recount)
    out = t.targeted[FIVE].loc[['honest assignment'] + [a for a in ATTACKERS if 'only' not in a or a.startswith('only')]]
    f = means(read('few_malicious'), ['share', 'situation'], 'method').targeted[FIVE]
    f.index = [f'{100 * s:.0f} % malicious devices, {"honest" if k == "malicious" else "attacked"} assignment' for s, k in f.index]
    out = pd.concat([out, f])
    out.insert(0, 'moved devices', moved.reindex(out.index))
    out['mean'] = out[FIVE].mean(axis=1)
    return out


@table('S11_properties', ['properties.jsonl'])
def _():
    d = read('properties')
    rules, own = d[d.method.isin(FIVE)], d[d.method == 'RECOUNT']
    moves = rules[rules.links.map(len) == 0].assign(moves=lambda x: [a.get('moves', 99) for a in x.attacker])
    y = moves.groupby(['method', 'moves']).targeted.mean().unstack().loc[FIVE]
    x, recount = moves.groupby('moves').moved.mean(), own[own.links.map(len) == 0].targeted.mean()
    F = FIGURES.setdefault('power', {})
    F['moves'] = dict(x=x.tolist(), attacked_rules=y.values.tolist(), attacked=y.mean().tolist(), honest=None, recount=[recount] * len(x))
    out = [pd.DataFrame({'property': 'moved devices', 'value': x, 'robust, attacked': y.mean(), 'RECOUNT': recount})]
    normal = dict(reach=3, alpha=.1, rho=.3, gateways=8)
    for key in PROPERTIES:
        values = sorted([*PROPERTIES[key], normal[key]])
        z = rules[rules.links.map(lambda k: key in k)].assign(value=lambda q: [k[key] for k in q.links]).groupby(['situation', 'method', 'value']).targeted.mean().unstack()
        honest, attacked = z.loc['malicious'].loc[FIVE].copy(), z.loc['combined'].loc[FIVE].copy()
        honest[normal[key]], attacked[normal[key]] = y[0], y[99]
        r = own[own.links.map(lambda k: key in k)].assign(value=lambda q: [k[key] for k in q.links]).groupby('value').targeted.mean()
        r[normal[key]] = recount
        F[key] = dict(x=values, main=normal[key], attacked_rules=attacked[values].values.tolist(), attacked=attacked[values].mean().tolist(), honest=honest[values].mean().tolist(), recount=r[values].tolist())
        out.append(pd.DataFrame({'property': key, 'value': values, 'robust, honest': honest[values].mean().values, 'robust, attacked': attacked[values].mean().values, 'RECOUNT': r[values].values}))
    return pd.concat(out, ignore_index=True)


@table('S12_operations', MAIN + ['weaker_attackers.jsonl', 'random_assignment.jsonl', 'silenced.jsonl'])
def _():
    t, _, _ = attackers()
    out = {f'operations: {a}': [t[v].loc[a, FIVE].mean() for v in BOTH] for a in ('honest assignment', 'spreading only', 'packing only', 'complete control')}
    b = means(D[(D.network < 4) & D.situation.isin(['malicious', 'combined'])], 'method', 'situation', True)
    r = means(read('random_assignment').assign(z=0), 'method', 'z', True)
    out['random assignment: honest'] = [b[v, 'malicious'][ROBUST].mean() for v in BOTH]
    out['random assignment: attacked'] = [b[v, 'combined'][ROBUST].mean() for v in BOTH]
    out['random assignment: new in each round'] = [r[v, 0][ROBUST].mean() for v in BOTH]
    out['random assignment: RECOUNT, any'] = [b[v, 'combined']['RECOUNT'] for v in BOTH]
    s = read('silenced').groupby(['method', 'silenced'])[BOTH].mean()
    out.update({f'silenced: {m}, {n} devices': s.loc[(m, n)].tolist() for m in ('RECOUNT', 'RECOUNT+', 'FedAvg') for n in (0, 2, 3, 8)})
    return pd.DataFrame(out, index=BOTH).T


@table('S13_longer_training', MAIN + ['longer_training.jsonl'])
def _():
    d = read('longer_training')
    d['rounds'] = [t['rounds'] for t in d.training]
    b = D[(D.attack == 'min_max') & (D.network < 2) & (D.situation == 'combined') & D.method.isin(set(d.method))]
    return ordered(means(pd.concat([b.assign(rounds=30), d]), 'method', 'rounds', True))


@table('S14_balanced', ['balanced.jsonl'])
def _():
    d = read('balanced')
    d['alpha'] = [k['alpha'] for k in d.links]
    return ordered(means(d, 'method', ['alpha', 'attack']).targeted.sort_index(axis=1))


# ------------------------------------------------------------------ measured networks and further models
def cells(d, v):
    return {f'{m}|{s}': [g[v].mean(), *bootstrap(g[v], g.network, 4000)] for (m, s), g in d.groupby(['method', 'situation'])}


SHOWN = ['RECOUNT', 'RECOUNT+', 'device:FLTrust', 'sketch:FLAME', 'device:FLAME', 'device:LASA', 'device:AlignIns', 'FedAvg', 'RFA', 'NNM', 'Median']


@table('S15_measured', ['measured.jsonl'])
def _():
    d = read('measured')
    d['city'] = [k['city'] for k in d.links]
    d = expand(worse_assignment(d, ['city']))
    for c in ('antwerp', 'london'):
        q = d[(d.city == c) & d.method.isin(SHOWN)]
        FIGURES.setdefault('real', dict(rules=SHOWN))[c] = dict(target=cells(q, 'targeted'), macro=cells(q, 'all'))
    n = d.groupby(['city', 'dataset', 'network', 'method', 'situation'])[BOTH].mean().reset_index()
    n['dataset'] = n.city + n.dataset
    rules = [m for m in ORDER if m in set(n.method)]
    pd.concat([differences('RECOUNT', [m for m in rules if m not in ['RECOUNT', *WITH_CLEAN_DATA]], n), differences('RECOUNT+', WITH_CLEAN_DATA[1:], n)]).round(2).to_csv(RESULTS / 'tables' / 'S16_measured_differences.csv')
    return ordered(means(d, 'method', ['city', 'situation'])).drop(columns='assignment', level=2)


@table('S17_other_models', ['other_models.jsonl'])
def _():
    d = expand(read('other_models'))
    d['model'] = ['convolutional' if t.get('convolutional') else 'large' for t in d.training]
    for k in ('convolutional', 'large'):
        FIGURES.setdefault('real', dict(rules=SHOWN))[k] = dict(target=cells(d[(d.model == k) & d.method.isin(SHOWN)], 'targeted'))
    return ordered(means(d, 'method', ['model', 'situation'])).drop(columns='assignment', level=2)


# ------------------------------------------------------------------ shares of malicious devices and adaptive attacks
@table('S18_share_of_malicious', ['share_of_malicious.jsonl'])
def _():
    d = read('share_of_malicious')
    push, d = d[d.attack == 'push'], d[d.attack != 'push']
    print('40 % of the devices send the common push:', push.groupby('method').targeted.mean().round(1).to_dict())
    FIGURES['share'] = {a: {m: [[100 * x for x in q.index], q.tolist()] for m, q in ((m, z.groupby('share')['all'].mean()) for m, z in d[d.attack == a].groupby('method'))} for a in ('reversed', 'min_max')}
    return ordered(means(d, 'method', ['attack', 'share']))


@table('S19_adaptive', ['adaptive.jsonl', 'new_networks.jsonl'])
def _():
    d, e = read('adaptive'), read('new_networks')
    e = e[(e.situation == 'malicious') & e.method.isin(set(d.method))]
    t, a, b = means(d, 'method', 'attack'), sum(FAMILIES.values(), []), means(e, 'method', 'attack')
    every = pd.concat([d[~d.attack.isin(KNOWN)], e]).groupby(['method', 'dataset', 'network'])[BOTH].min()
    worst = every.groupby('method').mean()                             # the most harmful attack is selected in each network
    out = ordered(pd.concat([b.targeted[ESTABLISHED].min(axis=1).rename('established'), t.targeted[a]], axis=1))
    out['lowest, one attack'], out['lowest, selected in each network'] = out.min(axis=1), worst.targeted
    out['lowest, all classes'] = pd.concat([b['all'][ESTABLISHED], t['all'][a]], axis=1).min(axis=1)
    out = pd.concat([out, t.targeted[KNOWN]], axis=1).loc[out.index]
    interval = {m: bootstrap(q.values, q.index.get_level_values(2)) for m, q in every.targeted.groupby(level=0)}
    out['interval, low'], out['interval, high'] = ([interval[m][i] for m in out.index] for i in (0, 1))
    FIGURES['tail'] = dict(rules=list(out.index), families=['established', *FAMILIES, 'worst per network', 'known'],
                           target=[[b.targeted.loc[m, ESTABLISHED].min(), *[t.targeted.loc[m, f].min() for f in FAMILIES.values()], worst.targeted[m], t.targeted.loc[m, KNOWN].min()] for m in out.index])
    return out


@table('S20_hidden_and_late', ['hidden_and_late.jsonl'])
def _():
    return ordered(means(read('hidden_and_late'), 'method', 'attack'))


@table('S21_covering_gateway', MAIN + ['covering_gateway.jsonl'])
def _():
    d = read('covering_gateway')
    d['case'] = ['no cooperation' if not j else 'with requests' if j['request'] else 'without requests' for j in d.judge]
    b = D[(D.situation == 'malicious') & D.method.isin(['RECOUNT', 'RECOUNT+']) & D.attack.isin(['reversed', 'min_max'])]
    t = means(pd.concat([d, b.assign(case='no cooperation')]), ['method', 'case'], 'attack')
    t['mean round of the exclusion'] = d[d.case == 'with requests'].groupby(['method', 'case']).excluded.mean() + 1
    return t


@table('S22_missing_class', ['missing_class.jsonl'])
def _():
    return ordered(means(read('missing_class'), 'method', 'attack'))


@table('S23_clean_data', ['clean_data.jsonl'])
def _():
    d = read('clean_data')
    d['number'], d['deviation'] = [c['number'] for c in d.clean], [c['shift'] for c in d.clean]
    return means(d, ['deviation', 'number'], ['method', 'attack']).targeted


# ------------------------------------------------------------------ parts and settings
def forty(d):
    return d.assign(attack=np.where(d.share == .4, '40 % colluding', d.attack))


@table('S24_number_of_votes', ['number_of_votes.jsonl'])
def _():
    return means(forty(read('number_of_votes')), 'label', 'attack')


@table('S25_sharing_limit', ['sharing_limit.jsonl'])
def _():
    return means(read('sharing_limit'), 'label', 'attack')


@table('S26_variants', ['variants.jsonl'])
def _():
    d = read('variants')
    t = means(forty(d[d.label.isin([*PARTS_OF_RECOUNT, *SETTINGS_OF_RECOUNT])]), 'label', 'attack').loc[[*PARTS_OF_RECOUNT, *SETTINGS_OF_RECOUNT]]
    means(d[d.label.isin(VARIANTS_WITH_CLEAN_DATA)], 'label', 'attack').loc[list(VARIANTS_WITH_CLEAN_DATA)].round(2).to_csv(RESULTS / 'tables' / 'S27_variants_with_clean_data.csv')
    print(d[d.situation.eq('rogue') | d.label.str.startswith('enlarged')].groupby('label')[BOTH].mean().round(1).to_string())
    columns, shown = ['none', 'reversed', 'push', '40 % colluding'], {'without judgment': 'no judgment', 'votes only': 'votes only', 'uniqueness only': 'uniqueness only', 'votes counted without the uniqueness': 'unshared votes'}
    FIGURES.setdefault('inside', {})['parts'] = [(name, (t.targeted.loc[k, columns] - t.targeted.loc['RECOUNT', columns]).tolist()) for k, name in shown.items()]
    return t


@table('S28_few_shared_examples', ['few_shared_examples.jsonl'])
def _():
    return ordered(means(read('few_shared_examples'), 'method', 'attack'))


@table('S28_momentum', MAIN + ['without_momentum.jsonl'])
def _():
    d = read('without_momentum')
    b = D[(D.network < 2) & D.method.isin(set(d.method)) & (D.situation.eq('none') | D.situation.eq('combined') & D.attack.isin(['reversed', 'min_max']))]
    return ordered(means(pd.concat([d.assign(momentum=0.), b.assign(momentum=.85)]), 'method', ['attack', 'momentum'])['all'].sort_index(axis=1))


@table('S29_detection', ['detection.jsonl'])
def _():
    d = pd.DataFrame([json.loads(line) for line in open(RESULTS / 'detection.jsonl')])
    d['alarm'], d['behind two gateways'] = 100 * (d.p <= .05), 100 * d.behind_two_gateways
    return d.groupby(['assignment', 'planner'], sort=False)[['alarm', 'moved', 'behind two gateways']].mean().unstack(sort=False)


@table('S30_model_size', ['model_size.json'])
def _():
    d = pd.DataFrame(json.load(open(RESULTS / 'model_size.json')))
    return d.groupby('hidden').agg(fewest=('parameters', 'min'), most=('parameters', 'max'), **{k: (k, 'mean') for k in ('same_class', 'other_class', 'vote_honest', 'vote_malicious')})


@table('S31_participation', ['participation.jsonl'])
def _():
    d = read('participation')
    long = d.training.map(lambda t: t.get('rounds') == 60)
    print('half of the devices, 60 rounds, all classes:', d[long].groupby('method')['all'].mean().round(1).to_dict())
    return ordered(means(d[~long], 'method', 'attack'))


@table('averages_per_round', ['averages.jsonl'])
def _():
    d = read('averages')
    d['averages'] = [t['averages'] for t in d.training]
    return d.groupby(['dataset', 'averages'])[BOTH].mean().groupby('averages').mean()


@table('thresholds_of_rules', MAIN + ['thresholds.jsonl'])
def _():
    d = read('thresholds')
    chosen = d[(d.network >= 80) & (d.situation == 'malicious')].groupby('method')[BOTH].mean()
    q = pd.concat([d[d.network < 8], D[D.method.isin(['RECOUNT', 'device:LASA', 'device:AlignIns'])]])
    print('main comparison with the best thresholds:', q[q.situation == 'malicious'].groupby(['dataset', 'method'])[BOTH].mean().groupby('method').mean().round(1).to_dict('index'))
    return chosen


@table('S01_checks', ['checks.json'])
def _():
    c = json.load(open(RESULTS / 'checks.json'))
    A = {d: [np.concatenate([q[k] for q in c['approval'] if q['dataset'] == d]) for k in ('cosine', 'change')] for d in DATASETS}
    x, y = (np.concatenate([A[d][i] for d in DATASETS]) for i in (0, 1))
    agree, r = np.sign(x) == -np.sign(y), [np.corrcoef(*A[d])[0, 1] for d in DATASETS]
    w = pd.DataFrame(c['weights']).groupby('attack').mean()
    m, found = w.loc[ESTABLISHED], [q['excluded'] for q in c['rogue']]
    rows = {'largest relative difference of the parameters, RECOUNT': max(q['RECOUNT'][0] for q in c['independence']),
            'different predictions, RECOUNT, largest (%)': 100 * max(q['RECOUNT'][1] for q in c['independence']),
            'different predictions, median rule, smallest (%)': 100 * min(q['Median'][1] for q in c['independence']),
            'different predictions, median rule, largest (%)': 100 * max(q['Median'][1] for q in c['independence']),
            'pairs of devices': len(x), 'pairs in which the loss increases (%)': 100 * (y > 0).mean(), 'negative approval if and only if the loss increases (%)': 100 * agree.mean(),
            'same, approvals above 0.1 in absolute value (%)': 100 * agree[np.abs(x) > .1].mean(), 'correlation, smallest': max(r), 'correlation, largest': min(r),
            'rogue gateways found in the first round': sum(any(g == q['rogue'] and t == 0 for t, g in q['excluded']) for q in c['rogue']), 'honest gateways excluded': sum(len(q) for q in found) - len(found),
            'mean weight without malicious devices': w.honest['none'], 'mean weight, smallest': m.honest.min(), 'mean weight, largest': m.honest.max(), 'mean weight of holders, smallest': m.holders.min(), 'mean weight of holders, largest': m.holders.max(),
            'condition satisfied without malicious devices (%)': 100 * w.condition['none'], 'condition satisfied, smallest (%)': 100 * m.condition.min(), 'condition satisfied, largest (%)': 100 * m.condition.max()}
    return pd.DataFrame({'value': rows}).map(lambda v: float(f'{v:.6g}'))


# ------------------------------------------------------------------ single values of the text
def lead(n, first, second, v, situation='combined'):
    """Difference of two methods for each network."""
    w = n[n.situation == situation].set_index(['dataset', 'network', 'method'])[v].unstack()
    return (w[first] - w[second]).dropna()


@text(MAIN)
def main_comparison():
    r = NETWORKS[NETWORKS.method.isin(ROBUST)].groupby(['dataset', 'network', 'situation']).targeted.mean().unstack()
    m = MEAN['targeted'].loc[ROBUST].mean()
    yield 'VI-A', 'targeted class, 11 robust rules, honest assignment', m.malicious
    yield 'VI-A', 'targeted class, 11 robust rules, attacked assignment', m.combined
    yield 'VI-A', 'networks in which the attacked assignment reduces this mean', (r.malicious > r.combined).sum()
    yield 'VI-A', 'loss without malicious devices', m.none - m.assignment
    d = D[D.method.isin(ROBUST) & (D.attack == 'min_max')]
    classes = d.recall.map(len)
    d = d.assign(others=(d['all'] * classes - d.targeted) / (classes - 1))
    q = d.groupby(['dataset', 'situation'])[BOTH + ['others']].mean().groupby('situation').mean()
    for v in ('targeted', 'others', 'all'):
        yield 'S-V-A', f'change of the recall by the assignment, colluding devices, {v}', q[v].combined - q[v].malicious
    for v in BOTH:
        for ds, x in lead(NETWORKS, 'RECOUNT', 'sketch:FLAME', v).groupby('dataset').mean().items():
            yield 'S-V-B', f'RECOUNT minus sketch:FLAME, main comparison, {ds}, {v}', x


@text(['one_average.jsonl'])
def one_average():
    n = per_network(read('one_average'))
    m = n[n.method.isin(ROBUST)].groupby(['dataset', 'situation']).targeted.mean().groupby('situation').mean()
    yield 'S-V-A', 'targeted class with one average per round, 11 robust rules, honest assignment', m.malicious
    yield 'S-V-A', 'targeted class with one average per round, 11 robust rules, attacked assignment', m.combined
    if (RESULTS / 'main.jsonl').exists():
        own = NETWORKS[(NETWORKS.method == 'RECOUNT') & (NETWORKS.situation == 'combined')].set_index(['dataset', 'network'])['all']
        w = n[n.situation == 'combined'].set_index(['dataset', 'network', 'method'])['all'].unstack()
        yield 'S-V-A', 'networks in which RECOUNT is ahead of each rule with one average, all classes', (w.max(axis=1) < own).sum()


@text(['rare_classes.jsonl'])
def rare_classes():
    d = read('rare_classes')
    n = d[d.attack != 'none'].groupby(['dataset', 'network', 'method'])[BOTH].mean().reset_index().assign(situation='combined')
    x = lead(n, 'RECOUNT', 'sketch:FLAME', 'targeted')
    low, high = bootstrap(x.values, x.index.get_level_values(1))
    yield from (('S-V-B', f'RECOUNT minus sketch:FLAME, rare class, {k}', v) for k, v in (('each network with equal weight', x.mean()), ('interval, low', low), ('interval, high', high),
                ('each data set with equal weight', x.groupby('dataset').mean().mean()), *x.groupby('dataset').mean().items()))
    yield 'S-V-B', 'networks with a rare class', len(x)


@text(['new_networks.jsonl'])
def new_networks():
    n = per_network(expand(read('new_networks')))
    for m in ('device:AlignIns', 'device:FLAME', 'device:LASA', 'sketch:FLAME'):
        x = lead(n, 'RECOUNT', m, 'all').groupby('dataset').mean()
        yield 'S-V-C', f'smallest lead over {m} in a data set, all classes', x.min()


@text(MAIN + ['new_networks.jsonl'])
def both_comparisons():
    n = pd.concat([NETWORKS, per_network(expand(read('new_networks')))])
    n = n[n.dataset.isin(['indoor', 'gas', 'activity'])]
    for m in ('sketch:FLAME', 'device:AlignIns', 'device:FLAME', 'device:LASA'):
        x = lead(n, 'RECOUNT', m, 'all')
        low, high = bootstrap(x.values, x.index.get_level_values(1))
        yield from (('S-VII-E', f'lead over {m} in both comparisons, data sets without a choice of settings, all classes, {k}', v) for k, v in (('mean', x.mean()), ('low', low), ('high', high)))


@text(['new_networks.jsonl', 'earlier_form.jsonl'])
def earlier_form():
    a, b = (per_network(expand(d[d.method == 'RECOUNT'])).groupby('situation')[BOTH].mean() for d in (read('new_networks'), read('earlier_form')))
    for s, v in ((s, v) for s in ('none', 'combined') for v in BOTH):
        yield 'S-VII-E', f'change by the two added parts, new networks, {s}, {v}', a[v][s] - b[v][s]


@text(['guessed_update.jsonl'])
def guessed_update():
    d = read('guessed_update').groupby(['method', 'attack']).targeted.mean()
    for m in WITH_CLEAN_DATA:
        yield 'S-IV-B', f'most harmful guess for {m}: {d[m].idxmin()}', d[m].min()


if VALUES:
    pd.DataFrame(VALUES, columns=['section', 'quantity', 'value']).round(2).to_csv(RESULTS / 'tables' / 'values_in_text.csv', index=False)
    written.append('values_in_text')
if (RESULTS / 'examples.json').exists():
    e = json.load(open(RESULTS / 'examples.json'))
    FIGURES['attack'] = e['attack']
    FIGURES.setdefault('inside', {}).update(examples=e['matrices'], scatter=e['scatter'])
json.dump(FIGURES, open(RESULTS / 'figure_data.json', 'w'))
print('written:', ', '.join(written) or 'nothing')
for name, missing in skipped:
    print(f'skipped {name}: {", ".join(missing)} missing')
