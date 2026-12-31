"""Networks: positions and links of devices and gateways, data on the devices, and assignments of devices to gateways."""
import numpy as np
import torch
from scipy.stats import gamma, norm

from .config import DATA


def load(name):
    """Training examples and labels, test examples and labels of a data set."""
    Z = np.load(DATA / f'{name}.npz')
    return tuple(torch.tensor(np.ascontiguousarray(Z[k])) for k in ('Xtr', 'ytr', 'Xte', 'yte'))


# ------------------------------------------------------------------ positions and links
def simulated_links(devices, gateways, reach, r):
    """Gateways spread by Lloyd's algorithm in the unit square (side length 1 km), uniformly distributed devices,
    and a path loss model with shadowing. Each device reaches its strongest gateways."""
    g = r.uniform(0, 1, (gateways, 2))
    for _ in range(50):
        p = r.uniform(0, 1, (2000, 2))
        a = ((p[:, None] - g[None]) ** 2).sum(-1).argmin(1)
        g = np.array([p[a == m].mean(0) if (a == m).any() else g[m] for m in range(gateways)])
    pos = r.uniform(0, 1, (devices, 2))
    d = np.sqrt(((pos[:, None] - g[None]) ** 2).sum(-1)) + 1e-3
    q = -40 - 35 * np.log10(d * 1000 / 40) + r.normal(0, 3, (devices, gateways))         # link strength in dBm
    return pos, g, q, np.argsort(np.argsort(-q, 1), 1) < reach


def measured_links(city, devices, r):
    """A random selection of places or devices of a city with the gateways that received their messages."""
    Z = np.load(DATA / f'{city}.npz')
    i = r.choice(len(Z['q']), devices, replace=False)
    q = Z['q'][i].astype(float)
    ok = np.isfinite(q)
    return Z['pos'][i].astype(float), Z['es'].astype(float), np.where(ok, q, -200.), ok


# ------------------------------------------------------------------ data on the devices
def class_mixes(pos, classes, alpha, rho, r, length=.25):
    """Class mix of each device: Dirichlet distribution with parameter alpha, correlated between neighbors with the coefficient rho."""
    K = len(pos)
    s = (pos - pos.min(0)) / np.ptp(pos, 0).max()
    G = np.exp(-((s[:, None] - s[None]) ** 2).sum(-1) / (2 * length ** 2)) + 1e-6 * np.eye(K)
    z = np.sqrt(rho) * np.linalg.cholesky(G) @ r.normal(size=(K, classes)) + np.sqrt(1 - rho) * r.normal(size=(K, classes))
    u = np.clip(norm.cdf(z), 1e-9, 1 - 1e-9)
    g = gamma.ppf(u, alpha) + 1e-12
    return g / g.sum(1, keepdims=True)


def build(labels, classes, seed, devices=60, gateways=8, reach=3, alpha=.1, rho=.3, examples=400, city=None):
    """One network. Returns a dictionary with the links (q: strength, ok: within reach), the indices of the examples of each device (idx),
    the class counts (cnt), the capacity limits (cap), and the honest assignment."""
    r = np.random.default_rng([seed, 7])
    y = labels.numpy()
    pos, g, q, ok = simulated_links(devices, gateways, reach, r) if city is None else measured_links(city, devices, r)
    M = q.shape[1]
    cap = max(2, int(np.floor(.65 * devices / M))), int(np.ceil(1.45 * devices / M))
    P = class_mixes(pos, classes, alpha, rho, r)
    pools = [r.permutation(np.where(y == c)[0]).tolist() for c in range(classes)]
    idx = []
    for k in range(devices):
        count = np.bincount(r.choice(classes, examples, p=P[k]), minlength=classes)
        own = []
        for c in range(classes):
            for _ in range(count[c]):
                if not pools[c]:                                       # all examples of the class are used up
                    pools[c] = r.permutation(np.where(y == c)[0]).tolist()
                own.append(pools[c].pop())
        idx.append(own)
    idx = torch.tensor(np.array(idx))
    w = dict(pos=pos, gateway=g, q=q, ok=ok, idx=idx, cnt=np.stack([np.bincount(y[i], minlength=classes) for i in idx.numpy()]), cap=cap, K=devices, M=M, C=classes)
    w['honest'] = honest_assignment(w, r)
    return w


def scenario(data, seed, share=.2, **options):
    """A network with its targeted class, the malicious devices, and the clean examples of the server."""
    y = data[1]
    classes = int(y.max()) + 1
    w = build(y, classes, seed, **options)
    r = np.random.default_rng([seed, 23])
    target = int(r.choice(np.where((w['cnt'] > 40).sum(0) >= 5)[0]))
    bad = np.zeros(w['K'], bool)
    bad[r.permutation(w['K'])[:int(round(share * w['K']))]] = True
    return w, target, bad, clean_examples(y, classes, seed, 100)


def clean_examples(labels, classes, seed, number, replace=True):
    """Indices of the clean examples of the server: the same number for each class, drawn from the training data without regard to the devices."""
    g, y, idx = np.random.default_rng([seed, 29]), labels.numpy(), []
    for c in range(classes):
        i, n = np.where(y == c)[0], max(1, number // classes)
        idx.append(g.choice(i, n) if replace else g.choice(i, min(len(i), n), replace=False))
    return torch.tensor(np.concatenate(idx))


# ------------------------------------------------------------------ assignments
def honest_assignment(w, r):
    """Strongest gateway for each device, followed by the changes with the smallest loss of link strength until the capacity limits hold."""
    q, ok, (lo, hi), K, M = np.where(w['ok'], w['q'], -np.inf), w['ok'], w['cap'], w['K'], w['M']
    a = q.argmax(1)
    for _ in range(4000):
        n = np.bincount(a, minlength=M)
        if n.max() > hi:
            m, best = n.argmax(), None
            for k in np.where(a == m)[0]:
                for o in np.where(ok[k] & (n < hi))[0]:
                    c = q[k, m] - q[k, o]
                    if best is None or c < best[0]:
                        best = c, k, o
            if best is None:                                           # no direct change: random exchange
                k = r.choice(np.where(a == m)[0])
                a[k] = r.choice(np.where(ok[k])[0])
                continue
            a[best[1]] = best[2]
        elif n.min() < lo:
            m = n.argmin()
            c = [(q[k, a[k]] - q[k, m], k) for k in np.where(ok[:, m])[0] if n[a[k]] > lo]
            if not c:
                a[r.choice(np.where(ok[:, m] & (a != m))[0])] = m
                continue
            a[min(c)[1]] = m
        else:
            break
    n = np.bincount(a, minlength=M)
    assert n.min() >= lo and n.max() <= hi and ok[np.arange(K), a].all(), (n, lo, hi)
    return a


def walk(w, a, steps, r, beta=0., score=None, keep=None):
    """Moves single devices and exchanges pairs of devices within reach and capacity.
    Without a score, a reversible Markov chain with the stationary law exp(beta * total link strength); keep returns the assignments after the given steps.
    With a score, simulated annealing toward its maximum; returns the best assignment."""
    ok, q, (lo, hi), K, M = w['ok'], w['q'], w['cap'], w['K'], w['M']
    a, n = a.copy(), np.bincount(a, minlength=M)
    s = None if score is None else score(a)
    best, kept = None if score is None else (s, a.copy()), []
    R, I, G = r.random((steps, 3)), r.integers(0, K, (steps, 2)), r.integers(0, M, steps)
    for i in range(steps):
        k, l = I[i]
        temperature = .05 * (1 - i / steps) + 1e-4
        if R[i, 0] < .5:                                               # move device k to a random gateway
            m, o = G[i], a[k]
            if m != o and ok[k, m] and n[o] > lo and n[m] < hi and (score is not None or R[i, 1] < np.exp(min(0., beta * (q[k, m] - q[k, o])))):
                a[k] = m
                if score is not None:
                    t = score(a)
                    if t > s or R[i, 2] < np.exp((t - s) / temperature):
                        s = t
                    else:
                        a[k] = o
                        m = o
                if m != o:
                    n[o] -= 1
                    n[m] += 1
        else:                                                          # exchange the gateways of devices k and l
            m, o = a[l], a[k]
            if m != o and ok[k, m] and ok[l, o] and (score is not None or R[i, 1] < np.exp(min(0., beta * (q[k, m] + q[l, o] - q[k, o] - q[l, m])))):
                a[k], a[l] = m, o
                if score is not None:
                    t = score(a)
                    if t > s or R[i, 2] < np.exp((t - s) / temperature):
                        s = t
                    else:
                        a[k], a[l] = o, m
        if score is not None and s > best[0]:
            best = s, a.copy()
        if keep and (i + 1) in keep:
            kept.append(a.copy())
    return (kept if keep else a) if score is None else best[1]


def random_assignments(w, number, seed, beta=0., burn=1500, thin=120):
    """Random feasible assignments from the Markov chain."""
    r = np.random.default_rng([seed, 11])
    return np.array(walk(w, w['honest'], burn + thin * (number - 1) + 1, r, beta, keep={burn + thin * i for i in range(number)}))


def shares(w, target, bad, known):
    """Share of the targeted class on each honest device, and share of all malicious devices, as the attacker sees them."""
    v = (w['cnt'] if known is None else known)[:, target].astype(float).copy()
    if bad is not None:
        v[bad] = 0
    return v / max(v.sum(), 1e-9), None if bad is None else bad.astype(float) / max(bad.sum(), 1)


def attacked_assignment(w, target, bad=None, known=None, moves=None, packed='class', pack=True, spread=True, own=False):
    """Assignment that maximizes the objective S of the attacker by simulated annealing (6000 steps).
    bad: malicious devices. known: class counts as the attacker sees them. moves: largest number of moved devices.
    packed: 'class' or 'malicious' (exchanged roles). pack, spread: operations that are used. own: only malicious devices choose their gateways."""
    M, h = w['M'], w['honest']
    v, z = shares(w, target, bad, known)

    def score(a):
        if packed == 'malicious':
            m = np.sort(np.bincount(a, weights=z, minlength=M))[::-1]
            return 1.3 * m[0] + m[1] - (np.bincount(a, weights=v, minlength=M) ** 2).sum()
        if own and (a[~bad] != h[~bad]).any():
            return -99. - (a[~bad] != h[~bad]).sum()
        m = np.sort(np.bincount(a, weights=v, minlength=M))[::-1]
        s = 1.3 * m[0] + m[1] - m[M // 2 - 1:].sum() if pack else 0.
        if z is not None and spread:
            s -= (np.bincount(a, weights=z, minlength=M) ** 2).sum()
        if moves is not None:
            s -= 5. * max(0, int((a != h).sum()) - moves)
        return s

    r = np.random.default_rng([0, 13])
    return undo_moves(w, walk(w, h, 6000, r, score=score), score, r)


def undo_moves(w, a, score, r):
    """Returns moved devices to their honest gateways, individually and in pairs, as long as the objective does not decrease."""
    h, (lo, hi), M = w['honest'], w['cap'], w['M']
    a, s, again = a.copy(), score(a), True

    def attempt(devices):
        nonlocal a, s, again
        b = a.copy()
        b[devices] = h[devices]
        n = np.bincount(b, minlength=M)
        if n.min() >= lo and n.max() <= hi and score(b) >= s - 1e-9:
            a, s, again = b, max(s, score(b)), True

    while again:
        again = False
        for k in r.permutation(np.where(a != h)[0]):
            attempt([k])
        D = r.permutation(np.where(a != h)[0])
        for i, k in enumerate(D):
            for l in D[i + 1:]:
                if a[k] != h[k] and a[l] != h[l]:
                    attempt([k, l])
    return a


def disturbed_links(w, target, links, bad=None, known=None):
    """The attacker disturbs the strongest link of up to the given number of devices. Each of them uses its next best gateway with free capacity.
    The devices are chosen one after another such that S increases most."""
    M, h, (lo, hi) = w['M'], w['honest'], w['cap']
    v, z = shares(w, target, bad, known)
    a, Q = h.copy(), np.where(w['ok'], w['q'], -np.inf)

    def score(a):
        m = np.sort(np.bincount(a, weights=v, minlength=M))[::-1]
        s = 1.3 * m[0] + m[1] - m[M // 2 - 1:].sum()
        return s - (np.bincount(a, weights=z, minlength=M) ** 2).sum() if z is not None else s

    for _ in range(links):
        best, n = (score(a), None), np.bincount(a, minlength=M)
        for i in np.where(a == h)[0]:
            q = Q[i].copy()
            q[h[i]] = -np.inf
            free = [o for o in np.argsort(-q) if np.isfinite(q[o]) and n[o] < hi]
            if not free or n[h[i]] <= lo:
                continue
            t = a.copy()
            t[i] = free[0]
            s = score(t)
            if s > best[0] + 1e-9:
                best = s, t
        if best[1] is None:
            break
        a = best[1]
    return a


def without_devices(w, gone):
    """The same network after some devices have been silenced, and the indices of the remaining devices."""
    k = np.setdiff1d(np.arange(w['K']), gone)
    z = {**w, **{n: w[n][k] for n in ('pos', 'q', 'ok', 'cnt', 'honest')}, 'idx': w['idx'][torch.as_tensor(k)], 'K': len(k), 'cap': (0, w['cap'][1])}
    return z, k
