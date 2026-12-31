"""Aggregation rules used for comparison, written from their publications.

Each rule maps a matrix U with one model change per row to a single change. The rules are applied to gateway models and to the updates
of all devices ('device:'). n: weights of the rows. f: assumed number of malicious rows. S: state that a rule keeps between rounds.
sketch_weights() contains the rules that need only norms, distances, or angles and returns one weight per device ('sketch:')."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import HDBSCAN, MeanShift, estimate_bandwidth


# ------------------------------------------------------------------ building blocks
def cosine(U):
    Z = U / (torch.norm(U, dim=1, keepdim=True) + 1e-12)
    return Z @ Z.T


def gram_cosine(G):
    """Cosines from a matrix of inner products."""
    d = G.diagonal().clamp(min=1e-20).sqrt()
    return G / d[:, None] / d[None]


def median(U):
    s, n = U.sort(0).values, len(U)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def trimmed(U, f):
    f = min(f, (len(U) - 1) // 2)
    return U.sort(0).values[f:len(U) - f].mean(0)


def krum_scores(U, f):
    D = torch.cdist(U, U) ** 2
    return D.sort(1).values[:, 1:max(2, len(U) - f - 1)].sum(1)


def geometric_median(U, iterations=20):
    """Smoothed Weiszfeld algorithm."""
    z = median(U)
    for _ in range(iterations):
        w = 1 / (torch.norm(U - z, dim=1) + 1e-6)
        z = w / w.sum() @ U
    return z


def bounded(U, norms, limit):
    """Rows of U, scaled down to the given length."""
    return U * torch.clamp(limit / (norms + 1e-12), max=1)[:, None]


def main_cluster(U):
    """Rows in the largest density cluster of the cosine distances (FLAME)."""
    C = (1 - cosine(U)).clamp(min=0).double().numpy()
    label = HDBSCAN(min_cluster_size=len(U) // 2 + 1, min_samples=1, metric='precomputed', allow_single_cluster=True, copy=True).fit(C).labels_
    return torch.tensor(label == np.bincount(label[label >= 0]).argmax()) if (label >= 0).any() else torch.ones(len(U), dtype=torch.bool)


def foolsgold_weights(C):
    """Weights of FoolsGold from the cosines of the accumulated updates."""
    C = C - torch.eye(len(C))
    m = C.max(1).values + 1e-5
    C = C * torch.where(m[:, None] < m[None], m[:, None] / m[None], torch.ones_like(C))
    w = (1 - C.max(1).values).clamp(0, 1)
    w = w / w.max().clamp(min=1e-9)
    w = torch.where(w == 1, torch.tensor(.99), w)
    return (torch.log(w / (1 - w) + 1e-9) + .5).nan_to_num(0, 1, 0).clamp(0, 1)


# ------------------------------------------------------------------ rules
def fedavg(U, n, f, S):
    return (U * n[:, None]).sum(0) / n.sum()


def coordinate_median(U, n, f, S):
    return median(U)


def trimmed_mean(U, n, f, S):
    return trimmed(U, f)


def multi_krum(U, n, f, S):
    return U[krum_scores(U, f).argsort()[:len(U) - f]].mean(0)


def bulyan(U, n, f, S):
    s = U[krum_scores(U, f).argsort()[:max(4, len(U) - 2 * f)]]
    b = min(f, (len(s) - 1) // 2)
    return trimmed(s, max(1, b) if len(s) > 2 else 0)


def rfa(U, n, f, S):
    return geometric_median(U)


def centered_clipping(U, n, f, S):
    v = S.get('previous')
    v = median(U) if v is None else v
    for _ in range(3):
        d = U - v
        t = torch.norm(d, dim=1)
        v = v + bounded(d, t, t.median()).mean(0)
    S['previous'] = v
    return v


def flame(U, n, f, S):
    """The noise that FLAME adds against backdoors is omitted."""
    keep, t = main_cluster(U), torch.norm(U, dim=1)
    return bounded(U[keep], t[keep], t.median()).mean(0)


def bucketing(U, n, f, S):
    """Random pairs, combined with the geometric median."""
    p = torch.randperm(len(U), generator=S['generator'])
    return geometric_median(torch.stack([U[q].mean(0) for q in p.split(2)]))


def dnc(U, n, f, S):
    keep = torch.ones(len(U), dtype=torch.bool)
    for _ in range(3):
        s = U[:, torch.randperm(U.shape[1], generator=S['generator'])[:1000]]
        s = s - s.mean(0)
        v = torch.linalg.svd(s, full_matrices=False)[2][0]
        keep[((s @ v) ** 2).argsort(descending=True)[:f]] = False
    return U[keep].mean(0) if keep.any() else U.mean(0)


def nnm(U, n, f, S):
    """Nearest neighbor mixing, followed by a trimmed mean."""
    return trimmed(torch.stack([U[i].mean(0) for i in torch.cdist(U, U).argsort(1)[:, :len(U) - f]]), f)


def signguard(U, n, f, S):
    t = torch.norm(U, dim=1)
    m = t.median()
    ok = (t > .1 * m) & (t < 3 * m)
    X = U[:, torch.randperm(U.shape[1], generator=S['generator'])[:max(50, U.shape[1] // 10)]]
    Z = torch.stack([(X > 0).float().mean(1), (X == 0).float().mean(1), (X < 0).float().mean(1), F.cosine_similarity(U, median(U)[None])], 1).double().numpy()
    width = estimate_bandwidth(Z, quantile=.5, random_state=0)
    label = MeanShift(bandwidth=max(width, 1e-3), bin_seeding=True, cluster_all=False).fit(Z).labels_
    keep = ok & torch.tensor(label == np.bincount(label[label >= 0]).argmax())
    keep = keep if keep.any() else ok
    return bounded(U[keep], t[keep], m).mean(0)


def multi_metrics(U, n, f, S):
    """Whitened differences of three distances to the global model. The best 30 % of the rows are averaged."""
    G = S['model']
    x = torch.stack([U.abs().sum(1), torch.norm(U, dim=1), F.cosine_similarity(G + U, G[None])], 1).double()
    Z = (x[:, None] - x[None]).abs().sum(1)
    s = torch.einsum('ij,jk,ik->i', Z, torch.linalg.pinv(torch.cov(Z.T)), Z)
    return U[s.argsort()[:max(2, int(.3 * len(U)))]].mean(0)


def foolsgold(U, n, f, S):
    H = S['sum'] = S.get('sum', 0) + U
    w = foolsgold_weights(cosine(H))
    return (w[:, None] * U).sum(0) / max(float(w.sum()), 1e-6)


def deviation(x):
    """Distance from the median in units of the standard deviation."""
    return (x - x.median()).abs() / (x.std() + 1e-12)


def lasa(U, n, f, S, norm_limit=2., sign_limit=1.):
    """Sparsified updates, filtered layer by layer by their norm and by the share of positive signs."""
    t = torch.norm(U, dim=1)
    X, out = bounded(U, t, t.median()), []
    X = torch.where(X.abs() > X.abs().kthvalue(int(.3 * U.shape[1]), 1).values[:, None], X, torch.zeros(()))
    for s in S['layers']:
        A = X[:, s]
        q = .5 * (1 + torch.sign(A).sum(1) / torch.sign(A).abs().sum(1).clamp(min=1))
        keep = (deviation(torch.norm(A, dim=1)) <= norm_limit) & (deviation(q) <= sign_limit)
        out.append(A[keep].mean(0) if keep.any() else A.mean(0))
    return torch.cat(out)


def alignins(U, n, f, S, cosine_limit=1., sign_limit=1.):
    """Filter by the alignment with the global model and with the signs of the majority."""
    a = F.cosine_similarity(U, S['model'][None])
    g = torch.sign(torch.sign(U).sum(0))
    top = U.abs() > U.abs().kthvalue(int(.7 * U.shape[1]), 1).values[:, None]
    s = 1 - ((torch.sign(U) != g) & top).float().sum(1) / top.float().sum(1)
    keep = (deviation(a) <= cosine_limit) & (deviation(s) <= sign_limit)
    keep = keep if keep.any() else torch.ones(len(U), dtype=torch.bool)
    t = torch.norm(U, dim=1)
    return bounded(U[keep], t[keep], t[keep].median()).mean(0)


def fltrust(U, n, f, S):
    """Weights from the cosine with the update that the server computes from its clean examples."""
    g = S['server']
    t = torch.relu(F.cosine_similarity(U, g[None]))
    return (t[:, None] * U * (g.norm() / (torch.norm(U, dim=1) + 1e-12))[:, None]).sum(0) / t.sum().clamp(min=1e-9)


RULES = dict(FedAvg=fedavg, Median=coordinate_median, TrimmedMean=trimmed_mean, MultiKrum=multi_krum, Bulyan=bulyan, RFA=rfa, CenteredClip=centered_clipping,
             FLAME=flame, Bucketing=bucketing, DnC=dnc, NNM=nnm, SignGuard=signguard, MultiMetrics=multi_metrics, FoolsGold=foolsgold, LASA=lasa,
             AlignIns=alignins, FLTrust=fltrust)


def rule(name):
    """A rule by its name. 'LASA:a:b' and 'AlignIns:a:b' select other thresholds."""
    name, *limits = name.split(':')
    return (lambda *x: RULES[name](*x, *map(float, limits))) if limits else RULES[name]


def sketch_weights(name, s, f, S):
    """Weights that a known rule assigns to the devices with the sketches s."""
    K, t = len(s), torch.norm(s, dim=1)
    if name == 'MultiKrum':
        w = torch.zeros(K)
        w[krum_scores(s, f).argsort()[:K - f]] = 1
        return w
    if name == 'FLAME':
        return main_cluster(s).float() * torch.clamp(t.median() / (t + 1e-12), max=1)
    if name == 'RFA':
        w = torch.ones(K) / K
        z = w @ s
        for _ in range(20):
            w = 1 / (torch.norm(s - z, dim=1) + 1e-6)
            w = w / w.sum()
            z = w @ s
        return w
    if name == 'FoolsGold':
        H = S['products'] = S.get('products', torch.zeros(K, K)) + s @ s.T
        return foolsgold_weights(gram_cosine(H))
    raise ValueError(name)


# ------------------------------------------------------------------ averages of the published hierarchical defenses inside a gateway
def shfl_gateway(models, changes, server_model):
    """Mean without the quarter of the devices whose models are farthest from the global model."""
    distance = torch.norm(models - server_model, dim=1)
    return changes[distance.argsort()[:len(changes) - int(round(.25 * len(changes)))]].mean(0)


def rhfl_gateway(models, changes, previous):
    """Mean of the devices whose models have a cosine above 0.5 with the previous model of the gateway."""
    keep = F.cosine_similarity(models, previous[None]) > .5
    return changes[keep].mean(0) if keep.any() else 0


def shfl_weights(V, n, lower=.1, tau=10.):
    """Weights of the gateway models from the concave program of SHFL."""
    M, b = len(V), torch.norm(V, dim=1)
    x = (n / n.min() * b.max() / b).double()
    active = torch.ones(M, dtype=torch.bool)
    for _ in range(M):
        w = torch.full((M,), lower).double()
        w[active] = x[active] / x[active].sum() * (tau - lower * int((~active).sum()) + int(active.sum())) - 1
        new = active & (w > lower)
        if bool((new == active).all()):
            break
        active = new
    return (w / w.sum()).float()
