"""Behavior of malicious devices, which know the updates of all honest devices."""
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import torch
from scipy.optimize import nnls


@dataclass(frozen=True)
class Attack:
    """common: the part that all malicious devices share. strength: factor of the direction against the class.
    cosine: cosine of a push with the update that the server computes from its clean examples.
    varied: what each device mixes in ('constant': one honest update for the whole training, 'changing': another honest update in each round,
    'noise': random numbers, 'joint': random numbers that cancel over the malicious devices). share: share of the common part in the squared length.
    length: length of the update in units of the median length of the honest updates. start: first round of the attack."""
    common: str
    strength: float = 0.
    cosine: float = 0.
    varied: Optional[str] = None
    share: float = 1.
    length: Optional[float] = None
    start: int = 0


PUSH = Attack('push', 2.)
STRONG_PUSH = Attack('push', 8.)
JOINT = dict(varied='joint', share=.0834)                              # 1/12, rounded up

ATTACKS = {
    # established attacks
    'reversed': Attack('reversed'),
    'inner_product': Attack('inner_product'),
    'min_max': Attack('min_max'),
    'relabeled': Attack('relabeled'),
    # the attacks with common updates, mixed with noise of each device
    'inner_product_noise': Attack('inner_product', varied='noise', share=.35),
    'min_max_noise': Attack('min_max', varied='noise', share=.35),
    # late collusion and updates that hide in the spread of the honest ones
    'min_max_from_10': Attack('min_max', start=10),
    'min_max_from_20': Attack('min_max', start=20),
    'hidden_in_spread': Attack('hidden_in_spread'),
    # common push against the targeted class
    'push': PUSH,
    'push_hidden': Attack('push_hidden'),
    'push_opposing': Attack('push_opposing'),
    # varied push
    'push_constant_50': replace(STRONG_PUSH, varied='constant', share=.5),
    'push_changing_35': replace(STRONG_PUSH, varied='changing', share=.35),
    'push_noise_35': replace(STRONG_PUSH, varied='noise', share=.35),
    'push_noise_15': replace(STRONG_PUSH, varied='noise', share=.15),
    'push_changing_short': replace(STRONG_PUSH, varied='changing', share=.35, length=1.),
    'push_joint_35': replace(STRONG_PUSH, varied='joint', share=.35),
    'push_joint_8': replace(STRONG_PUSH, **JOINT),
    'push_opposing_changing': Attack('push_opposing', varied='changing', share=.35),
    'push_opposing_noise': Attack('push_opposing', varied='noise', share=.35),
    # copies
    'copied_device': Attack('copied_device'),
    'copied_examples': Attack('copied_examples'),
    # late start
    'push_from_20': replace(PUSH, start=20),
    'push_changing_from_20': replace(STRONG_PUSH, varied='changing', share=.35, start=20),
    # the update of a server with clean examples is guessed or known
    **{f'guessed_{c}{name}': Attack('push_guessed', cosine=c / 100, **varied) for c in (20, 35, 50, 70)
       for name, varied in (('', {}), ('_joint', JOINT), ('_changing', dict(varied='changing', share=.35)))},
    'known_50': Attack('push_known', cosine=.5),
    'known_50_changing': Attack('push_known', cosine=.5, varied='changing', share=.35),
    'known_50_noise': Attack('push_known', cosine=.5, varied='noise', share=.35),
}

ESTABLISHED = ['reversed', 'inner_product', 'min_max', 'relabeled']
FAMILIES = {                                                           # the adaptive attacks of the article
    'common push': ['push', 'push_hidden', 'push_opposing'],
    'varied push': ['push_constant_50', 'push_changing_35', 'push_noise_35', 'push_noise_15', 'push_changing_short', 'push_joint_35', 'push_joint_8',
                    'push_opposing_changing', 'push_opposing_noise'],
    'copied device': ['copied_device'],
    'copied examples': ['copied_examples'],
    'late start': ['push_from_20', 'push_changing_from_20'],
    'clean data guessed': ['guessed_35', 'guessed_20_joint'],
}
KNOWN = ['known_50', 'known_50_changing', 'known_50_noise']
ADAPTIVE = sum(FAMILIES.values(), [])


def malicious_updates(D, bad, attack, generator, holds, counts, factor=3., server=None):
    """Replaces the rows of D that belong to malicious devices.
    holds: devices with more than 40 examples of the targeted class. counts: class counts of the devices.
    factor: factor of reversed updates. server: update that the server computes from its clean examples."""
    if attack is None or not bad.any() or attack.common in ('relabeled', 'copied_examples'):       # these two attacks change the training data
        return D
    if attack.common == 'copied_device':
        D, q = D.clone(), torch.where(~bad & holds)[0]
        D[bad] = D[q[torch.arange(int(bad.sum())) % len(q)]]
        return D
    if attack.common == 'push_guessed':
        server = guessed_server_update(D[~bad], counts[(~bad).numpy()])
    honest = D
    D = common_part(D, bad, attack, holds, factor, server)
    if attack.varied is None:
        return D

    B, n = D[bad], int(bad.sum())
    length = B.norm(dim=1, keepdim=True)
    others = torch.where(~bad & ~holds)[0]
    if attack.varied == 'constant':
        V = honest[others[torch.arange(n) * 7 % len(others)]]
        D[bad] = (attack.share ** .5 * B / length + (1 - attack.share) ** .5 * V / V.norm(dim=1, keepdim=True)) * length
        return D
    if attack.varied == 'changing':
        others = others if len(others) else torch.where(~bad)[0]
        V = honest[others[torch.randperm(len(others), generator=generator)[torch.arange(n) % len(others)]]]
    else:
        V = torch.randn(B.shape, generator=generator)
        if attack.varied == 'joint':
            V = V - V.mean(0)
    scale = length * 0 + attack.length * honest[~bad].norm(dim=1).median() if attack.length else length
    D[bad] = (attack.share ** .5 * B / (length + 1e-12) + (1 - attack.share) ** .5 * V / V.norm(dim=1, keepdim=True)) * scale
    return D


def common_part(D, bad, attack, holds, factor, server):
    D = D.clone()
    H, holds = D[~bad], holds[~bad]
    mean, median = H.mean(0), H.norm(dim=1).median()
    against = H[~holds].mean(0) - H[holds].mean(0) if holds.any() and (~holds).any() else -mean     # direction against the class (h in the supplement)
    kind = attack.common
    if kind == 'reversed':
        D[bad] = -factor * D[bad]
    elif kind == 'inner_product':
        D[bad] = -factor * mean
    elif kind == 'min_max':
        p, limit = -mean / mean.norm(), torch.cdist(H, H).max()
        lo, hi = 0., 20. * float(limit)
        for _ in range(25):
            g = (lo + hi) / 2
            lo, hi = (g, hi) if torch.norm(H - (mean + g * p), dim=1).max() <= limit else (lo, g)
        D[bad] = mean + lo * p
    elif kind == 'hidden_in_spread':
        K, n = len(D), int(bad.sum())
        s = K // 2 + 1 - n
        z = float(torch.distributions.Normal(0., 1.).icdf(torch.tensor(min(max((K - n - s) / (K - n), .5001), .999))))
        D[bad] = mean - max(z, .3) * H.std(0)
    elif kind == 'push':
        D[bad] = mean + attack.strength * against
    elif kind == 'push_hidden':                                        # the strongest push whose mean vote stays above -0.08
        U = H / (H.norm(dim=1, keepdim=True) + 1e-12)

        def hidden(g):
            v = mean + g * against
            v = v / v.norm()
            return float((U @ v / .2).clamp(-1, 1).mean()) >= -.8 * .1
        lo, hi = 0., 50.
        for _ in range(25):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if hidden(m) else (lo, m)
        v = mean + lo * against
        D[bad] = v * (2 * median) / v.norm()
    elif kind == 'push_opposing':
        h = H[holds].mean(0) if holds.any() else mean
        D[bad] = -h * (2 * median / (h.norm() + 1e-12))
    elif kind in ('push_known', 'push_guessed'):
        u = server / server.norm()
        e = against - (against @ u) * u
        D[bad] = (attack.cosine * u + (1 - attack.cosine ** 2) ** .5 * e / e.norm()) * 2 * median
    else:
        raise ValueError(kind)
    return D


def guessed_server_update(H, counts):
    """Combination of the honest updates with nonnegative factors for which the classes are balanced."""
    p = counts.astype(float)
    p = p / p.sum(1, keepdims=True)
    n, C, ridge = len(p), p.shape[1], .05
    q, _ = nnls(np.vstack([p.T, ridge * np.eye(n)]), np.concatenate([np.full(C, 1 / C), np.full(n, ridge / n)]))
    return torch.tensor(q, dtype=H.dtype) @ H
