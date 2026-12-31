"""Test that asks whether an assignment separates devices with different updates more strongly than other feasible assignments of the same link quality."""
import numpy as np
import torch
from scipy.optimize import minimize_scalar

from . import networks as N
from .models import MLP


def early_products(data, w, seed, rounds=3, sketch=128):
    """Accumulated inner products of the sketches in the first rounds."""
    X, Y = data[:2]
    K, H, S = w['K'], 10, 0
    net = MLP(X.shape[1], 64, w['C'])
    model, g = net.init(torch.Generator().manual_seed(1000 + seed)), torch.Generator().manual_seed(77 + seed)
    for r in range(rounds):
        b = torch.randint(0, w['idx'].shape[1], (H, K, 32), generator=torch.Generator().manual_seed(10 ** 6 * (seed + 1) + r))
        U = net.steps(model.repeat(K, 1), X, Y, torch.gather(w['idx'][None].expand(H, -1, -1), 2, b), .15) - model
        s = U @ (torch.randn(net.size, sketch, generator=g) / sketch ** .5)
        s = s / torch.norm(U, dim=1).median()
        S, model = S + s @ s.T, model + U.mean(0)
    return S.double().numpy()


class Separation:
    """Largest share of the variance of the devices that lies between the gateways, in the eight directions in which the devices vary most."""

    def __init__(self, products, gateways, directions=8):
        J = np.eye(len(products)) - 1 / len(products)
        self.Z, self.M = np.linalg.eigh(J @ products @ J)[1][:, -directions:], gateways

    def __call__(self, a):
        T = np.zeros((self.M, self.Z.shape[1]))
        np.add.at(T, a, self.Z)
        T = T / np.sqrt(np.maximum(np.bincount(a, minlength=self.M), 1))[:, None]
        return float(np.linalg.eigvalsh(T.T @ T if T.shape[1] < self.M else T @ T.T)[-1])


def link_preference(w, a):
    """Preference beta of the planner for strong links, estimated from the actual assignment."""
    q = np.where(w['ok'], w['q'], -np.inf)
    q = q - q.max(1, keepdims=True)
    own = q[np.arange(len(a)), a]

    def loss(b):
        return -(b * own - np.log(np.where(w['ok'], np.exp(b * np.where(w['ok'], q, 0)), 0).sum(1))).sum()
    return float(minimize_scalar(loss, bounds=(0, 2.), method='bounded').x)


def p_value(w, a, statistic, seed, references=199, steps=400):
    """Construction of Besag and Clifford: a walk from the actual assignment to an intermediate one and from there independent walks to the references."""
    r, beta = np.random.default_rng([seed, 17]), link_preference(w, a)
    middle = N.walk(w, a, steps, r, beta)
    T = np.array([statistic(N.walk(w, middle, steps, r, beta)) for _ in range(references)])
    return (1 + (T >= statistic(a)).sum()) / (references + 1)
