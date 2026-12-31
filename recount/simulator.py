"""Training of one global model in a hierarchy of devices, gateways, and a server.

The symbols in the comments (A, psi, b, M, w, v, T, Q) are those of the article."""
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from . import rules as R
from .attacks import ATTACKS, malicious_updates
from .models import CNN, MLP


@dataclass(frozen=True)
class Training:
    rounds: int = 30
    averages: int = 2                  # averages per round in the gateways for rules that combine gateway models
    steps: int = 5                     # local steps between two averages; the other methods perform averages * steps local steps
    rate: float = .15                  # initial learning rate
    batch: int = 32
    hidden: int = 64                   # hidden units
    momentum: float = .85              # factor a of the last global step
    participation: float = 1.          # share of the devices that are present in a round
    convolutional: bool = False


@dataclass(frozen=True)
class Judge:
    """How the server weights the devices if it receives sketches."""
    by: str = 'votes'                  # 'votes' of the devices, 'server' (vote of a server with clean examples), 'none', or the name of a known rule
    sharing: bool = True               # similar devices share their influence (uniqueness psi)
    limit: float = .6                  # smallest limit c_t of the approval for sharing
    adaptive_limit: bool = True        # the limit follows the usual approval
    vote_power: float = .5             # exponent of the uniqueness in the votes
    full_vote_at: float = .2           # approval that gives a full vote; 0: votes without limit
    step: float = .9
    power: float = 8.                  # exponent of the weight
    decay: float = .9                  # decay of the accumulated inner products
    accumulate: bool = True            # accumulate the suspicion over the rounds
    tolerance: float = .1
    spread_factor: float = 2.          # factor of the spread of the votes in the tolerance
    norm_bound: float = 2.             # bound tau in units of the median norm; 0: no bound
    sketch: int = 128                  # numbers per sketch; 0: complete updates
    random_signs: bool = False
    floor: float = .1                  # constant part of the factor for devices that the clean examples support
    check_sums: bool = True
    request: bool = False              # request one complete update in each round

    @property
    def clean_data(self):
        return self.by in ('server', 'FLTrust')


JUDGES = {
    'RECOUNT': Judge(),
    'RECOUNT+': Judge(by='server', limit=0., adaptive_limit=False, vote_power=1., norm_bound=1.),
    'NormBound': Judge(by='none', sharing=False),
    'sketch:FLTrust': Judge(by='FLTrust', sharing=False, norm_bound=0.),
    **{f'sketch:{r}': Judge(by=r, sharing=False) for r in ('FLAME', 'MultiKrum', 'RFA', 'FoolsGold')},
}


def usual_approval(A):
    """Median over the devices of the median approval that each of them has with the others."""
    K = len(A)
    return torch.quantile(A[~torch.eye(K, dtype=torch.bool)].view(K, K - 1), .5, 1).median()


def mean_votes(A, w, full_vote_at):
    """Mean vote b_i on each device. Device j votes with clip(A_ij / full_vote_at); w: voting weights."""
    V = (A / full_vote_at).clamp(-1, 1) if full_vote_at else A
    V = V - torch.diag(V.diagonal())
    return (V * w).sum(1) / (w.sum() - w).clamp(min=1e-6)


class Server:
    """The server of RECOUNT, also with known rules in place of the votes."""

    def __init__(self, judge, K, size):
        self.o, self.K, self.size = judge, K, size
        n = K + judge.clean_data                                       # the server with clean examples has the last row
        self.L, self.norms = torch.zeros(n, n), torch.zeros(n, n)      # accumulated inner products and products of the norms
        self.w = torch.ones(K)
        self.log_suspicion = torch.zeros(K)
        self.spread = 0.
        self.memory = {}

    def weights(self, s, here, everybody, assumed_malicious):
        """Factors with which the gateways add the updates, from the sketches s (rows of absent devices are zero)."""
        o, K, others = self.o, self.K, 1 - torch.eye(self.K)
        self.L = o.decay * self.L + s @ s.T
        if everybody:
            A = R.gram_cosine(self.L)
        else:                                                          # normalized over the rounds in which both devices were present
            t = s.norm(dim=1)
            self.norms = o.decay * self.norms + t[:, None] * t[None]
            A = self.L / self.norms.clamp(min=1e-20)
        support = A[:K, K] if o.clean_data else None                   # A_i0
        A = A[:K, :K]
        psi, b = torch.ones(K), None
        if o.sharing:
            present = torch.where(here)[0]
            c = max(o.limit, .5 + .5 * float(usual_approval(A[present][:, present]))) if o.adaptive_limit else o.limit
            psi = 1 / (1 + (((A - c) / (1 - c)).clamp(0, 1) * others * (self.w * here)[None]).sum(1))
        if o.by == 'FLTrust':
            w = torch.relu(R.cosine(s)[:K, K])
        elif o.by == 'none':
            w = self.w
        elif o.by not in ('votes', 'server'):
            w = R.sketch_weights(o.by, s[:K], assumed_malicious, self.memory)
        else:
            if o.by == 'votes':
                b = mean_votes(A, self.w * psi ** o.vote_power, o.full_vote_at)
            else:
                b = (support / o.full_vote_at).clamp(-1, 1)
            trusted = self.w > .5
            middle = b[trusted].median() if trusted.any() else b.median()
            spread = o.spread_factor * 1.4826 * float((b[trusted] - middle).abs().median()) - float(middle) if o.spread_factor and trusted.sum() > 2 else 0.
            tolerance, self.spread = max(o.tolerance, self.spread), spread                    # the spread of the previous round
            g = torch.log(1 - o.step / (1 + tolerance) * (b + tolerance))
            self.log_suspicion = torch.where(here, self.log_suspicion.clamp(min=0) + g, self.log_suspicion) if o.accumulate else 3 * g
            w = self.w = torch.exp(-o.power * self.log_suspicion.clamp(min=0))
            if o.by == 'server':
                w = w * (o.floor + torch.relu(support))
        return w * here * psi, A, psi, b


def simulate(data, network, assignment, method, attack=None, bad=None, target=None, clean=None, seed=0, training=Training(), judge=None,
             rogue=None, covering=None, assignments=None, factor=3., trace=False):
    """Trains one model and returns the recall of each class.

    data: training examples, labels, test examples, labels. network: see networks.build. assignment: gateway of each device.
    method: name of a rule for gateway models, 'device:<rule>', 'sketch:<rule>', 'NormBound', 'RECOUNT', or 'RECOUNT+' (see config.py).
    attack: name in attacks.ATTACKS for the malicious devices bad. target: targeted class. clean: indices of the clean examples of the server.
    rogue: gateway that reverses and triples its contribution. covering: gateway that shows harmless sketches for its malicious devices.
    assignments: one assignment for each round. factor: factor of reversed updates. trace: also return the course of the training."""
    X, Y, Xt, Yt = data
    C, K, M, idx = network['C'], network['K'], network['M'], network['idx']
    t = training
    net = CNN(X.shape[1], C) if t.convolutional else MLP(X.shape[1], t.hidden, C)
    model, P = net.init(torch.Generator().manual_seed(1000 + seed)), net.size
    at = torch.as_tensor(assignment).clone()
    attack = ATTACKS[attack] if attack else None
    malicious = torch.zeros(K, dtype=torch.bool) if bad is None or attack is None else torch.as_tensor(bad)
    judged = method in JUDGES
    o = (judge or JUDGES[method]) if judged else None
    per_device, name = method.startswith('device:'), method.split(':', 1)[-1]
    assumed = max(1, int(round(.25 * K))), max(1, M // 4)              # assumed number of malicious devices and gateway models

    # separate random numbers for the rules and the sketches, for the server, for the attack, and for the examples
    g_rules, g_server, g_attack = (torch.Generator().manual_seed(q + seed) for q in (77, 991, 60000))
    state = dict(generator=g_rules, layers=net.layers)
    holds = torch.as_tensor(network['cnt'][:, target] > 40) if target is not None else None

    Y_false = None
    if attack and attack.common in ('relabeled', 'copied_examples') and bool(malicious.any()):
        Y_false = Y.clone()
        Y_false[Y == target] = (target + 1) % C                        # examples of the targeted class carry the label of the next class
        if attack.common == 'copied_examples':                         # each malicious device takes the examples of an honest device with the class
            p = torch.as_tensor(network['cnt'][:, target]).float() * ~malicious
            source = torch.multinomial(p, int(malicious.sum()), replacement=True, generator=torch.Generator().manual_seed(555 + seed))
            idx = idx.clone()
            idx[malicious] = idx[source]

    server = Server(o, K, P) if judged else None
    last, H = torch.zeros(P), t.averages * t.steps                     # last: negative last global step per unit of learning rate and local step
    excluded_gateways, excluded_devices = set(), torch.zeros(K, dtype=torch.bool)
    everybody, here = t.participation >= 1, torch.ones(K, dtype=torch.bool)
    course = dict(recall=[], weight=[], vote=[], approval=[], added=[], uniqueness=[], excluded=[])

    for r in range(t.rounds):
        active = malicious if attack and r >= attack.start else torch.zeros(K, dtype=torch.bool)
        rate = t.rate * (1 - .7 * r / t.rounds)
        common = -t.momentum * rate * H * last                         # part of the local change that all devices share
        momentum = t.momentum * last if t.momentum else None
        batches = torch.randint(0, idx.shape[1], (H, K, t.batch), generator=torch.Generator().manual_seed(10 ** 6 * (seed + 1) + r))
        batches = torch.gather(idx[None].expand(H, -1, -1), 2, batches)
        if assignments is not None:
            at = torch.as_tensor(assignments[r % len(assignments)]).clone()
        if not everybody:
            here = torch.rand(K, generator=torch.Generator().manual_seed(31 * 10 ** 6 + 1000 * seed + r)) < t.participation
            active = active & here

        def local(start, b):
            options = dict(focus=10.) if method == 'FedAegis' else {}
            U = net.steps(start.clone(), X, Y, b, rate, momentum, **options)
            if Y_false is not None and active.any():
                U[active] = net.steps(start.clone(), X, Y_false, b, rate, momentum, **options)[active]
            return U

        def server_update(generator):
            b = clean[torch.randint(0, len(clean), (H, 1, t.batch), generator=generator)]
            return net.steps(model[None].clone(), X, Y, b, rate, momentum)[0] - model - common

        def attacked(D):
            return malicious_updates(D, active, attack, g_attack, holds, network['cnt'], factor, known)

        known = server_update(torch.Generator().manual_seed(10 ** 7 * (seed + 1) + r)) if attack and attack.common == 'push_known' else None
        if per_device or judged:                                       # the devices train from the global model, and their updates are handed over once
            honest = local(model.repeat(K, 1), batches) - model - common
            D = attacked(honest)
        else:                                                          # the gateways average several times per round
            E, n = model.repeat(M, 1), torch.bincount(at[here], minlength=M).float()
            for k in range(t.averages):
                start = E[at]
                D = attacked(local(start, batches[k * t.steps:(k + 1) * t.steps]) - start - common / t.averages)
                if method in ('SHFL', 'RHFL', 'FedAegis'):
                    change, new = D + common / t.averages, torch.zeros(M, P)
                    for m in range(M):
                        q = torch.where(at == m)[0]
                        new[m] = (R.median(change[q]) if method == 'FedAegis' else R.shfl_gateway(start[q] + change[q], change[q], model) if method == 'SHFL'
                                  else R.rhfl_gateway(start[q] + change[q], change[q], E[m]))
                    E = E + new
                elif method == 'TwoLevel':
                    norms = torch.norm(D, dim=1)
                    limit = torch.stack([norms[at == m].median() for m in range(M)])[at]
                    D = D * torch.clamp(limit / norms, max=1)[:, None]
                    E = E + common / t.averages + torch.stack([R.trimmed(D[at == m], 1) for m in range(M)])
                else:
                    E = E + common / t.averages + torch.zeros(M, P).index_add(0, at[here], D[here]) / n.clamp(min=1)[:, None]

        state['model'] = model
        if per_device:
            if name in ('FLTrust', 'Server'):
                state['server'] = server_update(g_rules)
            step = state['server'] if name == 'Server' else R.rule(name)(D[here], torch.ones(int(here.sum())), assumed[0] if everybody else max(1, int(round(.25 * int(here.sum())))), state)
        elif not judged:
            V = E - model - common
            if rogue is not None:
                V[rogue] = -3 * V[rogue]
            if method == 'FedAegis':
                step = (V * n[:, None]).sum(0) / n.sum()
            elif method == 'RHFL':
                step = V.mean(0)
            elif method == 'SHFL':
                step = R.shfl_weights(V + common, n) @ V
            elif method == 'TwoLevel':
                step = R.median(V)
            else:
                step = R.rule(method)(V[n > 0], n[n > 0], assumed[1], state)
        else:
            # norms and bound tau, sketches with a matrix that is drawn after the updates have been handed over
            D = D * here[:, None]
            norms = torch.norm(D, dim=1)
            middle = norms[here].median()
            c = torch.clamp(o.norm_bound * middle / (norms + 1e-12), max=1) if o.norm_bound else torch.ones(K)
            D = D * c[:, None]
            shown = D
            if covering is not None:                                   # the covered devices show the sketch of their honest update with the length of the harmful one
                q = active & (at == covering)
                shown = D.clone()
                shown[q] = honest[q] / (honest[q].norm(dim=1, keepdim=True) + 1e-12) * D[q].norm(dim=1, keepdim=True)
            matrix = torch.randn(P, o.sketch, generator=g_rules) / o.sketch ** .5 if o.sketch else None
            if o.random_signs:
                matrix = torch.sign(matrix) / o.sketch ** .5
            s = (shown @ matrix if o.sketch else shown) / (middle + 1e-12)
            if o.clean_data:
                u = server_update(g_server)[None]
                length = u.norm()
                u = u @ matrix if o.sketch else u
                s = torch.cat([s, u / (u.norm() + 1e-12)])
            v, A, psi, b = server.weights(s, here, everybody, assumed[0])
            mass = v
            if o.by == 'FLTrust':                                      # each update is scaled to the length of the update of the server
                v = v * length / (norms + 1e-12)
            v, mass = v * ~excluded_devices, mass * ~excluded_devices

            # weighted sums T_m of the gateways and their check with a second random matrix
            T, total = torch.zeros(M, P).index_add(0, at, v[:, None] * D), torch.zeros(M).index_add(0, at, mass)
            if rogue is not None and rogue not in excluded_gateways:
                T[rogue] = -3 * T[rogue]
            good = torch.ones(M, dtype=torch.bool)
            if o.check_sums:
                Q = torch.randn(P, 16, generator=g_server)
                expected = torch.zeros(M, 16).index_add(0, at, v[:, None] * (D @ Q))
                good = (expected - T @ Q).abs().max(1).values / (expected.abs().max(1).values + 1e-9) < 1e-2
            if o.request:                                              # one complete update, drawn in proportion to the disagreement D_i of sketch and check values
                q, z, others = D @ Q / 4 / (middle + 1e-12), s[:K], 1 - torch.eye(K)
                n2 = (norms * c / (middle + 1e-12)) ** 2
                disagreement = ((z @ z.T - q @ q.T) ** 2 * others).sum(1) / ((n2[:, None] * n2[None]) * others).sum(1) / (1 / 128 + 1 / 16)
                false = active & (at == covering) & ~excluded_devices if covering is not None else torch.zeros(K, dtype=torch.bool)
                asked = torch.multinomial(disagreement * ~excluded_devices + 1e-9, 1, generator=torch.Generator().manual_seed(7000 + 100 * seed + r))
                if false[asked].any():                                 # after a mismatch, all devices behind the gateway are checked
                    good = good & (torch.arange(M) != covering)
                    excluded_devices = excluded_devices | false
            step = T[good].sum(0) / total[good].sum().clamp(min=1e-6)
            for m in torch.where(~good)[0].tolist():                   # the devices of an excluded gateway use their best remaining gateway
                excluded_gateways.add(m)
                course['excluded'].append((r, m))
                q = np.where(network['ok'], network['q'], -np.inf).copy()
                q[:, list(excluded_gateways)] = -np.inf
                for k in torch.where(at == m)[0].tolist():
                    if np.isfinite(q[k]).any():
                        at[k] = int(q[k].argmax())
            if trace:
                for key, value in (('weight', server.w), ('vote', b), ('approval', A), ('added', v), ('uniqueness', psi)):
                    course[key].append(None if value is None else value.numpy().copy())
        model = model + common + step
        last = -(common + step) / (H * rate)
        if trace:
            course['recall'].append(recall(net, model, Xt, Yt, C)[0])

    result, predicted = recall(net, model, Xt, Yt, C)
    out = dict(recall=result, excluded=course['excluded'][0][0] if course['excluded'] else None)
    if trace:
        out.update(course=course, predicted=predicted.numpy(), model=model, net=net)
    return out


def recall(net, model, X, Y, classes):
    p = net.predict(model, X).argmax(1)
    return [float((p[Y == c] == c).float().mean()) for c in range(classes)], p


def changed(method, **options):
    """The settings of a method with some changes."""
    return replace(JUDGES[method], **options)
