"""Models of the devices. All devices are trained together: row i of a matrix U holds the parameters of device i."""
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)


class MLP:
    """One hidden layer with rectified linear units. The gradients are written out for speed."""

    def __init__(self, features, hidden, classes):
        self.d, self.h, self.C = features, hidden, classes
        ends = np.cumsum([0, features * hidden, hidden, hidden * classes, classes])
        self.parts = [slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:])]
        self.size = int(ends[-1])
        self.layers = [slice(0, self.parts[1].stop), slice(self.parts[2].start, self.size)]

    def init(self, generator):
        v = torch.zeros(self.size)
        v[self.parts[0]] = torch.randn(self.d * self.h, generator=generator) * .15
        v[self.parts[2]] = torch.randn(self.h * self.C, generator=generator) * .12
        return v

    def views(self, U):
        n = len(U)
        return U[:, self.parts[0]].view(n, self.d, self.h), U[:, self.parts[1]], U[:, self.parts[2]].view(n, self.h, self.C), U[:, self.parts[3]]

    def steps(self, U, X, Y, batches, rate, momentum=None, focus=None):
        """Gradient steps on U in place. batches: steps x devices x batch size (indices of examples).
        momentum: constant vector added to each gradient. focus: weight of examples with a large loss (FedAegis)."""
        W1, b1, W2, b2 = self.views(U)
        n = len(U)
        for b in batches:
            q = b.reshape(-1)
            x = X.index_select(0, q).view(n, -1, self.d)
            H = torch.bmm(x, W1).add_(b1[:, None]).clamp_(min=0)
            O = torch.softmax(torch.bmm(H, W2).add_(b2[:, None]), 2)
            y = Y.index_select(0, q).view(n, -1)
            loss = -torch.log(O.gather(2, y[..., None])[..., 0] + 1e-9) if focus else None
            O.scatter_add_(2, y[..., None], torch.full((n, b.shape[1], 1), -1.))
            O /= b.shape[1]
            if focus:
                weight = torch.exp(focus * (loss - loss.max(1, keepdim=True).values))
                O *= (weight / weight.mean(1, keepdim=True)).clamp(.6, 6.)[..., None]
            dH = torch.bmm(O, W2.transpose(1, 2)).mul_(torch.sign(H))
            g2, c2, g1, c1 = torch.bmm(H.transpose(1, 2), O), O.sum(1), torch.bmm(x.transpose(1, 2), dH), dH.sum(1)
            if momentum is not None:
                U.sub_(momentum, alpha=rate)
            W1.sub_(g1, alpha=rate)
            b1.sub_(c1, alpha=rate)
            W2.sub_(g2, alpha=rate)
            b2.sub_(c2, alpha=rate)
        return U

    def predict(self, v, X):
        W1, b1, W2, b2 = self.views(v[None])
        return F.relu(X @ W1[0] + b1[0]) @ W2[0] + b2[0]


class CNN:
    """Two convolutional layers and a linear classifier for raw windows (channels x 128 samples).
    The models of all devices are evaluated as groups of one convolution."""

    def __init__(self, channels, classes, filters=(12, 24)):
        a, b = filters
        self.shapes = [(a, channels, 7), (a,), (b, a, 5), (b,), (classes, b), (classes,)]
        self.C, self.channels = classes, channels
        ends = np.cumsum([0] + [int(np.prod(q)) for q in self.shapes])
        self.parts = [slice(int(p), int(q)) for p, q in zip(ends[:-1], ends[1:])]
        self.size = int(ends[-1])
        self.layers = [slice(0, self.parts[1].stop), slice(self.parts[2].start, self.parts[3].stop), slice(self.parts[4].start, self.size)]

    def init(self, generator):
        v = torch.zeros(self.size)
        for i in (0, 2, 4):
            v[self.parts[i]] = torch.randn(self.parts[i].stop - self.parts[i].start, generator=generator) * (2 / np.prod(self.shapes[i][1:])) ** .5
        return v

    def forward(self, U, x):
        n, batch = len(U), x.shape[1]
        p = [U[:, q].reshape(n, *z) for q, z in zip(self.parts, self.shapes)]
        h = x.transpose(0, 1).reshape(batch, n * self.channels, -1)
        h = F.relu(F.conv1d(h, p[0].flatten(0, 1), p[1].flatten(), stride=2, groups=n))
        h = F.max_pool1d(h, 2)
        h = F.relu(F.conv1d(h, p[2].flatten(0, 1), p[3].flatten(), stride=2, groups=n))
        h = h.mean(2).view(batch, n, -1).transpose(0, 1)
        return torch.baddbmm(p[5][:, None], h, p[4].transpose(1, 2))

    def steps(self, U, X, Y, batches, rate, momentum=None):
        for b in batches:
            V = U.detach().requires_grad_()
            loss = F.cross_entropy(self.forward(V, X[b]).reshape(-1, self.C), Y[b].reshape(-1), reduction='sum') / b.shape[1]
            g, = torch.autograd.grad(loss, V)
            U.sub_(g if momentum is None else g + momentum, alpha=rate)
        return U

    def predict(self, v, X):
        with torch.no_grad():
            return torch.cat([self.forward(v[None], q[None])[0] for q in X.split(1000)])
