"""Prepares the five sensing data sets. The archives are downloaded from the UCI Machine Learning Repository to data/raw if they are not there yet.

usage: python scripts/prepare_sensing_data.py
Each file data/<name>.npz contains Xtr, ytr (examples that the devices and the server draw from), Xte, yte (test examples), and the names of the classes."""
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

import _path  # noqa: F401
from recount.config import DATA

RAW = DATA / 'raw'
SOURCE = 'https://archive.ics.uci.edu/static/public/'
FILES = dict(motor='325/dataset+for+sensorless+drive+diagnosis.zip', smartphone='240/human+activity+recognition+using+smartphones.zip', indoor='310/ujiindoorloc.zip',
             gas='270/gas+sensor+array+drift+dataset+at+different+concentrations.zip', activity='256/daily+and+sports+activities.zip')


def archive(name):
    path = RAW / f'{name}.zip'
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        print('downloading', SOURCE + FILES[name], flush=True)
        urllib.request.urlretrieve(SOURCE + FILES[name], path)
    return zipfile.ZipFile(path)


def standardize(Xtr, Xte):
    """Features limited to the range between the 1st and the 99th percentile of the training data, then standardized with the training data."""
    lo, hi = np.quantile(Xtr, [.01, .99], axis=0)
    Xtr, Xte = np.clip(Xtr, lo, hi), np.clip(Xte, lo, hi)
    m, s = Xtr.mean(0), Xtr.std(0)
    keep = s > 1e-9 * (1 + np.abs(m))
    return tuple(((X - m) / np.where(keep, s, 1))[:, keep] for X in (Xtr, Xte))


def components(Xtr, Xte, number=64):
    """Principal components of the training data, scaled to unit variance."""
    m = Xtr.mean(0)
    V = np.linalg.svd((Xtr - m)[np.random.default_rng(0).permutation(len(Xtr))[:4000]], full_matrices=False)[2]
    A, B = ((X - m) @ V[:number].T for X in (Xtr, Xte))
    s = A.std(0)
    return A / s, B / s


def save(name, Xtr, ytr, Xte, yte, names):
    np.savez_compressed(DATA / f'{name}.npz', Xtr=Xtr.astype('f4'), ytr=ytr.astype('i8'), Xte=Xte.astype('f4'), yte=yte.astype('i8'), names=np.array(names))
    print(name, 'training', Xtr.shape, 'test', Xte.shape, 'classes', len(names), flush=True)


def motor():
    z = archive('motor')
    T = np.loadtxt(io.BytesIO(z.read([n for n in z.namelist() if n.endswith('.txt')][0])))
    T = T[np.random.default_rng(0).permutation(len(T))]
    y = T[:, -1].astype(int) - 1
    A, B = standardize(T[:40000, :-1], T[40000:48000, :-1])
    save('motor', A, y[:40000], B, y[40000:48000], [f'condition {i + 1}' for i in range(11)])


def smartphone():
    z = zipfile.ZipFile(io.BytesIO(archive('smartphone').read('UCI HAR Dataset.zip')))

    def table(n):
        return np.loadtxt(io.BytesIO(z.read('UCI HAR Dataset/' + n)))
    channels = [f'{a}_{b}' for a in ('body_acc', 'body_gyro', 'total_acc') for b in 'xyz']
    R = {s: np.stack([table(f'{s}/Inertial Signals/{c}_{s}.txt') for c in channels], 1).astype('f4') for s in ('train', 'test')}
    Y = {s: table(f'{s}/y_{s}.txt').astype(int) - 1 for s in ('train', 'test')}
    m, s = R['train'].mean((0, 2), keepdims=True), R['train'].std((0, 2), keepdims=True)
    R = {k: (v - m) / s for k, v in R.items()}
    names = ['walking', 'upstairs', 'downstairs', 'sitting', 'standing', 'lying']
    A, B = components(R['train'].reshape(len(R['train']), -1), R['test'].reshape(len(R['test']), -1))
    save('smartphone', A, Y['train'], B, Y['test'], names)
    save('smartphone_windows', R['train'], Y['train'], R['test'], Y['test'], names)             # for the convolutional model


def indoor():
    z = archive('indoor')

    def part(n):
        d = pd.read_csv(io.BytesIO(z.read([q for q in z.namelist() if q.endswith(n)][0])))
        X = d.iloc[:, :520].to_numpy(float)
        return np.where(X == 100, 0, (X + 105) / 105), d['BUILDINGID'].to_numpy(int) * 10 + d['FLOOR'].to_numpy(int)       # 100: access point not received
    (A, ya), (B, yb) = part('trainingData.csv'), part('validationData.csv')
    floors = np.unique(ya)
    save('indoor', *(lambda P: (P[0], np.searchsorted(floors, ya), P[1], np.searchsorted(floors, yb)))(components(A, B)), [f'building {v // 10} floor {v % 10}' for v in floors])


def gas():
    z, X, y = archive('gas'), [], []
    for n in sorted(n for n in z.namelist() if n.endswith('.dat')):
        for line in z.read(n).decode().splitlines():
            p = line.split()
            if p:
                y.append(int(p[0].split(';')[0]) - 1)
                X.append([float(v.split(':')[1]) for v in p[1:129]])
    X, y = np.array(X), np.array(y)
    X = np.sign(X) * np.log1p(np.abs(X))
    r, train, test = np.random.default_rng(2), [], []
    for c in np.unique(y):
        i = r.permutation(np.where(y == c)[0])
        k = int(len(i) * .7)
        train.append(i[:k])
        test.append(i[k:])
    train, test = r.permutation(np.concatenate(train)), r.permutation(np.concatenate(test))
    A, B = standardize(X[train], X[test])
    save('gas', A, y[train], B, y[test], ['ethanol', 'ethylene', 'ammonia', 'acetaldehyde', 'acetone', 'toluene'])


def activity():
    z, F, y, subject = archive('activity'), [], [], []
    for n in sorted(n for n in z.namelist() if n.endswith('.txt') and '/s' in n):
        a, p = [q for q in n.split('/') if q[:1] in 'ap' and q[1:].isdigit()][:2]
        W = pd.read_csv(io.BytesIO(z.read(n)), header=None).to_numpy(float)
        F.append(np.r_[W.mean(0), W.std(0), np.abs(np.diff(W, axis=0)).mean(0)])
        y.append(int(a[1:]) - 1)
        subject.append(int(p[1:]))
    X, y, test = np.array(F), np.array(y), np.array(subject) >= 7                               # subjects 7 and 8 for the test
    A, B = standardize(X[~test], X[test])
    r = np.random.default_rng(3)
    i, j = r.permutation(len(A)), r.permutation(len(B))
    save('activity', A[i], y[~test][i], B[j], y[test][j], [f'activity {i + 1}' for i in range(19)])


if __name__ == '__main__':
    DATA.mkdir(parents=True, exist_ok=True)
    for f in (motor, smartphone, indoor, gas, activity):
        f()
