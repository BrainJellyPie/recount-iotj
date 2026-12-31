"""Gateway reach in Antwerp and London from two public records of LoRaWAN messages. The files are downloaded from Zenodo to data/raw if they are not there yet.

usage: python scripts/prepare_gateway_reach.py
A gateway is within reach if it received at least 25 % of the messages of a place (Antwerp) or device (London). Each file data/<city>.npz contains
q (mean received strength in dBm, NaN out of reach), pos and es (positions of places or devices and of gateways in km), and ids (gateways)."""
import io
import json
import urllib.request
import zipfile

import numpy as np
import pandas as pd

import _path  # noqa: F401
from recount.config import DATA

RAW, REACH = DATA / 'raw', .25


def source(record, name):
    path = RAW / name
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        url = f'https://zenodo.org/records/{record}/files/{name}?download=1'
        print('downloading', url, flush=True)
        urllib.request.urlretrieve(url, path)
    return path


def kilometers(lon, lat, lon0, lat0):
    return (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 110.57


def antwerp(side=.15):
    messages = json.load(open(source(3904158, 'lorawan_antwerp_2019_dataset.json.txt')))
    places = json.load(open(source(3904158, 'lorawan_antwerp_gateway_locations.json.txt')))
    ids, center = sorted(places), (4.41, 51.21)
    number = {k: i for i, k in enumerate(ids)}
    d = pd.DataFrame([(n, m['longitude'], m['latitude'], number[g['id']], g['rssi']) for n, m in enumerate(messages) for g in m['gateways'] if g['id'] in number], columns=['message', 'lon', 'lat', 'gateway', 'rssi'])

    def square(lon, lat):                                              # squares with a side length of 150 m
        x, y = kilometers(lon, lat, *center)
        return list(zip(np.floor(x / side).astype(int), np.floor(y / side).astype(int)))
    d['square'] = square(d.lon, d.lat)
    G = np.c_[kilometers([places[k]['longitude'] for k in ids], [places[k]['latitude'] for k in ids], *center)]
    # the ten gateways in the city that receive messages from the largest numbers of squares
    city = [k for k in d.gateway.value_counts().index if abs(G[k, 0]) < 4.5 and abs(G[k, 1]) < 4.5]
    city = [k for k in city if (d[d.gateway == k].groupby('square').size() >= 8).sum() >= 60][:10]
    total = pd.Series(square([m['longitude'] for m in messages], [m['latitude'] for m in messages])).value_counts()
    squares = sorted(total[total >= 30].index)
    h = d[d.square.isin(set(squares)) & d.gateway.isin(city)].groupby(['square', 'gateway']).agg(n=('message', 'nunique'), rssi=('rssi', 'mean')).reset_index()
    h = h[h.n / h.square.map(total) >= REACH]
    Q = np.full((len(squares), len(city)), np.nan)
    row, column = {s: i for i, s in enumerate(squares)}, {k: i for i, k in enumerate(city)}
    for s, g, q in zip(h.square, h.gateway, h.rssi):
        Q[row[s], column[g]] = q
    ok = np.isfinite(Q).sum(1) >= 2
    save('antwerp', Q[ok], (np.array(squares) * side + side / 2)[ok], G[city], [ids[k] for k in city])


def london():
    # positions from the description of the LoED record
    places = {'0000024b0b031c97': (51.52183, -.135), '00000f0c210721f2': (51.50766, -.0989), '00000f0c210281c4': (51.5069, -.1160894), '7276ff002e062804': (51.49904, -.1764)}
    z, frames = zipfile.ZipFile(source(4121430, 'LoED_LoRaWAN_at_edge_dataset.zip')), []
    for n in z.namelist():
        if n.endswith('.csv') and not n.startswith('__'):
            t = pd.read_csv(io.BytesIO(z.read(n)), usecols=['device_address', 'gateway', 'crc_status', 'rssi', 'fcnt', 'mtype'], dtype=str)
            t = t[(t.crc_status == '1') & t.mtype.isin(['010', '100', '10', '100.0', '10.0'])]                # intact uplink frames
            frames.append(t.assign(day=n[-14:-4], rssi=t.rssi.astype(float)).groupby(['day', 'device_address', 'fcnt', 'gateway']).rssi.mean().reset_index())
    d = pd.concat(frames)
    d['frame'] = d.day + '_' + d.fcnt.astype(str)
    total = d.groupby('device_address').frame.nunique()
    d = d[d.device_address.isin(total[total >= 100].index) & d.gateway.isin(places)]
    h = d.groupby(['device_address', 'gateway']).agg(n=('frame', 'nunique'), rssi=('rssi', 'mean')).reset_index()
    h = h[h.n / h.device_address.map(total) >= REACH]
    Q = h.pivot(index='device_address', columns='gateway', values='rssi').reindex(columns=list(places)).to_numpy()
    Q = Q[np.isfinite(Q).sum(1) >= 2]
    E = np.array(list(places.values()))
    G = np.c_[kilometers(E[:, 1], E[:, 0], -.13, 51.505)]
    W = np.where(np.isfinite(Q), 10 ** ((np.nan_to_num(Q, nan=-300) + 100) / 25), 0)          # positions of the devices are not recorded: mean of the gateway positions, weighted by received power
    save('london', Q, W @ G / W.sum(1, keepdims=True), G, list(places))


def save(name, Q, pos, G, ids):
    np.savez(DATA / f'{name}.npz', q=Q.astype('f4'), pos=pos.astype('f4'), es=G.astype('f4'), ids=np.array(ids))
    print(name, 'places or devices', len(Q), 'gateways', Q.shape[1], 'gateways within reach', np.isfinite(Q).sum(1).mean().round(2), flush=True)


if __name__ == '__main__':
    DATA.mkdir(parents=True, exist_ok=True)
    antwerp()
    london()
