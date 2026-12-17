#!/usr/bin/env python3
"""Spikes on fitted bubble surfaces, from the coefficients alone (no meshes needed).

    python3 sph_spikiness.py table.csv [more.csv ...] [--limit 50] [--out scores.csv]

For each row with columns orb_0 ... orb_N (sph-bubble-convert, signs of scipy):

    spikiness = max over all directions of |sum_j l (l + 1) w_j Y_j| / mean radius

the largest Laplacian of r(theta, phi) on the sphere, relative to the mean radius: 0 for a
sphere, no unit; inf if the surface is impossible (radius zero or negative somewhere: the fit
diverged). It finds spikes, not every wrong fit: a smooth fit can be wrong too (bubble not
star-shaped; see the column hidden of sph-bubble-convert). Compare values only for the same l_max and the same fit settings.
"""
import argparse
import numpy as np
import pandas as pd
from scipy.special import gammaln, lpmv


def basis(l_max, points=3000):
    """Real harmonics (converter convention) at points spread evenly over the sphere."""
    k = np.arange(points) + 0.5
    z, az = 1 - 2 * k / points, np.pi * (1 + 5 ** 0.5) * k
    B = np.empty((points, (l_max + 1) ** 2))
    for l in range(l_max + 1):
        for m in range(l + 1):
            n = np.sqrt((2 * l + 1) / (4 * np.pi) * np.exp(gammaln(l - m + 1) - gammaln(l + m + 1)))
            p = n * lpmv(m, l, z) * (2 ** 0.5 if m else 1)
            B[:, l * l + l + m] = p * np.cos(m * az)
            if m:
                B[:, l * l + l - m] = (-1) ** (m + 1) * p * np.sin(m * az)
    return B


def spikiness(w):
    """w: [rows, (l_max + 1)^2] -> one value per row."""
    w = np.atleast_2d(np.asarray(w, float))
    l_max = int(round(w.shape[1] ** 0.5)) - 1
    l = np.floor(np.sqrt(np.arange(w.shape[1])))
    B = basis(l_max)
    A = B * (l * (l + 1))
    out = np.empty(len(w))
    for i in range(0, len(w), 5000):
        x = w[i:i + 5000]
        mean = x[:, 0] / np.sqrt(4 * np.pi)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[i:i + 5000] = np.where((x @ B.T).min(1) > 0, np.abs(x @ A.T).max(1) / mean, np.inf)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("csv", nargs="+")
    a.add_argument("--limit", type=float, default=50, help="report rows above this (default 50, for l_max 14)")
    a.add_argument("--out", help="write id, time and spikiness of all rows to this file")
    a = a.parse_args()
    all_rows = []
    for f in a.csv:
        head = pd.read_csv(f, nrows=0).columns
        cols = sorted((c for c in head if c.startswith("orb_")), key=lambda c: int(c[4:]))
        keep = [c for c in ("id", "bub_num", "time [s]") if c in head]
        parts = []
        for d in pd.read_csv(f, usecols=keep + cols, chunksize=20000):   # files can be GBs
            parts.append(d[keep].assign(spikiness=spikiness(d[cols])))
        d = pd.concat(parts)
        s = d["spikiness"]
        q = np.percentile(s, [50, 95, 99], method="lower")
        print(f"{f}\n  {len(d)} rows: median {q[0]:.1f}, 95 % {q[1]:.1f}, 99 % {q[2]:.1f}, max {s.max():.4g}; "
              f"above {a.limit:g}: {(s > a.limit).sum()} ({100 * (s > a.limit).mean():.2f} %), of which impossible: {np.isinf(s).sum()}")
        if (s > a.limit).any():
            print(d[s > a.limit].nlargest(5, "spikiness").to_string(index=False))
        all_rows.append(d.assign(file=f))
    if a.out:
        pd.concat(all_rows).to_csv(a.out, index=False)
