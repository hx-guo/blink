"""Shared helpers for the team2610 GECAM analysis (pool CSV reader, MET, particle tests).

Particle tests follow OPEN-QUESTIONS 34: every same-stamp statistic is compared with
its own chance expectation computed from the candidate's own (n, W, q).
"""
import csv
import datetime as dt
import glob
import gzip
import json
import math
import os

import numpy as np

FLOAT_COLS = ["bin_us", "delay_us", "bin_min_us", "bin_max_us", "count", "mean", "sf", "fa", "lon", "lat",
              "alt_km", "det_max", "det_n_hit_vec", "n", "n_acd", "n_acd_multi", "n_bg", "n_acd_bg",
              "n_core", "n_det_hit", "f2_n", "f3_n", "max_mult", "q", "hard_core", "bg_n", "bg_hard",
              "bg_live_s", "cpd_core", "cpd_same0", "cpd_near100ns", "n_core_m150", "bg_n_m150"]


def iso_to_unix(iso):
    """ISO UTC string with up to ns digits -> float unix seconds (only rounded once)."""
    head, _, frac = iso.rstrip("Z").partition(".")
    t = dt.datetime.strptime(head, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc)
    return t.timestamp() + (float("0." + frac) if frac else 0.0)


def day_files(run, inst, kind="pool"):
    return sorted(glob.glob(os.path.join(run, inst, "*", "*_%s.csv.gz" % kind)))


def read_pool(path, keep=None):
    """Return dict of numpy arrays for one day's pool CSV. keep(row_dict)->bool optional."""
    cols = {c: [] for c in FLOAT_COLS}
    start = []
    stop = []
    with gzip.open(path, "rt") as f:
        r = csv.DictReader(f)
        for row in r:
            if keep is not None and not keep(row):
                continue
            start.append(row["start"])
            stop.append(row["stop"])
            for c in FLOAT_COLS:
                v = row.get(c, "")
                cols[c].append(float(v) if v not in ("", None) else np.nan)
    out = {c: np.array(v, float) for c, v in cols.items()}
    out["start"] = np.array(start, dtype=object)
    out["stop"] = np.array(stop, dtype=object)
    return out


def exposure(run, inst):
    tot = 0.0
    days = 0
    for p in glob.glob(os.path.join(run, inst, "*", "*_hours.json")):
        h = json.load(open(p))
        tot += h["searched_seconds"]
        days += 1
    return tot, days


def binom_tail_events_in_groups(n, cells, jmin):
    """Expected number of events that sit in groups of >= jmin identical stamps when
    n events fall uniformly into `cells` cells: cells * sum_{j>=jmin} j * Binom(n, 1/cells)(j)."""
    if n < jmin or cells <= 0:
        return 0.0
    p = 1.0 / cells
    if p >= 1.0:
        return float(n)
    # sum_{j>=jmin} j*pmf(j) = n*p*P(Binom(n-1,p) >= jmin-1)
    k = jmin - 1
    # P(Binom(n-1,p) >= k)
    m = n - 1
    if k <= 0:
        tail = 1.0
    else:
        logp, log1p = math.log(p), math.log1p(-p)
        cdf = 0.0
        for j in range(0, k):
            cdf += math.exp(math.lgamma(m + 1) - math.lgamma(j + 1) - math.lgamma(m - j + 1) + j * logp + (m - j) * log1p)
        tail = max(0.0, 1.0 - cdf)
    return cells * n * p * tail


def poisson_sf_ge(k, mu):
    """P(X >= k) for Poisson(mu)."""
    if k <= 0:
        return 1.0
    if mu <= 0:
        return 0.0
    s = 0.0
    term = math.exp(-mu)
    for j in range(0, int(k)):
        s += term
        term *= mu / (j + 1)
    return max(0.0, 1.0 - s)


def particle_tests(d):
    """Per-candidate same-stamp and CPD tests against their own chance expectation.

    Returns arrays: exp2, exp3 (expected events in >=2/>=3 groups by chance),
    p3 (Poisson tail of observed f3 events count... in group units, conservative),
    cpd_exp0 (expected CPD counts sharing a GRD stamp by chance), p_cpd.
    """
    n = d["n_core"]
    W = d["bin_us"] * 1e-6
    q = d["q"]
    N = len(n)
    exp2 = np.zeros(N)
    exp3 = np.zeros(N)
    p3 = np.ones(N)
    p2 = np.ones(N)
    cpd_exp = np.full(N, np.nan)
    p_cpd = np.full(N, np.nan)
    for i in range(N):
        ni = int(n[i])
        cells = int(round(W[i] / q[i])) + 1 if q[i] > 0 else 1
        exp2[i] = binom_tail_events_in_groups(ni, cells, 2)
        exp3[i] = binom_tail_events_in_groups(ni, cells, 3)
        # groups of >=3: observed group count lower bound f3_n/ max_mult; use events/3 as count proxy
        obs_groups = d["f3_n"][i] / 3.0
        obs_pairs = d["f2_n"][i] / 2.0
        p2[i] = poisson_sf_ge(math.ceil(obs_pairs - 1e-9), exp2[i] / 2.0) if d["f2_n"][i] > 0 else 1.0
        p3[i] = poisson_sf_ge(math.ceil(obs_groups - 1e-9), exp3[i] / 3.0) if d["f3_n"][i] > 0 else 1.0
        c = d["cpd_core"][i]
        if np.isfinite(c):
            # chance a CPD count shares a stamp with some GRD event: GRD stamps per cell in the window
            occ = min(1.0, ni / cells)
            cpd_exp[i] = c * occ
            p_cpd[i] = poisson_sf_ge(d["cpd_same0"][i], cpd_exp[i]) if d["cpd_same0"][i] > 0 else 1.0
    d["p2"] = p2
    return exp2, exp3, p3, cpd_exp, p_cpd
