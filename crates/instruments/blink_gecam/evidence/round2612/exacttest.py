"""Synthetic checks of exactlive.one. usage: py.sh exacttest.py"""
import numpy as np
import exactlive as X
rng = np.random.default_rng(5); s = "2022-01-01T00:16:40.5Z"; m = X.met(s, X.EPOCH["b"]); G = [(m - 100, m + 100)]
def ev(rate, holes=(), extra=()):
    out = []
    for d in range(25):
        t = np.sort(rng.uniform(m - 3, m + 3, rng.poisson(rate / 25 * 6)))
        for a, b in holes: t = t[(t < m + a) | (t > m + b)]
        out.append(np.sort(np.r_[t, m + rng.uniform(0, 1e-4, extra[0] if extra else 0)]))
    return out
r = dict(inst="gecam-b", start=s, stop=s, t0_us="0", bin_us="100", bg_live_s="0.99", w9="0")
def f(*a, **k): q = dict(zip(X.HEAD, X.one(ev(*a), G, {**r, **k}))); return float(q["factor"]), q["gaps"], q["own_blanks"]
for R, N in ((200, 200), (1000, 200), (10000, 60), (50000, 10)): v = [f(R)[0] for _ in range(N)]; print("rate", R, "no hole: factor != 1 in", sum(x != 1 for x in v), "of", N)
print("no data after +0.1 s:", f(10000, [(.1, 5)]), "expected %.3f" % (.99 / .59)); print("data start 0.2 s before:", f(10000, [(-5, -.2)]), "expected %.3f" % (.99 / .69))
print("hole of 60 ms at +0.2 s:", f(10000, [(.2, .26)]), "expected %.3f" % (.99 / .93)); print("bright TGF, then 20 ms without events:", f(10000, [(1.1e-4, .02)], (40,))); print("bright TGF at the end of the data:", f(10000, [(1.1e-4, 5)], (40,)), "expected 2")
print("low rate 1000/s, 15 ms hole (not significant):", f(1000, [(.1, .115)]))
