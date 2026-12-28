"""Per-candidate purity p_tgf and calibrated false-alarm rate far from a candidate pool.

Candidates (after the vetoes, fa <= FA_MAX) are grouped by the length of the best window and by |latitude|.
In S = ln(1/fa), with S0 = -ln(FA_MAX), group (i, j) = (duration bin, latitude band) follows

    dN/dS = B_ij b1_ij exp(-b1_ij (S - S0)) + A_ij b2_i exp(-b2_i (S - S0)),

background plus TGFs, i.e. N_b(<fa) = B (fa/FA_MAX)^b1 and N_s(<fa) = A (fa/FA_MAX)^b2. The TGF index b2
depends on the duration only (one value for all latitudes): it is set by the detector, not by the place.

    p_tgf = s / (s + b)      densities at the fa of the candidate, in its group
    far   = expected background candidates per live year with p_tgf at least this high, all groups together

No lightning enters the fit. Library; run_all.py writes the numbers of the report.
"""
import numpy as np


def densities(par, x):
    B, b1, A, b2 = par
    return A * b2 * np.exp(-b2 * x), B * b1 * np.exp(-b1 * x)


def purity(par, x):
    s, b = densities(par, x)
    return s / (s + b)


def compress(x):
    u, w = np.unique(np.round(x / 0.005), return_counts=True)  # grouped in 0.005 for speed
    return u * 0.005, w


def fit(xs, n_iter=6000, tol=1e-10):
    """Maximum likelihood (EM) for a list of samples x = S - S0 sharing b2.
    Returns the parameters, shape (len(xs), 4) = B, b1, A, b2, and the covariance of
    (ln B_1, ln b1_1, ln A_1, ln B_2, ..., ln b2)."""
    data = [compress(x) for x in xs]
    n = np.array([len(x) for x in xs], float)
    f, b1, b2 = np.full(len(xs), 0.1), np.full(len(xs), 0.8), 0.03
    last = np.inf
    for _ in range(n_iter):
        l = sg = sgx = 0.0
        for k, (x, w) in enumerate(data):
            s, b = densities((1 - f[k], b1[k], f[k], b2), x)
            g = s / (s + b)
            l -= (w * np.log(s + b)).sum()
            a = (w * g).sum()
            sg += a; sgx += (w * g * x).sum()
            f[k], b1[k] = max(a / n[k], 1e-9), (w * (1 - g)).sum() / (w * (1 - g) * x).sum()
        b2 = sg / sgx
        if last - l < tol * max(abs(l), 1):
            break
        last = l
    q = np.log(np.r_[np.c_[n * (1 - f), b1, n * f].ravel(), b2])

    def nll(q):
        p, t = np.exp(q[:-1]).reshape(-1, 3), 0.0
        for (B, c1, A), (x, w) in zip(p, data):
            s, b = densities((B, c1, A, np.exp(q[-1])), x)
            t += B + A - (w * np.log(s + b)).sum()
        return t

    m, h = len(q), 1e-3
    H, e = np.zeros((m, m)), np.eye(m) * h
    for i in range(m):
        for j in range(i, m):
            H[i, j] = H[j, i] = (nll(q + e[i] + e[j]) - nll(q + e[i] - e[j]) - nll(q - e[i] + e[j]) + nll(q - e[i] - e[j])) / (4 * h * h)
    return np.c_[np.c_[n * (1 - f), b1, n * f], np.full(len(xs), b2)], np.linalg.pinv(H, rcond=1e-10)


def expand(q):
    """Log parameter vector of fit() -> rows B, b1, A, b2."""
    p = np.exp(q[:-1]).reshape(-1, 3)
    return np.c_[p, np.full(len(p), np.exp(q[-1]))]


def x_at_purity(par, p):
    """S - S0 at which p_tgf = p (p_tgf rises with S as b1 > b2); 0 if it is higher everywhere."""
    B, b1, A, b2 = par
    return max(np.log(p / (1 - p) * B * b1 / (A * b2)) / (b1 - b2), 0.0)


class Calibration:
    """dur_edges, lat_edges: inner edges (s, degrees)."""

    def __init__(self, fa, dur, lat, fa_max, dur_edges, lat_edges):
        self.fa_max, self.dur_edges, self.lat_edges = fa_max, np.asarray(dur_edges), np.asarray(lat_edges)
        self.nd, self.nl = len(dur_edges) + 1, len(lat_edges) + 1
        x, g = self.x(fa), self.group(dur, lat)
        self.n = np.bincount(g, minlength=self.nd * self.nl)
        self.fits = [fit([x[g == i * self.nl + j] for j in range(self.nl)]) for i in range(self.nd)]
        self.par = np.concatenate([p for p, _ in self.fits])

    def x(self, fa):
        return np.log(self.fa_max) - np.log(np.maximum(fa, 1e-300))

    def group(self, dur, lat):
        return np.searchsorted(self.dur_edges, dur, 'right') * self.nl + np.searchsorted(self.lat_edges, np.abs(lat), 'right')

    def p(self, fa, dur, lat):
        return purity(self.par[self.group(dur, lat)].T, self.x(fa))

    def fa_gate(self, p):
        """Nominal fa at p_tgf = p, per group."""
        return self.fa_max * np.exp(-np.array([x_at_purity(q, p) for q in self.par]))

    def background(self, p):
        """Expected background candidates with p_tgf >= p, all groups."""
        return sum(q[0] * np.exp(-q[1] * x_at_purity(q, p)) for q in self.par)

    def background_below(self, fa):
        return sum(q[0] * (fa / self.fa_max) ** q[1] for q in self.par)

    def draw(self, rng):
        """A copy with parameters drawn from their covariance."""
        c = object.__new__(Calibration)
        c.__dict__.update(self.__dict__)
        c.par = np.concatenate([expand(rng.multivariate_normal(np.log(np.r_[p[:, :3].ravel(), p[0, 3]]), v)) for p, v in self.fits])
        return c

    def errors(self):
        out = []
        for p, v in self.fits:
            e = np.sqrt(np.diag(v))
            out.append(np.c_[e[:-1].reshape(-1, 3), np.full(len(p), e[-1])] * p)
        return np.concatenate(out)

    def gof(self, fa, dur, lat, k, edges, n_mc=2000, seed=1):
        """Poisson deviance of group k in bins of x against the model; p-value from Poisson draws of the model."""
        B, b1, A, b2 = self.par[k]
        c = B * np.exp(-b1 * edges) + A * np.exp(-b2 * edges)
        mu = np.maximum(-np.diff(c), 1e-9)
        n = np.histogram(self.x(fa)[self.group(dur, lat) == k], edges)[0]
        dev = lambda n: 2 * np.sum(np.where(n > 0, n * np.log(np.maximum(n, 1) / mu), 0) - (n - mu), axis=-1)
        sim = dev(np.random.default_rng(seed).poisson(mu, (n_mc, len(mu))))
        return dev(n), len(mu) - 4, (sim >= dev(n)).mean()


F = np.linspace(0, 1, 1001)


def lightning_fraction(n, tmpl_s, tmpl_b, predicted=None):
    """TGF fraction of a sample from its lightning classes (associated / no stroke in the neighbourhood /
    other), likelihood fit. Returns f, 68 % interval and 2 delta lnL of `predicted`."""
    lnl = lambda f: np.log(np.maximum(np.multiply.outer(f, tmpl_s) + np.multiply.outer(1 - f, tmpl_b), 1e-9)) @ n
    L = lnl(F)
    ok = F[L >= L.max() - 0.5]
    return F[L.argmax()], ok[0], ok[-1], (2 * (L.max() - lnl(predicted)) if predicted is not None else np.nan)
