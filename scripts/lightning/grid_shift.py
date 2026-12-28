"""GLM association of a few GRID events: frozen windows, whole-second shifts, chance from the same storm.

    python grid_shift.py EVENTS.csv PARTS_DIR [MAX_VIEW_DEG]

EVENTS: id, name, t, lat, lon, alt, note. PARTS_DIR from glm_fetch.py with blocks 0,-20,20,-60,60,-300,300 (0 and +-20 s are
contiguous files). For each event: association at shift 0 and at -10..+10 s, where shift s assumes the true time is t + s;
chance p = fraction of the trials of the +-60 and +-300 s blocks associated by the same rule. Windows and distance: glm_assoc.py.
"""
import glob, sys
import numpy as np, pandas as pd
from glm_trials import dist, tau, STEP
from glm_assoc import ONSET, GROUP, MAX_KM, SLOT


def hit(x, s, w):
    """Rows whose time (s) relative to t + s lies in the window w (ms)."""
    return (x >= s + w[0] / 1e3) & (x <= s + w[1] / 1e3)


def main():
    T = pd.read_csv(sys.argv[1]).set_index('id'); mv = float(sys.argv[3]) if len(sys.argv) > 3 else 60
    z = [np.load(f) for f in sorted(glob.glob(sys.argv[2] + '/part_????.npz'))]
    g, f, l = (np.concatenate([x[k] for x in z]) for k in ('groups', 'flashes', 'files'))
    for i, e in T.iterrows():
        a = {s: np.degrees(np.arccos(np.cos(np.radians(e.lat)) * np.cos(np.radians(e.lon - o)))) for s, o in SLOT.items()}
        for s in np.unique(l['sat'][l['id'] == i]):
            if a[s] > mv:
                continue
            L = l[(l['id'] == i) & (l['sat'] == s)]
            X = {}
            for k, d, c in (('group', g, 't'), ('onset', f, 't0')):
                d = d[(d['id'] == i) & (d['sat'] == s)]; r = dist(e.lat, e.lon, d['lat'], d['lon']); d, r = d[r <= MAX_KM], r[r <= MAX_KM]
                X[k] = np.unique(np.c_[d[c] + tau(r, e.alt / 1e3), r, d['lat'], d['lon']], axis=0)
            ctl = [b + j * STEP for b in (-300, -60, 60, 300) for p, q in [(L['t0'][L['block'] == b], L['t1'][L['block'] == b])] if len(p)
                   for j in range(-60, 61) if p.min() + 1 <= b + j * STEP <= q.max() - 6]
            out = []
            for k, w in (('onset', ONSET), ('group', GROUP)):
                t = X[k][:, 0]
                p = np.mean([hit(t, x, w).any() for x in ctl]); h = {x: hit(t, x, w).any() for x in range(-10, 11)}
                m = X[k][hit(t, 0, w)]
                det = ' '.join(f'{r[0] * 1e3:+.1f}ms/{r[1]:.0f}km' for r in m[:3])
                j = X[k][np.argsort(abs(t))[:1]]
                out.append(f'{k}: hit {int(h[0])} p {p:.3f} [{det}] shifts hit {[x for x in h if h[x] and x]} nearest {j[0, 0] * 1e3:+.0f} ms' if len(t) else f'{k}: none p {p:.3f}')
            print(f'{e["name"]} G{s} view {a[s]:.0f} deg n_ctl {len(ctl)} | ' + ' | '.join(out) + f' | {e.note}')


if __name__ == '__main__':
    main()
