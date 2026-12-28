"""Single overflow events around candidates: is a candidate the soft tail of a shower that saturated
only one BGO?  (The overflow-pair veto needs both.)

For every candidate, from the raw TTE of the two BGOs, in microseconds from the start of the best bin:
  lead        last overflow (PHA 127, either BGO) at or before the start, NaN beyond 10 ms
  first_in    first overflow after the start and up to the stop
  after       first overflow after the stop, measured from the stop, NaN beyond 10 ms: the control,
              a chance overflow is as likely after a candidate as before it
  det         BGO of the lead overflow;  other_before / other_after: nearest event of the other BGO
  n_ovf_hour  overflow rate per second in the hour
  gap_us      largest gap between events within 0.5 s (a dropout that the GTI does not list)

Usage: gbm_overflow_lead.py <list.csv: start,t0,t1> <out.csv> <part> <nparts> [extra_root]
"""
import csv
import sys

import numpy as np

from gbm_known_tgf_raw import load, utc_of


def main(listing, out, part, nparts, extra=None):
    rows = sorted(csv.DictReader(open(listing)), key=lambda r: float(r["t0"]))
    part, nparts = int(part), int(nparts)
    rows = rows[len(rows) * part // nparts:len(rows) * (part + 1) // nparts]
    roots = ["/hxmtfs/data/Fermi_GBM"] + ([extra] if extra else [])
    key, d, res = None, None, []
    for r in rows:
        t0, t1 = float(r["t0"]), float(r["t1"])
        t = utc_of(t0)
        if key != (t.date(), t.hour):
            key = (t.date(), t.hour)
            d = [load(roots, t, u) for u in ("b0", "b1")]
            ovf = [x[0][x[1] == 127] for x in d]
            both = np.concatenate(ovf)
            which = np.concatenate([np.zeros(len(ovf[0]), int), np.ones(len(ovf[1]), int)])
            o = np.argsort(both, kind="stable")
            both, which = both[o], which[o]
            alltime = np.sort(np.concatenate([x[0] for x in d]))
        q = {"start": r["start"], "rate": "%.1f" % (len(both) / max(alltime[-1] - alltime[0], 1))}
        i = np.searchsorted(both, t0 + 1e-7, "right") - 1
        if i >= 0 and t0 - both[i] <= 10e-3:
            q["lead"], q["det"] = "%.1f" % (1e6 * (t0 - both[i])), which[i]
            x = d[1 - which[i]][0]
            k = np.searchsorted(x, both[i])
            q["other_before"] = "%.1f" % (1e6 * (both[i] - x[k - 1])) if k else ""
            q["other_after"] = "%.1f" % (1e6 * (x[k] - both[i])) if k < len(x) else ""
        i = np.searchsorted(both, t0 + 1e-7, "right")
        if i < len(both) and both[i] <= t1:
            q["first_in"] = "%.1f" % (1e6 * (both[i] - t0))
        i = np.searchsorted(both, t1, "right")
        if i < len(both) and both[i] - t1 <= 10e-3:
            q["after"] = "%.1f" % (1e6 * (both[i] - t1))
        a, b = np.searchsorted(alltime, [t0 - .5, t1 + .5])
        q["gap_us"] = "%.0f" % (1e6 * np.max(np.diff(alltime[a:b]))) if b - a > 1 else ""
        res.append(q)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, ["start", "rate", "lead", "det", "other_before", "other_after", "first_in", "after", "gap_us"])
        w.writeheader()
        w.writerows(res)


if __name__ == "__main__":
    main(*sys.argv[1:])
