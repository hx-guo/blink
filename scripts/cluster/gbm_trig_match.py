"""Label GBM search candidates with on-board triggers from the HEASARC `fermigtrig`
table (all trigger types, 2008 .. present).

TGF triggers lag the TGF start by 0.4-16 ms (calibrated against the offline
catalogue, 656 pairs, median 8.2 ms), so a candidate peak t matches a TGF trigger T
when T-17 ms <= t <= T+1 ms.  Every other class (GRB, SGR, SFLARE, LOCLPAR, TRANSNT,
...) is a longer-lived source; a candidate is tagged with it when it falls in
[T-2 s, T+300 s].  The tag is a label for population studies, not a cut.

Input candidates: the `_ours.csv` written by gbm_truth_eval.py (column `peak` in MET)
or any CSV with a `peak` MET column.  Output adds `trig_tgf`, `trig_other`,
`trig_other_dt` columns.

Usage: python gbm_trig_match.py <fermigtrig.txt> <in.csv> <out.csv>
"""
import csv
import sys
from datetime import datetime, timezone

import numpy as np

LEAPS = ("2006-01-01", "2009-01-01", "2012-07-01", "2015-07-01", "2017-01-01")
REF = datetime(2001, 1, 1, tzinfo=timezone.utc)


def met_of_utc(s):
    t = datetime.fromisoformat(s.strip()).replace(tzinfo=timezone.utc)
    n = sum(1 for l in LEAPS if t >= datetime.fromisoformat(l).replace(tzinfo=timezone.utc))
    return (t - REF).total_seconds() + n


def load_triggers(path):
    rows = []
    with open(path) as f:
        head = [h.strip() for h in f.readline().split("|")]
        for line in f:
            p = [x.strip() for x in line.split("|")]
            if len(p) < len(head) or not p[1]:
                continue
            r = dict(zip(head, p))
            rows.append((met_of_utc(r["trigger_time"]), r["trigger_type"], r["trigger_name"]))
    rows.sort()
    return rows


def main(trig_path, in_csv, out_csv):
    trig = load_triggers(trig_path)
    tt = np.array([t[0] for t in trig])
    rows = list(csv.DictReader(open(in_csv)))
    for r in rows:
        t = float(r["peak"])
        r["trig_tgf"] = ""
        r["trig_other"] = ""
        r["trig_other_dt"] = ""
        lo, hi = np.searchsorted(tt, t - 300.0), np.searchsorted(tt, t + 2.0)
        for j in range(lo, hi):
            T, typ, name = trig[j]
            if typ == "TGF":
                if T - 0.017 <= t <= T + 0.001:
                    r["trig_tgf"] = name
            elif T - 2.0 <= t <= T + 300.0 and not r["trig_other"]:
                r["trig_other"] = typ + ":" + name
                r["trig_other_dt"] = "%.3f" % (t - T)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_tgf = sum(1 for r in rows if r["trig_tgf"])
    n_oth = sum(1 for r in rows if r["trig_other"])
    print(f"{len(rows)} candidates: TGF-trigger match {n_tgf}, other-trigger window {n_oth}")


if __name__ == "__main__":
    main(*sys.argv[1:])
