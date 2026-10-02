"""Three-way regression of the overflow-pair veto binary against the baseline run.

For every day in the list: (1) every candidate the veto run emits must exist in the
baseline with every field identical (the veto is a post-filter, nothing else may move);
(2) the candidates it drops must be exactly those the offline feature table flags
(`pair_dt_us <= 1000`); (3) report how many, and the drop counter in hours.json.

Usage: python gbm_pairveto_regress.py <days.txt> <base_data> <veto_data> <feat_dir>
"""
import csv
import json
import os
import sys


def path(root, day, kind):
    y, m, d = day.split("-")
    return os.path.join(root, "Fermi_GBM", y, m, f"{y}{m}{d}_{kind}.json")


def main(days, base, veto, feat):
    bad = 0
    tot_base = tot_veto = tot_pred = tot_counter = 0
    for day in open(days).read().split():
        b = json.load(open(path(base, day, "signals")))
        v = json.load(open(path(veto, day, "signals")))
        bkey = {s["start"]: s for s in b}
        for s in v:
            if s["start"] not in bkey or bkey[s["start"]] != s:
                bad += 1
                print("MISMATCH", day, s["start"])
        dropped = set(bkey) - {s["start"] for s in v}
        y, m, d = day.split("-")
        fr = list(csv.DictReader(open(os.path.join(feat, f"{y}{m}{d}.csv"))))
        pred = {r["start"] for r in fr if r["pair_dt_us"] not in ("nan", "") and float(r["pair_dt_us"]) <= 1000}
        if dropped != pred:
            bad += 1
            print("DROP-SET DIFFERS", day, sorted(dropped ^ pred))
        h = json.load(open(path(veto, day, "hours")))
        cnt = sum(int(x.get("metrics", {}).get("dropped_overflow_pair", 0)) for x in h["hours"])
        tot_base += len(b)
        tot_veto += len(v)
        tot_pred += len(pred)
        tot_counter += cnt
    print(f"days {len(open(days).read().split())}: baseline {tot_base}, veto {tot_veto}, dropped {tot_base - tot_veto}, "
          f"predicted {tot_pred}, hours.json counter {tot_counter}, problems {bad}")


if __name__ == "__main__":
    main(*sys.argv[1:])
