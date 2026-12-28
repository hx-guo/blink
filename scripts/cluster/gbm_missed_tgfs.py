"""Why known TGFs are not in our selection, one reason each, from the raw TTE (gbm_known_tgf_raw.py).

Order of the reasons (the first that applies):
  corrupt file / no file      the hour could not be read
  outside GTI                 the TGF time is not in the good time of both BGOs
  dropped after the search    the raw window is significant but the search has no candidate, and the
                              same-stamp or one-detector share is above the limit of the search
  faint in one BGO            significant if b0 and b1 are added, not with both required
  longer than 1 ms            significant only in windows above 1 ms
  below threshold             not significant in any window up to 16 ms, either way
  other

"Significant" is fa <= the threshold given (default 1e-5).

Usage: gbm_missed_tgfs.py <known_raw.csv> <truth_cat.csv> <gbm_offline_catalogue.csv> [threshold] [min BGO counts]
"""
import collections
import csv
import sys


def reason(r, found, limit):
    if r["status"] in ("corrupt", "no_file"):
        return r["status"]
    if r["in_gti"] == "0":
        return "outside GTI"
    if r["status"] in ("no_window", "no_background"):
        return "fewer than 8 counts in 1 ms" if r["status"] == "no_window" else r["status"]
    f = {k: float(r[k]) for k in r if k.startswith("fa_") and r[k]}
    if f["fa_2g_1"] <= limit:
        if not found and float(r["same_stamp"]) > 0.35:
            return "dropped: same stamp"
        if not found and float(r["one_det"]) > 0.8:
            return "dropped: one detector"
        return "raw window significant"
    if f["fa_1g_1"] <= limit:
        return "faint in one BGO"
    if min(f["fa_2g_2"], f["fa_2g_5"], f["fa_2g_16"]) <= limit:
        return "longer than 1 ms"
    if min(f["fa_1g_2"], f["fa_1g_5"], f["fa_1g_16"]) <= limit:
        return "longer than 1 ms and faint in one BGO"
    return "below threshold in the BGOs"


def main(raw, cat, offline, limit="1e-5", bright="20"):
    limit, bright = float(limit), float(bright)
    R = {r["id"][3:]: r for r in csv.DictReader(open(raw)) if r["id"].startswith("cat")}
    C = [c for c in csv.DictReader(open(cat)) if c["reachable"] == "1"]
    groups = [("all", lambda n: True), (f"BGO counts >= {bright:g}", lambda n: n >= bright), (f"BGO counts < {bright:g}", lambda n: n < bright)]
    for name, sel in groups:
        S = [c for c in C if sel(float(c["b0"]) + float(c["b1"]))]
        miss = [c for c in S if not (c["our_fa"] and float(c["our_fa"]) <= limit)]
        n_out = sum(c["found"] == "0" for c in miss)
        print(f"{name}: {len(S)} catalogue TGFs, {len(miss)} missed at fa <= {limit:g} ({100*len(miss)/len(S):.1f}%), {n_out} of them not in the pool")
        n = collections.defaultdict(lambda: [0, 0, []])
        for c in miss:
            k = reason(R[c["id"]], c["found"] == "1", limit)
            n[k][0] += 1
            n[k][1] += c["found"] == "0"
            n[k][2].append(c["id"])
        for k, (a, b, ids) in sorted(n.items(), key=lambda x: -x[1][0]):
            print(f"   {a:4d} ({100*a/len(S):4.1f}%)  not in pool {b:4d}  {k}   e.g. {' '.join(ids[:3])}")
    ok = [r for r in R.values() if r["status"] == "ok"]
    pair = [r for r in ok if int(r["n_pair_1ms"]) > 0]
    print(f"overflow pair within 1 ms before the best window or in it: {len(pair)} of {len(ok)} catalogue TGFs {[r['id'] for r in pair][:5]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
