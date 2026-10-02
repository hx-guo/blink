"""Reduce one day's GECAM signals.json into compact tables (no candidate dropped).

Outputs (all gzip):
  pool: one CSV row per candidate, scalar columns only (every candidate kept).
  vec : JSON lines with per-detector window/baseline vectors, only for
        bin_size_best >= VEC_MIN_BIN_US (the vectors of shorter candidates are
        not kept; their scalar row is in pool). This is a storage policy, stated
        here and in the run README, not a selection.

usage: reduce_day.py <signals.json> <pool.csv.gz> <vec.jsonl.gz>
"""

import gzip
import json
import math
import os
import sys

VEC_MIN_BIN_US = 10.0
FEATURE_KEYS = ["n_core", "n_det_hit", "f2_n", "f3_n", "max_mult", "q", "hard_core",
                "bg_n", "bg_hard", "bg_live_s", "n_core_m150", "bg_n_m150", "cpd_core", "cpd_same0", "cpd_near100ns"]
COLUMNS = ["start", "stop", "bin_us", "delay_us", "bin_min_us", "bin_max_us", "count", "mean",
           "sf", "fa", "lon", "lat", "alt_km", "det_max", "det_n_hit_vec",
           "n", "n_acd", "n_acd_multi", "n_bg", "n_acd_bg"] + FEATURE_KEYS


def stream(path):
    text = open(path).read()
    dec = json.JSONDecoder()
    i = text.index("[") + 1
    n = len(text)
    while True:
        while i < n and text[i] in " \r\n\t,":
            i += 1
        if i >= n or text[i] == "]":
            return
        obj, i = dec.raw_decode(text, i)
        yield obj


def fmt(x):
    if x is None:
        return ""
    if isinstance(x, float):
        if math.isfinite(x) and x == int(x) and abs(x) < 1e15:
            return str(int(x))
        return "%.7g" % x
    return str(x)


def main():
    src, pool_path, vec_path = sys.argv[1:4]
    n_rows = n_vec = 0
    tmp_pool, tmp_vec = pool_path + ".tmp", vec_path + ".tmp"
    with gzip.open(tmp_pool, "wt", compresslevel=6) as pool, gzip.open(tmp_vec, "wt", compresslevel=6) as vec:
        pool.write(",".join(COLUMNS) + "\n")
        for s in stream(src):
            pos = s["position"]
            det = s.get("detectors") or {}
            win = det.get("window") or []
            tot = sum(win)
            acd = s.get("acd") or {}
            feat = s.get("features") or {}
            bin_us = s["bin_size_best"] * 1e6
            row = [s["start"], s["stop"], bin_us, s["delay"] * 1e6, s["bin_size_min"] * 1e6,
                   s["bin_size_max"] * 1e6, s["count"], s["mean"], s["sf"], s["false_positive_per_year"],
                   pos["longitude"], pos["latitude"], (pos["altitude"] / 1e3) if pos["altitude"] is not None else None,
                   (max(win) / tot) if tot else None, sum(1 for w in win if w > 0) if win else None,
                   acd.get("n"), acd.get("n_acd"), acd.get("n_acd_multi"), acd.get("n_bg"), acd.get("n_acd_bg")]
            row += [feat.get(k) for k in FEATURE_KEYS]
            pool.write(",".join(fmt(x) for x in row) + "\n")
            n_rows += 1
            if bin_us >= VEC_MIN_BIN_US and win:
                vec.write(json.dumps({"start": s["start"], "window": win, "baseline": det.get("baseline"),
                                      "baseline_seconds": det.get("baseline_seconds")}) + "\n")
                n_vec += 1
    os.replace(tmp_pool, pool_path)
    os.replace(tmp_vec, vec_path)
    print("reduced %d candidates, %d with vectors" % (n_rows, n_vec))


if __name__ == "__main__":
    main()
