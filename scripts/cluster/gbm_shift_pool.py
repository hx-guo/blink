"""Copy a run's signals into a new data tree with every candidate moved by a fixed
time offset, so that `blink wwlln` on the copy measures the chance level of the
lightning association (positions are kept, so the geography and season of the
lightning stay intact; only the true time coincidence is destroyed).

The shifted copy keeps the original day file layout (a candidate shifted across
midnight stays in its original day file; `blink wwlln` reads every file).

Usage: python gbm_shift_pool.py <src_data_dir> <dst_data_dir> <shift_seconds>
"""
import glob
import json
import os
import sys
from datetime import datetime, timedelta, timezone


def shift_iso(iso, dt):
    b = iso.rstrip("Z")
    h, _, f = b.partition(".")
    t = datetime.strptime(h, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc) + timedelta(seconds=dt)
    return t.strftime("%Y-%m-%dT%H:%M:%S") + ("." + f if f else "") + "Z"


def main(src, dst, shift):
    dt = int(shift)
    n = 0
    for f in sorted(glob.glob(os.path.join(src, "Fermi_GBM", "*", "*", "*_signals.json"))):
        rel = os.path.relpath(f, src)
        out = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        sigs = json.load(open(f))
        for s in sigs:
            s["start"] = shift_iso(s["start"], dt)
            s["stop"] = shift_iso(s["stop"], dt)
        json.dump(sigs, open(out, "w"))
        n += len(sigs)
    print(f"shifted {n} candidates by {dt} s into {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:])
