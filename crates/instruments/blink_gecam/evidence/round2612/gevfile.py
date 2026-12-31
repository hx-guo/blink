"""Which GECAM hour file to read: the only place in these scripts that decides it. Same rule as crate blink_gecam, src/io/file.rs:
the highest version among those not more than 1 % smaller than the largest one (a later version may be truncated)."""
import glob, os, re
AB = "/gecamfs/Archived-DATA/GSDC/LEVEL1/daily"; C = "/gecamfs/hebs/Archived-DATA/GSDC/LEVEL1/daily"
KIND = {"g": ("GRD_evt", "g_evt"), "c": ("CPD_evt", "c_evt"), "p": ("posatt", "_posatt")}   # events of the gamma detectors, of the particle detectors, position


def versions(sat, kind, hour):
    """[(version, size, path)] of one hour (datetime), any number of versions, sorted"""
    sub, infix = KIND[kind]; day = hour.strftime("%Y/%m/%d")
    d = os.path.join(C, day, sub.upper()) if sat == "c" else os.path.join(AB, day, "GECAM_" + sat.upper(), sub)
    out = []
    for p in glob.glob(os.path.join(d, "g%s%s_%s_%s*_v*.fits" % (sat, infix, hour.strftime("%y%m%d"), hour.strftime("%H")))):
        m = re.search(r"_\d{6}_\d{2}(?:\d{4})?_v(\d+)\.fits$", p)
        if m: out.append((int(m[1]), os.path.getsize(p), p))
    return sorted(out, key=lambda v: (v[0], v[2]))


def choose(v):
    big = max((s for _, s, _ in v), default=0); ok = [x for x in v if x[1] >= .99 * big]
    return ok[-1][2] if ok else None


def find(sat, kind, hour): return choose(versions(sat, kind, hour))
