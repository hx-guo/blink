"""Checksums and comparison of two regression runs (see README.md).

    compare.py sums RUN            sha256 of every product
    compare.py diff REF RUN        exit 0: same bytes, or only new fields/columns; exit 1: a value changed

The products are data/**/*.json (signals, hours, exposure, vet), vet_list/vet_list.csv and
catalog/{catalog,rejected}.csv, exposure.json and manifest.json; the manifest without generated_at and blink_git.
"""
import csv, hashlib, io, json, os, sys


def products(run):
    out = {}
    for top in ('data', 'catalog', 'vet_list'):
        for root, _, files in os.walk(os.path.join(run, top)):
            for name in files:
                path = os.path.join(root, name)
                out[os.path.relpath(path, run)] = path
    return dict(sorted(out.items()))


def content(path):
    data = open(path, 'rb').read()
    if os.path.basename(path) == 'manifest.json':
        m = json.loads(data)
        for key in ('generated_at', 'blink_git'):
            m.pop(key, None)
        data = json.dumps(m, sort_keys=True).encode()
    return data


def sha(path):
    return hashlib.sha256(content(path)).hexdigest()


def parsed(path):
    data = content(path).decode()
    if path.endswith('.csv'):
        return list(csv.DictReader(io.StringIO(data)))
    return json.loads(data)


def walk(a, b, where, added, changed):
    """Fields of b that a lacks go to added, everything else that differs to changed."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k not in b:
                changed.append(f'{where}.{k}: removed')
            else:
                walk(a[k], b[k], f'{where}.{k}', added, changed)
        for k in b:
            if k not in a:
                added.add(k)
    elif isinstance(a, list) and isinstance(b, list):
        # candidates and rows are matched by start, so one more or fewer does not shift the rest
        if a and b and all(isinstance(x, dict) and 'start' in x for x in a + b):
            A, B = {x['start']: x for x in a}, {x['start']: x for x in b}
            changed += [f'{where}[{s}]: only in reference' for s in A if s not in B]
            changed += [f'{where}[{s}]: only in run' for s in B if s not in A]
            for s in A:
                if s in B:
                    walk(A[s], B[s], f'{where}[{s}]', added, changed)
            if len(A) != len(a) or len(B) != len(b):
                changed.append(f'{where}: repeated start')
        elif len(a) != len(b):
            changed.append(f'{where}: {len(a)} -> {len(b)} items')
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f'{where}[{i}]', added, changed)
    elif a != b:
        changed.append(f'{where}: {a!r} -> {b!r}')


def main():
    if sys.argv[1] == 'sums':
        for name, path in products(sys.argv[2]).items():
            print(sha(path), '', name)
        return 0
    ref, run = products(sys.argv[2]), products(sys.argv[3])
    if not ref:
        print(f'no reference products in {sys.argv[2]}')
        return 1
    same = new_fields = 0
    failed = []
    for name in sorted(ref.keys() | run.keys()):
        if name not in run or name not in ref:
            failed.append((name, ['missing in run' if name not in run else 'not in reference']))
            continue
        if sha(ref[name]) == sha(run[name]):
            same += 1
            continue
        added, changed = set(), []
        walk(parsed(ref[name]), parsed(run[name]), '', added, changed)
        if changed:
            failed.append((name, changed))
        else:
            new_fields += 1
            print(f'new fields only: {name}: {", ".join(sorted(added)) or "formatting or order"}')
    for name, changes in failed:
        print(f'CHANGED {name}: {len(changes)} differences')
        for c in changes[:10]:
            print('   ', c[:200])
    a, b = os.path.join(sys.argv[2], 'log'), os.path.join(sys.argv[3], 'log')
    for f in sorted(os.listdir(a)):
        if f.endswith('.inputs') and os.path.exists(os.path.join(b, f)):
            if open(os.path.join(a, f)).read() != open(os.path.join(b, f)).read():
                print(f'NOTE input files of {f[:-7]} differ from those of the reference run (archive reprocessed?)')
    print(f'{len(ref)} reference products: {same} identical, {new_fields} with new fields only, {len(failed)} changed or missing')
    return 1 if failed else 0


sys.exit(main())
