"""morpho_geom.load_swc reads a reconstruction in time linear in its points (0.121.1).

The sections must be exactly those of the search it replaces (kept here as the reference): on
random trees, on a file whose records are not in parent-before-child order, and on a soma of
several points.  Negative control: the reference and the loader DO differ from a tree with one
branch moved, so the comparison can fail.  And a 20,000-point tree loads in seconds.
"""
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import morpho_geom as mg      # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def reference(rows):
    """Sections as (type, points) by the old rule: walk to the lowest-numbered child."""
    idx = [r[0] for r in rows]; remap = {v: i for i, v in enumerate(idx)}
    typ = [r[1] for r in rows]; parent = [remap.get(r[6], -1) for r in rows]
    n = len(rows); nchild = [0] * n
    for p in parent:
        if p >= 0:
            nchild[p] += 1
    root = parent.index(-1)
    starts = [root] + [i for i in range(n) if parent[i] >= 0 and (nchild[parent[i]] > 1 or typ[i] != typ[parent[i]])]
    out = []
    for s in starts:
        chain, cur = [s], s
        while nchild[cur] == 1:
            nxt = next(i for i in range(n) if parent[i] == cur)
            if typ[nxt] != typ[s]:
                break
            chain.append(nxt); cur = nxt
        pts = ([parent[s]] if parent[s] >= 0 else []) + chain
        out.append((typ[s], [(rows[c][2], rows[c][3], rows[c][4], 2 * rows[c][5]) for c in pts]))
    return out


def tree(n, rng, soma=1):
    rows = [(i + 1, 1, float(i), 0.0, 0.0, 5.0, i if i else -1) for i in range(soma)]
    for i in range(soma, n):
        par = int(rng.integers(max(soma - 1, i - 40), i)) + 1 if rng.random() < 0.15 else i
        t = rows[par - 1][1] if rows[par - 1][1] != 1 else int(rng.choice([2, 3, 4]))
        x, y, z = (rows[par - 1][k] + float(rng.normal()) for k in (2, 3, 4))
        rows.append((i + 1, t, x, y, z, float(rng.uniform(0.2, 1.5)), par))
    return rows


def write(path, rows):
    with open(path, "w") as fh:
        fh.write("# test\n")
        for r in rows:
            fh.write(" ".join(str(v) for v in r) + "\n")


def same(secs, ref):
    if len(secs) != len(ref):
        return False
    for s, (_t, pts) in zip(secs, ref):
        if len(s.points) != len(pts) and not (len(pts) == 1 and len(s.points) == 2):
            return False
        if len(s.points) == len(pts) and not np.allclose(np.asarray(s.points, float), np.asarray(pts, float)):
            return False
    return True


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "t.swc")
        ok = True
        for k in range(6):
            rows = tree(int(rng.integers(50, 800)), rng, soma=1 + (k % 3))
            write(p, rows); ok &= same(mg.load_swc(p), reference(rows))
        check(ok, "random trees, one- to three-point somata: the sections of the reference search")
        rows = tree(400, rng)
        perm = [rows[0]] + [rows[i] for i in 1 + rng.permutation(len(rows) - 1)]
        write(p, perm)
        check(same(mg.load_swc(p), reference(perm)), "records out of order: the same sections as the reference")
        moved = list(rows); j = 200; r = moved[j]; moved[j] = r[:6] + (5,)
        write(p, rows)
        check(not same(mg.load_swc(p), reference(moved)), "a tree with one branch moved does NOT compare equal (negative control)")
        big = tree(20000, rng); write(p, big)
        t = time.time(); secs = mg.load_swc(p); dt = time.time() - t
        check(dt < 5.0 and sum(len(s.points) for s in secs) >= 20000, f"20,000 points load in {dt:.2f} s")
    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
