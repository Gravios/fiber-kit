"""The reserved clusters (fiber_chunks: 16777116..16777215) are no units for fiber-autosort, fiber-lowmix, fiber-collide
and the morphology stages, and the last one, 16777215, is no chunk's: it holds collided spikes.

NEGATIVE CONTROLS: the same rows under an ordinary id are merged / are a unit."""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_autosort as fas, fiber_chunks as fch, fiber_collide as fco      # noqa: E402

NS, NC, PEAK = 32, 8, 14
fails = 0


def check(cond, name, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def wave(ch, amp):
    t = np.arange(NS) - PEAK
    s = -np.exp(-0.5 * (t / 1.6) ** 2) + 0.35 * np.exp(-0.5 * ((t - 6) / 3) ** 2)
    return amp * s[:, None] * np.exp(-0.5 * ((np.arange(NC) - ch) / 1.2) ** 2)[None]


def main():
    rng = np.random.default_rng(0)
    A, B = wave(2, 400), wave(6, 400)
    n = 300
    spk = np.concatenate([np.repeat(A[None], 2 * n, 0), np.repeat(B[None], n, 0)]) + rng.normal(0, 20, (3 * n, NS, NC))
    spk = spk.astype(np.int16)
    for rid, merged in ((fch.COLLIDED, False), (3, True)):
        clu = np.repeat([2, rid, 5], n)
        r = fas.autosort(clu, spk, seed=0)
        got = any({2, rid} <= set(g) for g in r["groups"])
        check(got == merged, ("NEGATIVE CONTROL: fiber-autosort merges the same rows under id 3" if merged else
                              "fiber-autosort merges nothing into a reserved cluster"), r["groups"])
        if not merged:
            check(rid not in r["units"], "... and it is no unit")
    clu = np.repeat([2, fch.COLLIDED, 5], n)
    clc, clp = fas.hierarchy(clu, clu)
    ids = [np.unique(clc[clu == c]) for c in (2, fch.COLLIDED, 5)]
    check(all(len(i) == 1 for i in ids) and len(clp) < 100000 and all(clp[int(i[0]) - 1] == c for i, c in
                                                                     zip(ids, (2, fch.COLLIDED, 5))),
          "hierarchy: a reserved cluster is one child with a small id (the .clp has an entry per id)", len(clp))
    times = np.sort(rng.uniform(0, 60, 3 * n))
    u = fco.collide(times, clu, spk, min_unit=100, local_n=100, bucket_s=60.0)["units"]
    check(u == [2, 5], "fiber-collide: a reserved cluster is no unit", u)
    clu3 = np.repeat([2, 3, 5], n)
    u = fco.collide(times, clu3, spk, min_unit=100, local_n=100, bucket_s=60.0)["units"]
    check(u == [2, 3, 5], "NEGATIVE CONTROL: under id 3 it is one", u)
    for f, pat in (("fiber_lowmix.py", r"clu > max\(RESERVE\)\) & ~fch\.is_reserved"),
                   ("morpho_study.py", r"s\.sizes\(\)\.items\(\) if not fch\.is_reserved")):
        with open(os.path.join(HERE, "..", "src", "fiber_kit", f), encoding="utf-8") as fh:
            check(re.search(pat, fh.read()) is not None, f"{f} leaves the reserved clusters out of its units")
    check(int(fch.reserved_id(98)) == fch.COLLIDED - 1, "chunk 98 has the last chunk cluster")
    try:
        fch.reserved_id(99); refused = False
    except ValueError:
        refused = True
    check(refused, "NEGATIVE CONTROL: chunk 99 is refused, its id is the collided spikes'")
    print("test_reserved_clusters:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
