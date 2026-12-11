#!/usr/bin/env python3
"""test_session_sparse.py -- fiber-session on chunks too sparse to sort (2026-12-11).

A chunk under 2 x --min-group spikes is not sorted.  Its spikes went to one "unsorted" cluster
per chunk, every unit mixed (a 2-unit group of 61 spikes came out as one cluster).  Now:

  - a sparse chunk between sorted ones: each spike takes the nearest cluster of the nearest sorted
    chunk on each side, as a template, when it is no farther than 95 % of that cluster's own spikes;
  - NEGATIVE CONTROL: a spike of a shape no neighbour has stays unsorted;
  - every chunk sparse, the group not (>= 2 x --min-group in all): the group is sorted as one chunk,
    its units apart;
  - NEGATIVE CONTROL: with the chunks dense, nothing is lent and no chunk is pooled.

Synthetic session: 3 chunks of 0.5 min, units A (ch0) and B (ch2), 3 channels, --no-link.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import neuro_io as nio   # noqa: E402

SR = 20000.0
NSAMP, NCH, NTOTAL = 32, 3, 4
SETS3 = "0-1+2,1-0+2,2-0+1"
fails = 0


def check(what, ok, detail=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    if not ok and detail:
        print("        " + str(detail)[-1500:])
    fails += not ok


def build(td, name, per_chunk, extra_c=0, seed=0):
    """per_chunk: [(nA, nB)] per 0.5-min chunk; extra_c: spikes of a third shape (ch1) in chunk 2."""
    rng = np.random.default_rng(seed)
    base = os.path.join(td, name)
    times, unit = [], []
    for c, (na, nb) in enumerate(per_chunk):
        lo, hi = int((c * 30 + 1) * SR), int((c * 30 + 29) * SR)
        for u, k in ((0, na), (1, nb)) + (((2, extra_c),) if c == 1 else ()):
            times += list(rng.integers(lo, hi, k)); unit += [u] * k
    times, unit = np.asarray(times, np.int64), np.asarray(unit)
    o = np.argsort(times); times, unit = times[o], unit[o]
    times[0] = int(0.5 * SR); times[-1] = int((len(per_chunk) * 30 - 0.5) * SR)   # the span: whole chunks
    w = rng.integers(-40, 40, (len(times), NSAMP, NCH)).astype(np.int16)
    shape = (-3000 * np.hanning(8)).astype(np.int16)
    for u, ch in ((0, 0), (1, 2), (2, 1)):
        w[unit == u, 12:20, ch] += shape[None, :]
    times.tofile(f"{base}.res.1"); w.tofile(f"{base}.spk.stderiv_C5.1")
    rng.integers(-30, 30, int(len(per_chunk) * 30 * SR) * NTOTAL).astype(np.int16).tofile(f"{base}.fil")
    return base, unit


def run(base, stage):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    argv = [sys.executable, "-m", "fiber_kit.fiber_session", base, "1", "--channels", "0,1,2", "--ntotal", str(NTOTAL),
            "--nsamp", str(NSAMP), "--sr", str(int(SR)), "--method", "stderiv_C5", "--sdiff-pairs", SETS3,
            "--no-link", "--no-fine", "--chunk-min", "0.5", "--overlap-min", "0", "--min-group", "50",
            "--clu-stage", stage]
    r = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=600)
    clu = None
    if r.returncode == 0:
        _, clu = nio.read_clu_file(f"{base}.clu.stderiv_C5.1.{stage}")
        clu = np.asarray(clu)
    return r, clu


def main():
    with tempfile.TemporaryDirectory() as td:
        # chunk 2 sparse (15 + 15 spikes, and 6 of a third shape) between two dense chunks
        base, unit = build(td, "mid", [(150, 150), (15, 15), (150, 150)], extra_c=6)
        r, clu = run(base, "sp")
        out = r.stdout + r.stderr
        check("the stage ends well", r.returncode == 0, out)
        if clu is not None:
            res = np.fromfile(f"{base}.res.1", np.int64)
            mid = (res >= 30 * SR) & (res < 60 * SR)
            for u, nm in ((0, "A"), (1, "B")):
                nb = set(clu[~mid & (unit == u)].tolist())
                got = clu[mid & (unit == u)]
                check(f"the sparse chunk's {nm} spikes take one of {nm}'s clusters in the chunks around it",
                      np.isin(got, list(nb)).mean() >= 0.9, (got, nb))
            neigh = set(clu[~mid].tolist())
            check("NEGATIVE CONTROL: a shape no neighbour has stays unsorted (not lent)",
                  not np.isin(clu[mid & (unit == 2)], list(neigh)).any(), clu[mid & (unit == 2)])
            check("the log says what was lent", "sparse chunk" in out and "too few to sort" in out, out)

        # every chunk sparse (40 + 40 each, 240 in all >= 100): sorted as one chunk
        base, unit = build(td, "all", [(20, 20), (20, 20), (20, 20)], seed=1)
        r, clu = run(base, "sp")
        out = r.stdout + r.stderr
        check("every chunk sparse: the group is sorted as one chunk",
              r.returncode == 0 and "sorted as one chunk" in out, out)
        if clu is not None:
            a = clu[unit == 0]; b = clu[unit == 1]
            va, vb = np.bincount(a).argmax(), np.bincount(b).argmax()
            check("... and its two units are apart", va != vb and (a == va).mean() >= 0.9 and (b == vb).mean() >= 0.9,
                  (np.unique(a, return_counts=True), np.unique(b, return_counts=True)))

        base, unit = build(td, "dense", [(150, 150), (150, 150)], seed=2)
        r, clu = run(base, "sp")
        out = r.stdout + r.stderr
        check("NEGATIVE CONTROL: dense chunks: nothing lent, nothing pooled",
              r.returncode == 0 and "sparse chunk" not in out and "sorted as one chunk" not in out, out)
    print("test_session_sparse: " + ("PASS" if not fails else "FAIL") + f" ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
