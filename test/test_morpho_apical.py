"""--apical: where the apical dendrites point, said anatomically (0.124.0).

On a probe file with y = height above the tip:
  * --apical tip gives the sidecar of --flip-y 0, --apical surface the one of no mirroring, and
    the two differ (negative control: the option is not a no-op);
  * the run prints which end the apical dendrites point to, read from the file: the last channel
    for a top-first group, the first channel when the file lists the group tip-first;
  * a cell made with its apical dendrite towards the tip is found with --apical tip and fitted
    worse with --apical surface;
  * --apical with --flip-y is refused; FIBER_PROBE_FLIP_Y still applies when neither is given,
    and --apical overrides it.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import morpho_localize as mlz      # noqa: E402

fails = 0
TOP_FIRST = np.array([[-20.7, 162], [16.6, 142], [-16.6, 122], [12.7, 102], [-12.7, 82], [8.6, 62], [-8.6, 42], [0, 22]], float)


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def swc(path):
    rows = [(1, 1, 0, 0, 0, 7.0, -1)]
    k = 2; parent = 1
    for i in range(30):
        rows.append((k, 4, 0, 10.0 * (i + 1), 0, 1.6 - 0.035 * i, parent)); parent = k; k += 1
    parent = 1
    for i in range(8):
        rows.append((k, 2, 0, -10.0 * (i + 1), 0, 0.4, parent)); parent = k; k += 1
    with open(path, "w") as fh:
        for r in rows:
            fh.write(" ".join(str(v) for v in r) + "\n")


def body(path):
    with open(path) as fh:
        return [x for x in fh.read().splitlines() if not x.startswith("#")]


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        cell = os.path.join(tmp, "cell.swc"); swc(cell)
        ses = os.path.join(tmp, "ses"); os.makedirs(ses)
        for name, g in (("top.probe", TOP_FIRST), ("tipfirst.probe", TOP_FIRST[::-1])):
            with open(os.path.join(tmp, name), "w") as fh:
                fh.write("probeFile:\n  sites:\n    count_per_shank: 8\n    geometry:\n" + "".join(f"    - [{x}, {y}]\n" for x, y in g))
        # units made with the apical dendrite towards the tip: the model's frame is the mirrored shank
        mir = TOP_FIRST.copy(); mir[:, 1] = TOP_FIRST[:, 1].min() + TOP_FIRST[:, 1].max() - TOP_FIRST[:, 1]
        t = mlz.build_table([cell], mir, kinds={cell: "pyramidal"}, rotations=(0.0,), depths=np.arange(20, 121, 20.0), laterals=np.arange(10, 71, 20.0))
        pick = rng.choice(len(t), 4, replace=False); wave = -np.hanning(33)[:32]
        clu = np.repeat(np.arange(2, 6), 150).astype(np.int32)
        spk = np.clip(np.stack([np.outer(wave, t.profiles[pick[c - 2]]) * 3000 + rng.normal(0, 3, (32, 8)) for c in clu]), -32000, 32000).astype(np.int16)
        spk.tofile(os.path.join(ses, "r.spk.standard.1"))
        np.sort(rng.integers(100, 10_000_000, len(clu))).astype(np.int64).tofile(os.path.join(ses, "r.res.1"))
        np.r_[np.int32(4), clu].astype(np.int32).tofile(os.path.join(ses, "r.clu.stderiv.1.t"))
        env0 = dict(os.environ, PYTHONPATH=SRC); env0.pop("FIBER_PROBE_FLIP_Y", None)

        def loc(tag, extra, probe="top.probe", env=env0):
            r = subprocess.run([sys.executable, "-m", "fiber_kit.morpho_study", "localize", "--base", "r", "--group", "1", "--variant", "stderiv", "--tag", "t",
                                "--nsamp", "32", "--nchan", "8", "--probe", os.path.join(tmp, probe), "--channels", "0,1,2,3,4,5,6,7", "--min-spikes", "100",
                                "--step", "20", "--depth-min", "20", "--depth-max", "120", "--lat-min", "10", "--lat-max", "70", "--rotations", "0", "--atoms", "0",
                                "--morphologies", cell, "--allow-unmanifested", "--kind", "pyramidal",
                                "--table", os.path.join(tmp, tag + ".npz"), "--out", os.path.join(tmp, tag + ".tsv")] + extra,
                               cwd=ses, env=env, capture_output=True, text=True)
            return r
        a = loc("tip", ["--apical", "tip"]); b = loc("flip", ["--flip-y", "0"]); c = loc("surf", ["--apical", "surface"]); d = loc("none", [])
        check(all(r.returncode == 0 for r in (a, b, c, d)), "localize runs with --apical tip, --flip-y 0, --apical surface and neither" + ("" if a.returncode == 0 else ": " + a.stderr[-300:]))
        if all(r.returncode == 0 for r in (a, b, c, d)):
            T, F, S, N = (body(os.path.join(tmp, k + ".tsv")) for k in ("tip", "flip", "surf", "none"))
            check(T == F, "--apical tip is --flip-y 0 on a file with y above the tip")
            check(S == N, "--apical surface is no mirroring")
            check(T != S, "the two orientations give different fits (negative control)")
            check("apical dendrites point towards the probe tip (last channel, 7)" in a.stdout and "towards the probe tip" in b.stdout, "the run says: towards the tip, the last channel -- also when it was given as --flip-y")
            check("towards the top of the shank, away from the tip (first channel, 0)" in c.stdout and "away from the tip" in d.stdout, "and: away from the tip, for the other orientation")
            got = sorted((float(x.split("\t")[6]), float(x.split("\t")[7])) for x in T[1:])
            check(got == sorted((t.grid[j, 1], t.grid[j, 2]) for j in pick), "cells made with the apical dendrite towards the tip are found with --apical tip")
            rm = lambda B: float(np.median([float(x.split("\t")[8]) for x in B[1:]]))      # noqa: E731
            check(rm(S) > 5 * max(rm(T), 1e-4), f"and are fitted worse the other way round (median RMSE {rm(T):.4f} against {rm(S):.4f}; negative control)")
        e = loc("tf", ["--apical", "tip"], probe="tipfirst.probe")
        check(e.returncode == 0 and "towards the probe tip (first channel, 0)" in e.stdout, "a group listed tip-first: --apical tip points at the first channel")
        f = loc("both", ["--apical", "tip", "--flip-y", "0"])
        check(f.returncode != 0 and "--apical or --flip-y, not both" in (f.stderr + f.stdout), "--apical with --flip-y is refused")
        envf = dict(env0, FIBER_PROBE_FLIP_Y="0")
        g = loc("envd", [], env=envf); h = loc("envs", ["--apical", "surface"], env=envf)
        check(g.returncode == 0 and "towards the probe tip" in g.stdout, "FIBER_PROBE_FLIP_Y still applies when neither option is given")
        check(h.returncode == 0 and "away from the tip" in h.stdout, "--apical overrides FIBER_PROBE_FLIP_Y")

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
