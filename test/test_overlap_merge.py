"""fiber-overlap-merge (fiber-cluster's band-overlap record: test_cluster_overlap.py).

THE MERGE (functions, on synthetic clusters with known cells):
  * votes: a recorded cluster holding two clusters votes min(count) for the pair; noise (0, 1) and the
    reserved chunk clusters never vote; a pair under --min-pair or --min-share gets nothing;
  * the gates, each with its NEGATIVE CONTROL:
      one cell split in two (2, 3)                         merged
      two cells of one shape 40 um apart (4, 5)           place   (without positions: merged)
      two cells of other shapes, one place (6, 7)         shape   (--cos -1: merged)
      two dense cells of one shape, one place (8, 9)      refractory (--refrac-min-exp huge: merged)
  * a group takes its smallest id; candidates come best supported first.

THE STAGE (fiber-overlap-merge on a session written here): the .clu merges 2 and 3 only, the .clc kept
and the .clp under the new ids, a report row per candidate; --remove-overlap 1 deletes the record;
without one, --overlap-missing skip copies the input and the default stops the stage.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from fiber_kit import fiber_chunks as fch          # noqa: E402
from fiber_kit import fiber_cluster as fc          # noqa: E402
from fiber_kit import fiber_overlap_merge as om    # noqa: E402
from fiber_kit import neuro_io as nio              # noqa: E402

import test_cluster as tc                          # noqa: E402

SR, NS, NC, PEAK = tc.SR, tc.NS, tc.NC, tc.PEAK
fails = 0


def check(name, cond):
    global fails
    print(("  ok    " if cond else "  FAIL  ") + name)
    fails += not cond


def env():
    e = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    e["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), e.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return e


def write_session(d, W, T):
    base = os.path.join(d, "s")
    np.asarray(T, np.int64).tofile(f"{base}.res.1")
    np.clip(np.rint(W), -32768, 32767).astype(np.int16).tofile(f"{base}.spk.standard.1")
    with open(f"{base}.yaml", "w") as f:
        f.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                "spikeDetection:\n  channelGroups:\n"
                f"    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n"
                "      nFeatures: 3\n")
    return base



def cells(rng):
    """Clusters 2..9 as in the module docstring, cluster 1 noise, one reserved chunk cluster; the record's
    groups; the positions."""
    dur = int(SR * 600)
    W, T, L = [], [], []

    def add(lab, depth, amp, width, n, rate_refrac=0.003, t=None):
        a = np.exp(rng.normal(0.0, 0.2, n))
        W.append(tc.template(depth, amp, width)[None] * a[:, None, None] + rng.normal(0, 10.0, (n, NS, NC)))
        T.append(tc.train(rng, n, dur, int(rate_refrac * SR)) if t is None else t)
        L.append(np.full(n, lab, np.int64) if np.isscalar(lab) else lab)

    one = tc.train(rng, 800, dur, int(0.003 * SR))
    add(np.where(rng.random(800) < 0.5, 2, 3), 40, 400, 1.0, 800, t=one)      # one cell, split in two
    add(4, 60, 380, 1.0, 120); add(5, 60, 380, 1.0, 120)                      # one shape, two places (sparse)
    add(6, 80, 400, 0.6, 300); add(7, 80, 400, 1.6, 300)                      # one place, two shapes
    add(8, 100, 390, 1.0, 6000); add(9, 100, 390, 1.0, 6000)                  # one shape, one place, dense
    add(1, 20, 60, 1.0, 200); add(fch.RESERVED_LO + 2, 20, 380, 1.0, 200)    # noise and a reserved chunk
    W = np.concatenate(W); T = np.concatenate(T); L = np.concatenate(L)
    o = np.argsort(T, kind="stable")
    W, T, L = W[o], T[o], L[o]
    rows = {c: np.flatnonzero(np.equal(L, c)) for c in np.unique(L)}
    pick = lambda c, k: rows[c][:k]                                           # noqa: E731
    groups = [np.concatenate([pick(2, 60), pick(3, 60)]), np.concatenate([pick(2, 30), pick(3, 25)]),
              np.concatenate([pick(4, 40), pick(5, 40)]), np.concatenate([pick(6, 50), pick(7, 50)]),
              np.concatenate([pick(8, 400), pick(9, 400)]),
              np.concatenate([pick(1, 100), pick(fch.RESERVED_LO + 2, 100), pick(2, 3)]),
              np.concatenate([pick(6, 40), pick(9, 3)])]                       # 3 spikes: under --min-pair
    pos = {2: np.array([60.0, 25, 30]), 3: np.array([62.0, 24, 30]), 4: np.array([40.0, 25, 30]),
           5: np.array([80.0, 25, 30]), 6: np.array([90.0, 25, 30]), 7: np.array([91.0, 25, 30]),
           8: np.array([110.0, 25, 30]), 9: np.array([112.0, 25, 30])}
    return W.astype(np.float32), T, L, groups, pos


def the_merge():
    rng = np.random.default_rng(7)
    W, T, L, groups, pos = cells(rng)
    v = om.votes(L, groups, min_pair=5, min_share=0.1)
    check("votes: the pair a recorded cluster holds gets min(count), summed over the clusters (2, 3: 60 + 25)",
          v.get((2, 3)) == [85, 2])
    check("votes: noise and the reserved chunk clusters never vote; 3 spikes is under --min-pair",
          not any(1 in k or fch.RESERVED_LO + 2 in k for k in v) and (6, 9) not in v)
    check("votes: --min-share 0.45 leaves out a 25-of-55 pair cluster", om.votes(L, groups, 5, 0.46)[(2, 3)] == [60, 1])
    c = om.candidates(L, v, min_votes=20, min_frac=0.05)
    check("candidates: best supported first", [x[2] for x in c] == sorted((x[2] for x in c), reverse=True))
    kw = dict(pos=pos, max_um=15.0, cos=0.95, seed=0)
    groups_out, rows = om.merge(L, c, W, T, SR, PEAK, **kw)
    res = {(r["a"], r["b"]): r["result"] for r in rows}
    print("      " + "; ".join(f"{a}-{b}: {x}" for (a, b), x in res.items()))
    check("one cell split in two (2, 3): merged into 2", res.get((2, 3)) == "merged into 2" and [2, 3] in groups_out)
    check("two cells of one shape 40 um apart (4, 5): stopped by the place gate", res.get((4, 5)) == "place")
    check("two shapes at one place (6, 7): stopped by the shape gate", res.get((6, 7)) == "shape")
    check("two dense cells of one shape at one place (8, 9): stopped by the refractory gate",
          res.get((8, 9)) == "refractory")
    g2, r2 = om.merge(L, c, W, T, SR, PEAK, **dict(kw, pos=None))
    check("NEGATIVE CONTROL: without positions 4 and 5 merge", [4, 5] in g2)
    g3, _ = om.merge(L, c, W, T, SR, PEAK, **dict(kw, cos=-1.0))
    check("NEGATIVE CONTROL: at --cos -1 the two shapes merge", [6, 7] in g3)
    g4, _ = om.merge(L, c, W, T, SR, PEAK, **dict(kw, refrac_min_exp=1e12))
    check("NEGATIVE CONTROL: with the refractory gate abstaining 8 and 9 merge", [8, 9] in g4)
    ok, d = om.place_gate([4], [5], {4: pos[4]}, 15.0, "veto")
    check("--unplaced veto: a member with no place stops the merge; allow lets it pass",
          not ok and om.place_gate([4], [5], {4: pos[4]}, 15.0, "allow")[0])
    return W, T, L, groups, pos


def write_cpos(path, pos, rmse=0.03):
    with open(path, "w") as fh:
        fh.write("# positions fitted by fiber-morpho localize\n")
        fh.write("cluster\tatom\tchunk\tn\tmorphology\trot\tdepth\tlateral\trmse\tfloor\tx\tamp_ratio\n")
        for c, p in sorted(pos.items()):
            fh.write(f"{c}\t-1\t-1\t100\tm\t0\t{p[0]:g}\t{p[1]:g}\t{rmse:g}\t0\t{p[2]:g}\t1\n")


def the_stage(W, T, L, groups, pos):
    with tempfile.TemporaryDirectory() as d:
        base = write_session(d, W, T)
        L = np.where(fch.is_reserved(L), 1, L)            # a stage-level sort (the reserved cluster's spikes as noise)
        nio.write_clu(base, 1, L, variant="standard", tag="low")
        clc = np.where(L <= 1, L, L + 100)
        nio.write_clu_file(nio.session_path(base, "clc", 1, variant="standard", tag="low"), clc)
        clp = np.zeros(int(clc.max()), np.int64)
        for a_, f in zip(clc, L):
            if a_ > 0:
                clp[a_ - 1] = f
        nio.write_clu_file(nio.session_path(base, "clp", 1, variant="standard", tag="low"), clp)
        ov = [dict(rows=g, above=np.ones(len(g), bool), band=2, node=i, target=0) for i, g in enumerate(groups)]
        op = fc.write_overlap(fc.overlap_path(base, 1, "standard", "fcl"), ov, len(T), [(0, 1), (0, 1)], "fcl")
        write_cpos(nio.session_path(base, "fk-cpos", 1, variant="standard", tag="low"), pos)

        def run(*args):
            return subprocess.run([sys.executable, "-m", "fiber_kit.fiber_overlap_merge", base, "1", "--clu-method",
                                   "standard", "--in", "low", "--overlap-from", "fcl", *args],
                                  capture_output=True, text=True, env=env(), timeout=600)
        r = run()
        check("fiber-overlap-merge exits 0", r.returncode == 0)
        if r.returncode:
            print((r.stdout + r.stderr)[-3000:])
            return
        new = np.asarray(nio.read_clu_file(nio.session_path(base, "clu", 1, variant="standard", tag="low_overlap"))[1])
        check("the output .clu merges 2 and 3 into 2 and nothing else",
              bool(np.all(new[L == 3] == 2)) and all(bool(np.all(new[np.equal(L, c)] == c)) for c in (1, 2, 4, 5, 6, 7, 8, 9)))
        clc2 = np.asarray(nio.read_clu_file(nio.session_path(base, "clc", 1, variant="standard", tag="low_overlap"))[1])
        clp2 = np.asarray(nio.read_clu_file(nio.session_path(base, "clp", 1, variant="standard", tag="low_overlap"))[1])
        check("the .clc is kept and the .clp puts each child under its new cluster",
              bool(np.all(clc2 == clc)) and bool(np.all(clp2[clc2[clc2 > 0] - 1] == new[clc2 > 0])))
        rep = nio.session_path(base, "overlap_merge", 1, variant="standard", tag="low_overlap") + ".tsv"
        with open(rep) as fh:
            body = [ln.split("\t") for ln in fh if not ln.startswith("#")]
        check("the report has a row per candidate, with the gate that stopped it",
              body[0][0] == "a" and {(r_[0], r_[-1].strip()) for r_ in body[1:]} >= {("4", "place"), ("6", "shape")})
        check("the record stays without --remove-overlap", os.path.exists(op))
        r = run("--out", "low_o2", "--remove-overlap", "1")
        check("--remove-overlap 1 deletes the record once the output is written",
              r.returncode == 0 and not os.path.exists(op)
              and os.path.exists(nio.session_path(base, "clu", 1, variant="standard", tag="low_o2")))
        r = run("--out", "low_o3")
        check("NEGATIVE CONTROL: without the record the stage stops by default", r.returncode != 0)
        r = run("--out", "low_o4", "--overlap-missing", "skip")
        cp = np.asarray(nio.read_clu_file(nio.session_path(base, "clu", 1, variant="standard", tag="low_o4"))[1])
        check("--overlap-missing skip copies the input to the output", r.returncode == 0 and bool(np.all(cp == L)))


def main():
    print("the merge")
    W, T, L, groups, pos = the_merge()
    print("the stage")
    the_stage(W, T, L, groups, pos)
    print(f"test_overlap_merge: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
