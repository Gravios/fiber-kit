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

THE TIME CHUNKS (merge_chunks, on three chunks sharing a minute with neighbouring ones, five cells, clusters known):
  * chunk_views gives a cluster the overlap's spikes its chunk put in it, whichever label they carry;
  * cell A in two clusters of chunk 0, one in 1 and 2      joined inside the chunk, then linked
  * cells B and C, whose spikes one cluster of chunk 1 mixes: the chain of the larger share only
        NEGATIVE CONTROL: the votes join B, C and the mixed cluster into one
  * cell D silent in chunk 1                               linked across it (--gap-cos 0: two)
  * cells E and F of one waveform, dense, in every chunk   kept apart by the refractory gate inside a chunk
        NEGATIVE CONTROL: with the gate abstaining they are one.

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
          v.get((2, 3)) == [85, 2, 0])
    check("votes: noise and the reserved chunk clusters never vote; 3 spikes is under --min-pair",
          not any(1 in k or fch.RESERVED_LO + 2 in k for k in v) and (6, 9) not in v)
    check("votes: --min-share 0.45 leaves out a 25-of-55 pair cluster", om.votes(L, groups, 5, 0.46)[(2, 3)] == [60, 1, 0])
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
    ok, d = om.place_gate(4, 5, {4: pos[4]}, 15.0, "veto")
    check("--unplaced veto: a cluster with no place stops the merge; allow lets it pass",
          not ok and om.place_gate(4, 5, {4: pos[4]}, 15.0, "allow")[0])
    return W, T, L, groups, pos


def chunk_session(rng):
    """W, res, clu, spans, groups, above and kinds (docstring, THE TIME CHUNKS)."""
    m = 60 * SR
    spans = [(0, 5 * m, 0, 4 * m + m // 2), (4 * m, 9 * m, 4 * m + m // 2, 8 * m + m // 2),
             (8 * m, 13 * m, 8 * m + m // 2, 13 * m)]
    dur = 13 * m
    shapes = dict(A=(40, 400, 1.0), B=(70, 420, 1.0), C=(82, 420, 1.0), D=(110, 400, 1.5), E=(20, 380, 0.7), F=(20, 380, 0.7))
    n = dict(A=2400, B=1500, C=900, D=1200, E=9000, F=9000)
    W, T, cell = [], [], []
    for c in "ABCDEF":
        t = tc.train(rng, n[c], dur, int(0.003 * SR))
        if c == "D":
            t = t[(t < 4 * m) | (t >= 9 * m)]
        W.append(tc.template(*shapes[c])[None] * np.exp(rng.normal(0, 0.1, len(t)))[:, None, None]
                 + rng.normal(0, 10.0, (len(t), NS, NC)))
        T.append(t); cell.append(np.full(len(t), c))
    T = np.concatenate(T); o = np.argsort(T, kind="stable")
    W, T, cell = np.concatenate(W)[o], T[o], np.concatenate(cell)[o]
    half = rng.random(len(T)) < 0.5
    own = []
    for k in range(3):                                   # what each chunk's sort says of every spike of its span
        lab = np.zeros(len(T), np.int64)
        for j, c in enumerate("ABCDEF"):
            lab[cell == c] = 10 * (k + 1) + j
        if k == 0:
            lab[(cell == "A") & half] = 19
        if k == 1:
            lab[cell == "C"] = 21                        # chunk 1 mixes B and C, B the larger share
        own.append(lab)
    core = np.searchsorted([s[3] for s in spans], T, side="right")
    clu = np.choose(core, own)
    groups, above = [], []
    for k, (lo, hi, _a, _b) in enumerate(spans):
        inside = (lo <= T) & (hi > T)
        shared = inside & (((spans[k + 1][0] <= T) if k < 2 else False) | ((spans[k - 1][1] > T) if k else False))
        for q in np.unique(own[k][shared]):
            groups.append(np.flatnonzero(shared & np.equal(own[k], q)))
            above.append(core[groups[-1]] != k)
    return W.astype(np.float32), T, clu, spans, groups, above, np.ones(len(groups), np.int64)


def the_chunks():
    W, T, clu, spans, groups, above, kinds = chunk_session(np.random.default_rng(3))
    chunk, rows = om.chunk_views(clu, T, spans, groups, above, kinds)
    t = T[rows[24]]                                      # cell E's cluster of chunk 1
    check("chunk_views: a cluster of chunk 1 holds spikes from the whole of its chunk's span, overlaps included",
          chunk[24] == 1 and t.min() < spans[1][2] - 50 * 32 and t.max() > spans[1][3] + 50 * 32
          and t.min() >= spans[1][0] and t.max() < spans[1][1])
    check("chunk_views: cell E's clusters of two neighbouring chunks hold the same spikes in the overlap",
          np.array_equal(*[r[(T[r] >= spans[1][0]) & (T[r] < spans[0][1])] for r in (rows[14], rows[24])]))

    def run(**kw):
        g, rep = om.merge_chunks(clu, W, T, SR, PEAK, spans, groups, above, kinds, **kw)
        return {c: tuple(x) for x in g for c in x}, rep
    at, rep = run()
    print("      " + "; ".join("+".join(map(str, x)) for x in sorted(set(at.values()))))
    check("cell A: its two clusters of chunk 0 joined, then linked over the three chunks", at[10] == (10, 19, 20, 30))
    check("cells B and C, mixed in chunk 1: the mixed cluster goes to B, C stays apart",
          at[11] == (11, 21, 31) and 11 not in at[12] and 21 not in at[12])
    check("cell D, silent in chunk 1: linked across it", at[13] == (13, 33))
    check("cells E and F, one waveform: two chains, never one", len({at[14], at[15]}) == 2 and not set(at[14]) & set(at[15]))
    check("a chain holds one piece of a chunk: no group has two clusters of a chunk but those joined inside it",
          all(len({chunk[c] for c in x}) == len(x) or 10 in x for x in set(at.values())))
    check("the report says at which step each pair was joined, and what refused E and F",
          {r["step"] for r in rep if r["result"] in ("joined", "linked")} >= {"chunk", "shared", "gap"}
          and any(r["step"] == "chunk" and r["result"] == "refractory" for r in rep))
    v = om.votes(clu, groups, kinds=kinds)
    g, _ = om.merge(clu, om.candidates(clu, v), W, T, SR, PEAK, cos=0.85)
    check("NEGATIVE CONTROL: the votes join B, C and the mixed cluster into one", any({11, 12, 21} <= set(x) for x in g))
    check("NEGATIVE CONTROL: --gap-cos 0 leaves cell D in two", run(gap_cos=0.0)[0][13] == (13,))
    # a silence of two whole chunks: the last chunk moved on, two empty ones before it
    far = 10 * 60 * SR
    late = spans[2][0] <= T
    T5 = T + np.where(late, far, 0)
    s5 = [spans[0], (spans[1][0], spans[1][1], spans[1][2], spans[2][0]), (spans[2][0], spans[2][0] + 1, spans[2][0], spans[2][0] + 1),
          (spans[2][0] + 1, spans[2][0] + 2, spans[2][0] + 1, spans[2][0] + far),
          (spans[2][0] + far, spans[2][1] + far, spans[2][0] + far, spans[2][3] + far)]
    lab5 = np.where(late, np.where(clu < 30, clu + 10 * (clu >= 20), clu), clu)
    g5, _ = om.merge_chunks(lab5, W, T5, SR, PEAK, s5, [], [], [])
    check("a silence of two whole chunks: cell A linked across it", any({20, 30} <= set(x) for x in g5))
    check("NEGATIVE CONTROL: --gap-cos 0 and --alone-cos 0 leave it in two",
          not any({20, 30} <= set(x) for x in om.merge_chunks(lab5, W, T5, SR, PEAK, s5, [], [], [], gap_cos=0.0, alone_cos=0.0)[0]))
    at2, _ = run(refrac_min_exp=1e12)
    check("NEGATIVE CONTROL: with the refractory gate abstaining E and F are one", at2[14] == at2[15])


def the_sizes():
    """One shape at five sizes, each 1.25 x the last: every step passes the cosine, the ends are 2.4 x apart."""
    rng = np.random.default_rng(3)
    s = np.arange(NS) - PEAK
    unit = np.outer(-np.exp(-0.5 * (s / 1.5) ** 2) + 0.35 * np.exp(-0.5 * ((s - 5) / 2.5) ** 2), np.linspace(1, 0.2, NC))
    amp = [600 * 1.25 ** k for k in range(5)]
    clu = np.repeat(np.arange(2, 7), 200)
    W = np.array([amp[c - 2] * unit + rng.normal(0, 15, (NS, NC)) for c in clu]).astype(np.int16)
    rows = {c: np.flatnonzero(clu == c) for c in range(2, 7)}
    res = np.sort(rng.choice(int(60 * 60 * SR), len(clu), replace=False))[rng.permutation(len(clu))]
    tm = {c: np.median(W[r_], 0) for c, r_ in rows.items()}

    def run(span):
        p, rep = om.join_chunk(sorted(rows), rows, tm, W, res, float(res.max()), 0.002 * SR, wx=(PEAK, 10, 6), amp_span=span)
        return sorted(tuple(x["members"]) for x in p), rep
    g, rep = run(1.7)
    size = [np.ptp(tm[c], 0).max() for c in range(2, 7)]
    check("--amp-span 1.7: no joined cluster holds clusters further apart in size, though each step is 1.25",
          len(g) > 1 and all(size[max(x) - 2] <= 1.7 * size[min(x) - 2] for x in g) and any(r_["result"] == "size" for r_ in rep))
    check("NEGATIVE CONTROL: without the limit the chain joins all five", run(0.0)[0] == [(2, 3, 4, 5, 6)])
    far = {k: dict(chunk=k, members=[c], rows=rows[c], T=tm[c]) for k, c in ((0, 2), (1, 6))}
    spans = [(0, 1, 0, 1), (0, 1, 0, 1)]
    link = lambda x: om.link_chunks([far[0], far[1]], spans, res, 65, wx=(PEAK, 10, 6), amp_span=x)[0]     # noqa: E731
    check("two pieces 2.4 x apart are not linked across chunks", link(1.7) == [[0], [1]])
    check("NEGATIVE CONTROL: without the limit they are", link(0.0) == [[0, 1]])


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
    print("the time chunks")
    the_chunks()
    the_sizes()
    print("the stage")
    the_stage(W, T, L, groups, pos)
    print(f"test_overlap_merge: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
