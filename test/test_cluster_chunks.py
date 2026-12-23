"""fiber-cluster in time chunks (--chunk-min, --chunk-overlap-min) and fiber-overlap-merge joining them.

  * chunk_spans: the chunks cover the recording, neighbours share the overlap, the cores split each
    overlap at its middle and partition the recording; the last chunk runs to the end; one span for --chunk-min 0 or a chunk longer than the recording; an overlap at least
    the chunk is refused;
  * on test_cluster's synthetic group (10 min) in 4-min chunks sharing 1 min: the stage exits 0, every
    chunk's clusters have ids of their own, the tree table says each node's chunk, the .clp names the
    cluster of every child; the record holds band entries and chunk entries, each chunk entry's spikes
    inside an overlap and marked where the neighbour labels them;
  * every unit, inside each chunk's core, is >= 85 % one cluster of that chunk (outside the noise) -- and,
    before the join, split over at least one cluster per chunk (NEGATIVE CONTROL for the join);
  * fiber-overlap-merge on that output (no positions) joins the chunks: every unit ends with >= 90 % of
    its spikes outside the noise in one cluster that is >= 95 % the unit, a different cluster per unit;
  * --jobs 2 gives the same .clu as one chunk after the other;
  * --chunk-min longer than the recording gives the same .clu as the whole group at once.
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
from fiber_kit import neuro_io as nio              # noqa: E402

import test_cluster as tc                          # noqa: E402
import test_overlap_merge as tom                   # noqa: E402

SR = tc.SR
fails = 0


def check(name, cond):
    global fails
    print(("  ok    " if cond else "  FAIL  ") + name)
    fails += not cond


def spans():
    res = np.arange(0, int(SR * 60 * 80), 977)
    t0, t1 = int(res.min()), int(res.max()) + 1
    sp = fc.chunk_spans(res, SR, 30, 10)
    m = lambda x: (x - t0) / SR / 60                      # noqa: E731
    check("80 min in 30-min chunks sharing 10: four chunks starting 0, 20, 40, 60 min",
          [round(m(a)) for a, _, _, _ in sp] == [0, 20, 40, 60] and sp[-1][1] == t1)
    check("neighbours share 10 min; the cores split it at its middle and partition the recording",
          all(round(m(sp[k][1]) - m(sp[k + 1][0])) == 10 for k in range(3))
          and sp[0][2] == t0 and sp[-1][3] == t1 and all(sp[k][3] == sp[k + 1][2] for k in range(3))
          and all(sp[k][0] <= sp[k][2] < sp[k][3] <= sp[k][1] for k in range(4))
          and all(round(m(sp[k][3])) == round(m(sp[k + 1][0])) + 5 for k in range(3)))
    sp2 = fc.chunk_spans(np.arange(0, int(SR * 60 * 58), 977), SR, 30, 10)
    check("58 min: chunks at 0, 20 and 40 min, the last one to the end (18 min, more than the overlap)",
          [round((a - sp2[0][0]) / SR / 60) for a, _, _, _ in sp2] == [0, 20, 40]
          and round((sp2[-1][1] - sp2[-1][0]) / SR / 60) == 18)
    check("one span for --chunk-min 0 and for a chunk longer than the recording",
          len(fc.chunk_spans(res, SR, 0, 10)) == 1 and len(fc.chunk_spans(res, SR, 100, 10)) == 1)
    try:
        fc.chunk_spans(res, SR, 10, 10)
        check("an overlap of the whole chunk is refused", False)
    except ValueError:
        check("an overlap of the whole chunk is refused", True)


def best_in(lab, gt, sel):
    """Per unit: the share of its spikes in sel outside the noise held by its largest cluster there."""
    out = {}
    for u in np.unique(gt[(gt >= 2) & sel]):
        c, k = np.unique(lab[(gt == u) & sel & (lab >= 2)], return_counts=True)
        out[int(u)] = k.max() / k.sum()
    return out


def stage():
    rng = np.random.default_rng(11)
    W, ts, gt = tc.make(rng)
    n = len(ts)
    o = np.argsort(ts, kind="stable")
    assert np.all(o == np.arange(n))
    with tempfile.TemporaryDirectory() as d:
        base = tom.write_session(d, W, ts)

        def run(tag, *args):
            r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cluster", base, "1", "--clu-method", "standard",
                                "--fet", "", "--k-per", "150", "--lock-iso", "20", "--dump-coh", "0", "--out-tag", tag,
                                *args], capture_output=True, text=True, env=tom.env(), timeout=1800)
            if r.returncode:
                print((r.stdout + r.stderr)[-3000:])
            return r
        r = run("ch", "--chunk-min", "4", "--chunk-overlap-min", "1", "--overlap-record", "1")
        check("fiber-cluster --chunk-min 4 --chunk-overlap-min 1 exits 0", r.returncode == 0)
        if r.returncode:
            return
        sp = fc.chunk_spans(ts, SR, 4, 1)
        lab = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.ch")[1], np.int64)
        clc = np.asarray(nio.read_clu_file(f"{base}.clc.standard.1.ch")[1], np.int64)
        clp = np.asarray(nio.read_clu_file(f"{base}.clp.standard.1.ch")[1], np.int64)
        core = [(ts >= c0) & (ts < c1) for _, _, c0, c1 in sp]
        coll = lab == fch.COLLIDED
        ids = [set(np.unique(lab[m & (lab >= 2) & ~coll]).tolist()) for m in core]
        check(f"{len(sp)} chunks, each with clusters of its own (no id in two chunks' cores)",
              len(sp) == 3 and all(not (ids[i] & ids[j]) for i in range(3) for j in range(i + 1, 3)))
        check("the .clp names the cluster of every spike's child", bool(np.all(clp[clc - 1] == lab)))
        with open(f"{base}.cluster_tree.standard.1.ch.tsv") as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            rows = [dict(zip(hdr, ln.rstrip("\n").split("\t"))) for ln in fh]
        check("the tree table says each node's chunk", hdr == fc.TREE_COLS and {x["chunk"] for x in rows} == {"0", "1", "2"})
        op = fc.overlap_path(base, 1, "standard", "ch")
        groups, above, band, target, meta = fc.read_overlap(op, n=n)
        kinds = fc.read_overlap_kinds(op)
        inside = np.zeros(n, bool)
        for k in range(len(sp) - 1):
            inside |= (ts >= sp[k + 1][0]) & (ts < sp[k][1])
        cg = [(g, a) for g, a, kk in zip(groups, above, kinds) if kk == 1]
        check(f"the record: band entries ({int((kinds == 0).sum())}) and chunk entries ({len(cg)}), the chunks in the meta",
              (kinds == 0).any() and len(cg) > 0 and len(meta["chunks"]) == 3 and len(meta["bands_per_chunk"]) == 3)
        check("each chunk entry's spikes lie in an overlap, some marked as labeled by the neighbour",
              all(bool(np.all(inside[g])) for g, _ in cg) and any(a.any() for _, a in cg) and any((~a).any() for _, a in cg))
        per = [best_in(lab, gt, m) for m in core]
        print("      largest cluster's share in each core: "
              + "; ".join(",".join(f"{u}:{v:.2f}" for u, v in p.items()) for p in per))
        check("every unit, inside each chunk's core, is >= 85 % one cluster of that chunk (outside the noise; the "
              "weak unit 7 is split by the bands in some chunks)", all(v >= 0.85 for p in per for v in p.values()))
        spread = {u: len(np.unique(lab[(gt == u) & (lab >= 2)])) for u in np.unique(gt[gt >= 2])}
        print(f"      clusters per unit before the join: {spread}")
        check("NEGATIVE CONTROL: before the join every unit is split over a cluster per chunk at least",
              all(v >= 3 for v in spread.values()))
        r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_overlap_merge", base, "1", "--clu-method", "standard",
                            "--in", "ch", "--overlap-from", "ch"], capture_output=True, text=True, env=tom.env(), timeout=900)
        check("fiber-overlap-merge on it exits 0", r.returncode == 0)
        if r.returncode:
            print((r.stdout + r.stderr)[-3000:])
            return
        j = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.ch_overlap")[1], np.int64)
        bs = tc.best_share(j, gt)
        nn = {u: float(np.mean(j[gt == u] <= 1)) for u in bs}
        for u, (c, comp, pur) in bs.items():
            print(f"      unit {u}: {comp:.1%} in cluster {c}, which is {pur:.1%} unit {u}; {nn[u]:.1%} in the noise")
        check("joined: every unit >= 90 % of its spikes outside the noise in one cluster, and that cluster's unit "
              "spikes >= 95 % the unit", all(comp / max(1e-9, 1 - nn[u]) >= 0.90 and pur >= 0.95
                                               for u, (_, comp, pur) in bs.items()))
        check("joined: one cluster per unit holds most of it -- 6 big clusters for 6 units",
              len({c for c, _, _ in bs.values()}) == len(bs))
        rj = run("chj", "--chunk-min", "4", "--chunk-overlap-min", "1", "--overlap-record", "1", "--jobs", "2")
        aj = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.chj")[1]) if rj.returncode == 0 else None
        check("--jobs 2 (a process per chunk): the same .clu as one chunk after the other",
              aj is not None and bool(np.all(aj == lab)))
        # a silent stretch: the spikes of the middle chunk's core and overlaps taken out, one chunk has none
        quiet = (ts < 2.9 * 60 * SR) | (ts >= 7.1 * 60 * SR)
        with tempfile.TemporaryDirectory() as d2:
            b2 = tom.write_session(d2, W[quiet], ts[quiet])
            args = ["--clu-method", "standard", "--fet", "", "--k-per", "150", "--lock-iso", "20", "--dump-coh", "0",
                    "--chunk-min", "4", "--chunk-overlap-min", "1", "--overlap-record", "1", "--out-tag", "q"]
            rq = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cluster", b2, "1", *args], capture_output=True,
                                text=True, env=tom.env(), timeout=900)
            q = np.asarray(nio.read_clu_file(f"{b2}.clu.standard.1.q")[1]) if rq.returncode == 0 else np.zeros(0)
            check("a chunk without spikes: the stage says so, goes on and sorts the others",
                  rq.returncode == 0 and "a chunk without spikes" in rq.stderr and len(q) == quiet.sum() and q.max() > 2)
        r1 = run("one", "--chunk-min", "100")
        r0 = run("whole")
        a1 = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.one")[1])
        a0 = np.asarray(nio.read_clu_file(f"{base}.clu.standard.1.whole")[1])
        check("--chunk-min longer than the recording: the same .clu as the whole group at once",
              r1.returncode == 0 and r0.returncode == 0 and bool(np.all(a1 == a0)))


def main():
    print("chunk_spans")
    spans()
    print("the stage")
    stage()
    print(f"test_cluster_chunks: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
