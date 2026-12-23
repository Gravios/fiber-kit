"""The sort by place (morpho_clu, 0.129.0): <base>.clu.<m>.<g>.morpho and .morpho-<stage>.

Synthetic sort: cluster 2 has two atoms fitted 3 um apart (one place) and one 40 um away (a
second cell); cluster 3 is one atom at cluster 2's first place (the same cell, split by the
sorter); cluster 4 fits poorly as a whole and has an atom with a poor fit and one too small to have a
row of its own (it takes the cluster's);
cluster 5 is the same place as cluster 2 but four times smaller (another cell); clusters 0 and 1
hold noise.  Checks:
  * .morpho joins 2's near atoms with cluster 3, keeps 2's far atom apart, keeps cluster 5 apart
    (size), puts 4's unfitted atoms in one cluster of their own and leaves 0 and 1 alone;
  * the intersection splits 2 by place and merges nothing: every cell lies in one cluster of the
    sort and in one of .morpho, and is the pair of them;
  * the .clc is the sort's atoms, the .clp describes the .clu, both triplets read back;
  * a spike-free atom id, a sidecar of another sort (no columns), a .clc of the wrong length;
  * negative controls: --tol 1 keeps 2's near atoms apart; --place-amp-tol 5 joins cluster 5;
    --place-max-rmse 1 places cluster 4's poor atom; the stage writes the files with FK_MORPHO_CLU
    and not without (the last part runs in test_morpho_stages' session).
"""
import io
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import morpho_clu as mcl, neuro_io as nio      # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


HEAD = "cluster\tatom\tchunk\tn\tmorphology\trot\tdepth\tlateral\trmse\tfloor\tx\tamp_ratio\n"


def row(c, a, n, d, lat, x, rmse=0.03, amp=1.0):
    return f"{c}\t{a}\t-1\t{n}\tm\t0\t{d}\t{lat}\t{rmse}\t0\t{x}\t{amp}\n"


def main():
    # atoms: 2 -> 11, 12 (one place), 13 (40 um away); 3 -> 21 (2's place); 4 -> 31 (poor), 32 (tiny);
    # 5 -> 41 (2's place, a quarter of the size); noise 0 -> 1, 1 -> 2
    plan = [(0, 1, 50), (1, 2, 80), (2, 11, 400), (2, 12, 300), (2, 13, 200), (3, 21, 250), (4, 31, 300),
            (4, 32, 20), (5, 41, 260)]
    rng = np.random.default_rng(3)
    clu = np.concatenate([np.full(n, c) for c, a, n in plan]); clc = np.concatenate([np.full(n, a) for c, a, n in plan])
    p = rng.permutation(len(clu)); clu, clc = clu[p], clc[p]
    side = ("# positions\n" + HEAD + row(2, -1, 900, 52, 20, 30) + row(2, 11, 400, 50, 20, 30) + row(2, 12, 300, 52, 22, 30)
            + row(2, 13, 200, 90, 20, 30) + row(3, -1, 250, 51, 21, 32) + row(3, 21, 250, 51, 21, 32)
            + row(4, -1, 320, 70, 40, -20, rmse=0.09) + row(4, 31, 300, 10, 10, 0, rmse=0.12)
            + row(5, -1, 260, 51, 20, 30, amp=0.25) + row(5, 41, 260, 51, 20, 30, amp=0.25)
            + row(1, -1, 80, 60, 30, 0, rmse=0.2))
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "s-e")
        nio.write_clu(base, 3, clu, variant="stderiv", tag="fc_cluster")
        nio.write_clu_file(nio.session_path(base, "clc", 3, variant="stderiv", tag="fc_cluster"), clc)
        cpos = nio.session_path(base, "fk-cpos", 3, variant="stderiv", tag="fc_cluster")
        with open(cpos, "w") as fh:
            fh.write(side)
        log = io.StringIO()
        mcl.run(base, 3, "stderiv", "fc_cluster", cpos, log=lambda s: log.write(s + "\n"))
        rd = lambda t, k="clu": np.asarray(nio.read_clu_file(nio.session_path(base, k, 3, variant="stderiv", tag=t))[1])  # noqa: E731
        m, it = rd("morpho"), rd("morpho-fc_cluster")
        at = lambda a: set(np.unique(m[clc == a]).tolist())   # noqa: E731
        check(len(m) == len(clu) and len(it) == len(clu), "both sorts have one id per spike")
        check(at(11) == at(12) == at(21) and len(at(11)) == 1, "2's two near atoms and cluster 3 are one place")
        check(at(13) != at(11), "2's far atom is a place of its own")
        check(at(41) != at(11), "cluster 5, at the same place but a quarter of the size, is another cell")
        check(at(31) == at(32) and at(31) != at(11) and min(at(31)) > max(at(11) | at(13) | at(41)),
              "4's unfitted atoms (a poor fit, one too small for a row) are one cluster, after the places")
        check(set(m[clu == 0].tolist()) == {0} and set(m[clu == 1].tolist()) == {1}, "clusters 0 and 1 stay 0 and 1")
        cells = set(zip(clu.tolist(), m.tolist()))
        refine = all(len(set(clu[it == k].tolist())) == 1 and len(set(m[it == k].tolist())) == 1 for k in np.unique(it))
        check(refine and len(np.unique(it)) == len(cells), "the intersection is the (cluster, place) pairs: it splits, merges nothing")
        check(len(set(it[clu == 2].tolist())) == 2 and len(set(it[clu == 3].tolist())) == 1,
              "cluster 2 splits in two cells there; cluster 3 stays one")
        for t in ("morpho", "morpho-fc_cluster"):
            u, c, pp = rd(t), rd(t, "clc"), rd(t, "clp")
            check(np.array_equal(c, clc) and np.array_equal(pp[c[c >= 1] - 1], u[c >= 1]), f"{t}: .clc = the sort's atoms, .clp describes the .clu")
        with open(nio.session_path(base, "morpho-clu", 3, variant="stderiv", tag="fc_cluster") + ".tsv") as fh:
            tab = fh.read()
        check("\nplace\t" in tab and "\nunfit\t" in tab and "\ncell\t" in tab and "2:700,3:250" in tab, "the table lists places, unfitted clusters and cells")
        check("one place, several clusters" in log.getvalue() and "cluster 2:" in log.getvalue(), "the run names shared places and split clusters")
        res = mcl.build(clu, clc, mcl.read_cpos(cpos))
        ids, big = mcl.merged_places(res)
        joined = sorted(set(np.unique(m[(clu == 2) | (clu == 3)]).tolist()) & set(np.unique(m[clu == 3]).tolist()))
        check(ids == joined and big == [], "merged_places: the place that joined clusters 2 and 3 (the one a realign must align)")
        ids, big = mcl.merged_places(res, max_n=100)
        check(ids == [] and big == joined, "merged_places: with a max_n, a larger cluster is left out and listed")
        # negative controls
        r = mcl.build(clu, clc, mcl.read_cpos(cpos), tol=1.0)
        a2 = lambda r, a: set(np.unique(r["morpho"][clc == a]).tolist())  # noqa: E731
        check(a2(r, 11) != a2(r, 12), "--tol 1: 2's near atoms (3 um apart) are two places")
        r = mcl.build(clu, clc, mcl.read_cpos(cpos), amp_tol=5.0)
        check(a2(r, 41) == a2(r, 11), "--place-amp-tol 5: cluster 5 joins the place")
        r = mcl.build(clu, clc, mcl.read_cpos(cpos), max_rmse=1.0)
        check(a2(r, 31) != a2(r, 32) and r["n_unfit"] == 0, "--place-max-rmse 1: the poor atom is placed, the tiny one takes its cluster's row")
        # a reserved cluster (collided spikes that fit no unit) is no unit: its id stays; atoms 51, 52 are new
        for rid, kept in ((16777215, True), (9, False)):
            c2 = np.r_[clu, np.full(60, rid)]; k2 = np.r_[clc, np.full(40, 51), np.full(20, 52)]
            r = mcl.build(c2, k2, mcl.read_cpos(cpos))
            new = [set(np.unique(r[k][-60:]).tolist()) for k in ("morpho", "inter")]
            same = np.array_equal(r["morpho"][:-60], res["morpho"]) and np.array_equal(r["inter"][:-60], res["inter"])
            if kept:
                check(new == [{rid}, {rid}] and same and len(r["places"]) == len(res["places"]) and
                      len(r["cells"]) == len(res["cells"]), "a reserved cluster keeps its id in both sorts and is in no table")
            else:
                check(new[0] != {rid} and len(r["places"]) == len(res["places"]) + 1,
                      "NEGATIVE CONTROL: under id 9 the same spikes are an unplaced cluster")
        # errors
        bad = os.path.join(tmp, "bad.tsv")
        with open(bad, "w") as fh:
            fh.write("cluster\tn\n2\t5\n")
        try:
            mcl.read_cpos(bad); ok = False
        except mcl.MorphoCluError as e:
            ok = "not a fiber-morpho localize sidecar" in str(e)
        check(ok, "a file that is no sidecar is refused")
        try:
            mcl.build(clu, clc[:-1], mcl.read_cpos(cpos)); ok = False
        except mcl.MorphoCluError:
            ok = True
        check(ok, "a .clc of another length is refused")
        try:
            mcl.clp_for(np.array([1, 1, 2]), np.array([2, 3, 2])); ok = False
        except mcl.MorphoCluError:
            ok = True
        check(ok, "an atom spread over two clusters has no .clp")
        check(np.array_equal(mcl.clp_for(np.array([1, 3]), np.array([2, 4])), [2, 0, 4]), "an atom id no spike has gets 0 in the .clp")
        env = dict(os.environ, PYTHONPATH=SRC)
        p = subprocess.run([sys.executable, "-m", "fiber_kit.morpho_study", "clu", "--base", base, "--group", "3", "--out", "byplace"],
                           env=env, capture_output=True, text=True)
        check(p.returncode == 0 and os.path.exists(nio.session_path(base, "clu", 3, variant="stderiv", tag="byplace-fc_cluster")),
              "fiber-morpho clu --out byplace writes .byplace and .byplace-fc_cluster")
    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
