"""fiber-cnn on a curated stage: the good units train, the messy units' spikes are explained.

The fixture is test_unmix's synthetic group (kept units A, B, C, a cell D with no cluster, a noise
cluster of known kinds).  On top of it a curator's pass: every third kept spike of A is moved into a
cluster M (a "messy" unit, really A), the .cli marks A and B good and M messy, and C is not marked.

Checked, without a net: the quality dot is Klusters' (waveformquality.h) -- 0 for a unit whose spikes
differ from their median by the background only, larger for two cells in one cluster, NaN under 30
spikes, the colours at the default thresholds; read_cli reads the .cli (comments, other groups, a v1
row); curation() gives train / explain / untouched from marks, ids, the dot and --explain-rest, a
mark wins over the dot, and it refuses a unit both training and explained, an unknown id, a quality
filter with no .cli, and nothing left to train; the command with --train-dot writes each unit's role,
dot and mark (--blocks past the end: no block runs, no net is trained).
With a net (the command, --train-quality good --explain-quality messy): only A and B are classes; M's
spikes are explained and >= 80 % named as A; units marked good and C keep every spike; in the
hierarchy the named M spikes are under the collision cluster, the rest stay in M.
NEGATIVE CONTROL: C, marked neither, is no class -- its spikes in the noise are named as a unit
<= 15 % of the time, and the manifest never names C.
--skip-rejected: after the curator deletes half the spikes the net named for A, a run on that stage
does not explain them again (listed in its .rejected.tsv; the count to explain drops by exactly them).
NEGATIVE CONTROL: --skip-rejected off explains them again.
Skipped when JAX / optax are not installed (pip install 'fiber-kit[cnn]').
"""
import csv
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from fiber_kit import fiber_cnn as fc             # noqa: E402
from fiber_kit import fiber_unmix as fu           # noqa: E402
from fiber_kit import neuro_io as nio             # noqa: E402
from test_deconv import NSAMP, PEAK, C        # noqa: E402
from test_unmix import A, B, CC, build            # noqa: E402

M = 7            # the messy unit: a third of A's spikes


def fuc_nest(par, chi):
    from fiber_kit import fiber_unmix_children as fuc
    return fuc.check_nesting(par, chi)


def main():
    ok = 0

    def check(name, cond):
        nonlocal ok
        assert cond, name
        ok += 1
        print(f"  ok  {name}")

    # ---- the quality dot, as Klusters computes it --------------------------------------------------
    rng = np.random.default_rng(5)
    t = np.arange(40)
    shape_a = -np.exp(-0.5 * ((t - 20) / 2.0) ** 2)[:, None] * np.array([400, 900, 500, 150])
    shape_b = -np.exp(-0.5 * ((t - 20) / 3.5) ** 2)[:, None] * np.array([900, 350, 150, 500])
    clean = shape_a + rng.normal(0, 20, (300, 40, 4))
    mixed = np.r_[shape_a + rng.normal(0, 20, (150, 40, 4)), shape_b + rng.normal(0, 20, (150, 40, 4))]
    v_clean, v_mixed = fc.residual_variance(clean), fc.residual_variance(mixed)
    check("the dot: ~0 for a unit whose spikes differ from their median by the background only",
          abs(v_clean) < 0.03)
    check("the dot: two cells in one cluster read far higher, past green", v_mixed > 0.12 and v_mixed > 100 * abs(v_clean))
    check("the dot: no value under 30 spikes", np.isnan(fc.residual_variance(clean[:29])))
    # the formula written out once more, as waveformquality.h states it (median of an even n: mean of the two middle)
    w = clean[:120].astype(float)
    e = np.r_[0:4, 36:40]
    want = ((((w[:, 4:36] - np.median(w[:, 4:36], 0)) ** 2).mean(0) - (w[:, e] ** 2).mean((0, 1))).sum()
            / (np.median(w[:, 4:36], 0) ** 2).sum())
    check("the dot: the header's formula (edge = a tenth of the window, background per channel)",
          np.isclose(fc.residual_variance(w), want))
    check("the dot's colours at Klusters' defaults",
          [fc.dot_colour(x) for x in (-0.01, 0.119, 0.12, 0.3, 0.52, float("nan"))]
          == ["green", "green", "yellow", "orange", "red", ""])

    # ---- the .cli and curation() --------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.cli")
        with open(p, "w") as f:
            f.write("# klusters units v2\n# group\tcluster\tstructure\ttype\tisolationDistance\tquality\tnotes\n"
                    "1\t2\tCA1\tpyramidal\t\tGood \t\n1\t3\t\t\t\tmessy\n2\t3\t\t\t\tgood\n1\t5\tCA1\tint\n"
                    "1\t6\t----\t----\t----\t----\t----\n")
        q = fc.read_cli(p, 1)
    check("read_cli: quality per cluster of the group, lower-cased; a row without one, or with an old merge's "
          "dashes, reads ''", q == {2: "good", 3: "messy", 5: "", 6: ""})
    clu = np.array([0, 1, 2, 2, 3, 4, 5, 6, 6])
    def cur(**kw):
        return fc.curation(clu, (0, 1), **kw)
    check("curation: nothing asked -> every kept unit trains", cur() == (None, (), ()))
    check("curation: good trains, messy is explained, the rest is left as it is",
          cur(quality=q, train_quality="good", explain_quality="messy") == ((2,), (3,), (4, 5, 6)))
    check("curation: only the messy named -> the rest trains", cur(quality=q, explain_quality="messy") == ((2, 4, 5, 6), (3,), ()))
    check("curation: ids and ranges, and --explain-rest", cur(train_ids="2,4-5", explain_rest=True) == ((2, 4, 5), (3, 6), ()))
    check("curation: the dot's picks train, a messy mark takes one out, a good mark adds one",
          cur(quality=q, dot_train={3, 4}, train_quality="good", explain_quality="messy") == ((2, 4), (3,), (5, 6)))
    for kw, why in ((dict(train_ids="2", explain_ids="2"), "both"), (dict(train_quality="good"), ".cli"),
                    (dict(explain_ids="9"), "not in the stage"), (dict(explain_ids="2-6"), "no cluster left")):
        try:
            cur(**kw)
            raised = ""
        except ValueError as e:
            raised = str(e)
        check(f"curation refuses: {why}", why in raised)

    # ---- --accept-p: confident answers straight onto their unit ----------------------------------------
    clu = np.array([5] * 600 + [6] * 40 + [1] * 6)
    n_ = len(clu)
    kind = np.zeros(n_, np.int8)
    k1_ = np.full(n_, -1)
    p1_ = np.full(n_, np.nan)
    e = np.arange(640, 646)                              # the six noise rows, explained
    kind[e] = [fc.ONE, fc.ONE, fc.COLLISION, fc.ONE, fc.SHADOW, fc.UNEXPLAINED]
    k1_[e] = [5, 5, 5, 6, -1, -1]
    p1_[e] = [0.95, 0.8, 0.92, 0.99, np.nan, np.nan]
    ua = dict(kind=kind, k1=k1_, p1=p1_)
    acc = fc.accepted(clu, ua, 0.9, 500)
    check("accepted(): p1 >= 0.9 on a unit of >= 500 spikes, one-unit and collision only",
          list(np.flatnonzero(acc)) == [640, 642])
    check("NEGATIVE CONTROL accepted(): --accept-p 0 accepts nothing; a small unit is never accepted",
          not fc.accepted(clu, ua, 0, 500).any() and not fc.accepted(clu, ua, 0.9, 500)[643])
    par, chi, clp, tab, P = fc.build_children(clu, ua, None, acc)
    kinds = {t[1]: t for t in tab}
    check("build_children with accept: the accepted rows are a child of their unit, the rest under the "
          "collision cluster as before",
          (par[[640, 642]] == 5).all() and (par[[641, 643, 644]] == P).all() and par[645] == 1
          and chi[640] != chi[642] and "one accepted" in kinds and "collision accepted" in kinds
          and clp[chi[640] - 1] == 5 and clp[chi[641] - 1] == P and fuc_nest(par, chi))
    check("build_children without accept: unchanged",
          np.array_equal(fc.build_children(clu, ua)[0], np.where(np.isin(kind, (fc.ONE, fc.COLLISION, fc.SHADOW)), P, clu)))

    # ---- overlapping blocks: the geometry ---------------------------------------------------------------
    plain = fc.block_windows(100, 30)
    check("block_windows without a step: the plain tiling, window = core",
          plain == [(0, 30, 0, 30), (30, 60, 30, 60), (60, 90, 60, 90), (90, 100, 90, 100)])
    ov = fc.block_windows(1000, 300, 100)
    cores = [(c0, c1) for c0, c1, _, _ in ov]
    check("block_windows with a step: the cores tile the recording in steps, each inside its window",
          cores == [(i * 100, (i + 1) * 100) for i in range(10)] and all(lo <= c0 and c1 <= hi for c0, c1, lo, hi in ov))
    check("block_windows: every window is the full length, centred on its core away from the ends, "
          "shifted inward at them",
          all(hi - lo == 300 for _, _, lo, hi in ov) and ov[4][2:] == (300, 600) and ov[0][2:] == (0, 300)
          and ov[-1][2:] == (700, 1000))
    t = np.arange(0, 1000, 7)
    centre = np.array([(lo + hi) / 2 for _, _, lo, hi in ov])
    own = np.array([next(i for i, (c0, c1, _, _) in enumerate(ov) if c0 <= x < c1) for x in t])
    mid = (t >= 150) & (t < 850)
    check("away from the ends a detection's net is the one centred nearest it (within half a step)",
          (np.abs(centre[own] - t)[mid] <= 50).all())
    check("NEGATIVE CONTROL: without overlap a detection can sit half a block from its net's centre",
          max(abs((lo + hi) / 2 - x) for x in t for c0, c1, lo, hi in fc.block_windows(1000, 300) if c0 <= x < c1) >= 140)

    # ---- a curated input: stale doubtful entries, and its own child layer ------------------------------
    from fiber_kit import fiber_doubtful as fdb
    from fiber_kit import fiber_unmix_children as fuc
    lab = np.array([5, 5, 5, 6, 6, 6, 6, 9])
    ent = {5: dict(kind="dirty", source=5, n=3), 6: dict(kind="cut", source=2, n=10),
           7: dict(kind="cut", source=2, n=4, level="child"), 8: dict(kind="small", source=8, n=2)}
    keep, stale = fdb.fresh(ent, lab)
    check("doubtful entries: kept when the cluster still holds its n spikes; a renumbered / edited id is stale; "
          "a child entry is kept; a gone cluster is dropped, not called stale", set(keep) == {5, 7} and stale == [6])
    clu = np.array([2, 2, 2, 2, 3, 3, 1, 1, 0])
    cin = np.array([20000, 20000, 20001, 20001, 10003, 10003, 10001, 10001, 10000])
    k = np.zeros(len(clu), np.int8)
    k1 = np.full(len(clu), -1)
    k[[1, 6]] = fc.ONE
    k1[[1, 6]] = 3
    k[7] = fc.UNEXPLAINED
    uu = dict(kind=k, k1=k1)
    par, chi, clp, tab, P = fc.build_children(clu, uu, cin)
    stay = k != fc.ONE
    check("a hierarchical input: kept and unexplained spikes keep their child; the explained go under the new "
          "parent as a child numbered above the input's", np.array_equal(chi[stay], cin[stay])
          and (par[~stay] == P).all() and tab[0][0] == 20002 and (chi[~stay] == 20002).all()
          and fuc.check_nesting(par, chi) and clp[20001 - 1] == 2 and clp[20002 - 1] == P)
    check("without the input's children every kept spike is its parent's self child (as before)",
          np.array_equal(fc.build_children(clu, uu)[1][stay], fuc.self_child(clu)[stay]))
    try:
        fc.build_children(clu, uu, np.where(np.arange(len(clu)) == 4, 20000, cin))
        bad = False
    except ValueError:
        bad = True
    check("NEGATIVE CONTROL: a .clc with a child in two parents is refused", bad)

    try:
        import jax  # noqa: F401
        import optax  # noqa: F401
    except ImportError:
        print(f"\ntest_cnn_curated: {ok} checks, 0 failed (the command SKIPPED: no jax / optax)")
        return

    # ---- the command ---------------------------------------------------------------------------------
    rng = np.random.default_rng(3)
    fil, res, clu0, truth = build(rng)
    o = np.argsort(res, kind="stable")
    res, clu0 = res[o], clu0[o]
    tk, tk1 = truth["kind"][o], truth["k1"][o]
    clu = clu0.copy()
    a_rows = np.flatnonzero(clu0 == A)
    clu[a_rows[::3]] = M
    is_m = clu == M
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "syn")
        fil.tofile(f"{base}.fil")
        res.astype(np.int64).tofile(f"{base}.res.1")
        nio.write_clu(base, 1, clu, variant="stderiv", tag="cur")
        spk = np.stack([fil[r - PEAK:r - PEAK + NSAMP] for r in res]).astype(np.int16)
        spk.tofile(f"{base}.spk.1")
        with open(f"{base}.yaml", "w") as f:
            f.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                    "spikeDetection:\n  channelGroups:\n"
                    "    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: 42\n      peakSampleIndex: 21\n"
                    "      nFeatures: 3\n")
        with open(nio.session_path(base, "cli", 1, variant="stderiv", tag="cur"), "w") as f:
            f.write("# klusters units v2\n"
                    f"1\t{A}\t\t\t\tgood\n1\t{B}\t\t\t\tgood\n1\t{M}\t\t\t\tmessy\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        cmd = [sys.executable, "-m", "fiber_kit.fiber_cnn", base, "1", "--clu-method", "stderiv", "--in", "cur",
               "--block-min", "3"]

        # the dot, from the command, with no net (no block runs)
        r = subprocess.run(cmd + ["--train-dot", "green", "--explain-quality", "messy", "--spk", f"{base}.spk.1",
                                  "--blocks", "50", "--out-tag", "dot", "--block-step", "1"],
                           capture_output=True, text=True, env=env, timeout=600)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-3000:])
        check("fiber-cnn --train-dot exits 0; --block-step 1 with --block-min 3 is logged as overlapping blocks",
              r.returncode == 0 and "overlapping blocks" in r.stdout + r.stderr and "each net trained on the 3 min" in r.stdout + r.stderr)
        with open(f"{base}.cnn.stderiv.1.dot.curation.tsv") as fh:
            rows = {int(x["cluster"]): x for x in csv.DictReader(fh, delimiter="\t")}
        dots = fc.cluster_dots(spk.reshape(-1, NSAMP, C), clu, (A, B, CC, M))
        check("the curation table: each unit's dot as cluster_dots() gives it, its mark, and its role "
              "(green trains unless marked messy)",
              set(rows) == {A, B, CC, M}
              and all(np.isclose(float(rows[c]["dot"]), dots[c][0], atol=1e-4) and rows[c]["colour"] == dots[c][1]
                      for c in rows)
              and rows[M]["quality"] == "messy" and rows[M]["role"] == "explain"
              and all(rows[c]["role"] == ("train" if dots[c][1] == "green" else "untouched") for c in (A, B, CC)))

        # --auto-quality on a stage with no .cli: green trains, the rest is explained
        mix = clu.copy()
        mix[mix == CC] = B                                   # two cells in one cluster: not green
        nio.write_clu(base, 1, mix, variant="stderiv", tag="nocli")
        cmd2 = [x if x != "cur" else "nocli" for x in cmd]
        # (the synthetic units' dots sit below 0, the mixed one highest: a yellow level between them)
        mv = fc.cluster_dots(spk.reshape(-1, NSAMP, C), mix, (A, B, M))
        cut_at = (max(mv[A][0], mv[M][0]) + mv[B][0]) / 2
        r = subprocess.run(cmd2 + ["--auto-quality", "--train-quality", "good", "--spk", f"{base}.spk.1",
                                   f"--dot-levels={cut_at:.4f},5,10",
                                   "--blocks", "50", "--out-tag", "auto"], capture_output=True, text=True, env=env, timeout=600)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-3000:])
        with open(f"{base}.cnn.stderiv.1.auto.curation.tsv") as fh:
            rows = {int(x["cluster"]): x for x in csv.DictReader(fh, delimiter="\t")}
        check("--auto-quality with no .cli: green units train, the rest (B+C in one cluster) is explained; the "
              "quality filter is ignored with a note",
              r.returncode == 0 and "ignored, the dot decides" in r.stdout + r.stderr
              and rows[B]["colour"] != "green" and rows[B]["role"] == "explain"
              and all(rows[c]["role"] == "train" for c in rows if rows[c]["colour"] == "green") and rows[A]["role"] == "train")
        r = subprocess.run(cmd2 + ["--train-quality", "good", "--blocks", "50", "--out-tag", "noq"],
                           capture_output=True, text=True, env=env, timeout=600)
        check("NEGATIVE CONTROL: a quality filter with no .cli and no dot is still refused",
              r.returncode != 0 and "need the stage's .cli" in r.stdout + r.stderr)

        # the net, on the marks
        r = subprocess.run(cmd + ["--train-quality", "good", "--explain-quality", "messy", "--steps", "800",
                                  "--width", "32"], capture_output=True, text=True, env=env, timeout=1800)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-3000:])
        check("fiber-cnn --train-quality good --explain-quality messy exits 0", r.returncode == 0)
        print("      " + "\n      ".join(l for l in r.stderr.splitlines() + r.stdout.splitlines() if "curated" in l or "classes from" in l))
        check("two classes: the units marked good", "2 classes from" in r.stdout + r.stderr)
        _, new = nio.read_clu_file(f"{base}.clu.stderiv.1.cur_cnn")
        u = {}
        with open(f"{base}.cnn.stderiv.1.cur_cnn.tsv") as fh:
            man = list(csv.DictReader(fh, delimiter="\t"))
        kind = np.zeros(len(res), np.int8)
        k1 = np.full(len(res), -1)
        names = set()
        for x in man:
            i = int(x["row"])
            kind[i] = {v: k for k, v in fc.KIND_NAMES.items()}[x["kind"]]
            k1[i] = int(x["k1"]) if x["k1"] else -1
            names |= {int(x[f"k{j}"]) for j in (1, 2, 3) if x[f"k{j}"]}
        u = dict(kind=kind, k1=k1)
        check("the messy unit's spikes and the noise are explained, nothing else",
              np.array_equal(kind != fc.NONE, is_m | (clu == 1)))
        named_a = float(((kind == fc.ONE) & (k1 == A))[is_m].mean())
        print(f"      M's spikes named as one A: {named_a:.1%}")
        check("M's spikes: >= 80 % named as one spike of A", named_a >= 0.80)
        check("units marked good and the unmarked C keep every spike",
              all((new[clu == c] == c).all() for c in (A, B, CC)))
        c_one = (tk == fu.ONE) & (tk1 == CC) & (clu == 1)
        c_named = float(np.isin(kind[c_one], (fc.ONE, fc.COLLISION)).mean())
        print(f"      C's spikes in the noise named as a unit: {c_named:.1%} of {int(c_one.sum())}")
        check("NEGATIVE CONTROL: C, marked neither, is no class -- never named, its noise spikes named <= 15 %",
              CC not in names and c_one.sum() >= 30 and c_named <= 0.15)
        hp = {t_: nio.read_clu_file(f"{base}.{t_}.stderiv.1.cur_cnn_h")[1] for t_ in ("clu", "clc", "clp")}
        parent, child, clp, table, P = fc.build_children(clu, u)
        expl = np.isin(kind, (fc.ONE, fc.COLLISION, fc.SHADOW))
        check("hierarchy: the named M spikes under the collision cluster, the rest stay in M",
              np.array_equal(hp["clu"], parent) and (parent[is_m & expl] == P).all()
              and (parent[is_m & ~expl] == M).all() and any(k == A and kd == "one" for _, kd, k, _ in table))

        # the curator deletes half of what the net named for A; the next round does not explain those again
        named = np.flatnonzero((kind == fc.ONE) & (k1 == A))
        gone = named[::2]
        cur2 = new.copy()
        cur2[gone] = 0
        nio.write_clu(base, 1, cur2, variant="stderiv", tag="cur_cnn_h")
        cmd3 = [x if x != "cur" else "cur_cnn_h" for x in cmd] + ["--blocks", "50"]
        import re
        todo_of = lambda out: int(re.search(r"([\d,]+) to explain \|", out).group(1).replace(",", ""))  # noqa: E731
        r = subprocess.run(cmd3 + ["--out-tag", "r2"], capture_output=True, text=True, env=env, timeout=600)
        r_off = subprocess.run(cmd3 + ["--out-tag", "r2off", "--skip-rejected", "off"], capture_output=True,
                               text=True, env=env, timeout=600)
        out, out_off = r.stdout + r.stderr, r_off.stdout + r_off.stderr
        if r.returncode != 0:
            print(out[-3000:])
        with open(f"{base}.cnn.stderiv.1.r2.rejected.tsv") as fh:
            rj = sorted(int(x["row"]) for x in csv.DictReader(fh, delimiter="\t"))
        check("--skip-rejected (default): the stage cur_cnn_h is read against the run cur_cnn; the spikes it named "
              f"and the curator deleted ({gone.size}) are turned down, listed in r2.rejected.tsv, and not explained "
              "-- the count to explain drops by exactly them",
              r.returncode == 0 and f"{gone.size:,} of its" in out and rj == sorted(gone.tolist())
              and todo_of(out_off) - todo_of(out) == gone.size)
        check("NEGATIVE CONTROL: --skip-rejected off explains them again and names no turned-down spike",
              r_off.returncode == 0 and "turned down, not explained" not in out_off)
    print(f"\ntest_cnn_curated: {ok} checks, 0 failed")


if __name__ == "__main__":
    main()
