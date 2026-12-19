"""fiber-cnn --tidy: Klusters' Split Off Spurious Spikes and Strip Residual Outliers in the loop.

Checked, without a net:
  fiber_corecut.residual_outliers -- the port of KlustersDoc::detectResidualOutliers (self template):
    on a seeded mixture (400 spikes of one cell, 40 of another, 10 of noise) it flags exactly what the
    C++ flags (a harness built from klustersdoc_strip.cpp's own functions, 2026-12-05: 54 spikes, row
    indices summing to 10525) -- every intruder and every noise window; the C++ agreed spike for spike
    on ten 0316 group 7 units too (6555 / 61938 of unit 72);
    a chunk short of min_spikes borrows its neighbours and is still scored;
    NEGATIVE CONTROLS: under min_spikes, or with both tails off, nothing is flagged.
  tidy_units: codes 1 (past the core cut) / 2 (a residual outlier only) per row, counts per unit.
  build_children with tidy: an unexplained tidied spike stays under its unit as a 'spurious' / 'outlier'
    child; an explained one goes where any explained spike goes.
With a net (the command, --tidy both on test_unmix's group):
  exits 0; the .tidy.tsv adds up (core + residual = vouched + one + collision + shadow + unexplained per
  unit); a tidied spike named as its own unit stays in its cluster; the hierarchy nests and its
  spurious / outlier children sit under their unit.
Skipped without JAX / optax for the command part.
"""
import csv
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from fiber_kit import fiber_cnn as fc               # noqa: E402
from fiber_kit import fiber_corecut as fcc          # noqa: E402
from fiber_kit import fiber_unmix_children as fuc   # noqa: E402
from fiber_kit import neuro_io as nio               # noqa: E402


def main():
    ok = 0

    def check(name, cond):
        nonlocal ok
        assert cond, name
        ok += 1
        print(f"  ok  {name}")

    rng = np.random.default_rng(11)
    t = np.arange(42)
    A = -np.exp(-0.5 * ((t - 20) / 2.0) ** 2)[:, None] * np.array([300, 900, 500, 150, 80, 40, 20, 10])
    B = -np.exp(-0.5 * ((t - 21) / 3.0) ** 2)[:, None] * np.array([50, 200, 700, 800, 300, 100, 40, 20])
    W = np.r_[A[None] * rng.uniform(0.85, 1.15, (400, 1, 1)) + rng.normal(0, 25, (400, 42, 8)),
              B[None] + rng.normal(0, 25, (40, 42, 8)), rng.normal(0, 25, (10, 42, 8))].astype(np.float32)
    perm = rng.permutation(len(W))
    W = W[perm]
    truth = perm >= 400                                    # the intruders and the noise windows
    f, cnt = fcc.residual_outliers(W)
    check("residual_outliers == Klusters' C++ on the seeded mixture: 54 flagged, row indices summing to 10525",
          int(f.sum()) == 54 and int(np.flatnonzero(f).sum()) == 10525)
    check("... every intruder and noise window is flagged; the noise windows as no-gain",
          f[truth].all() and cnt["no_gain"] == 10)
    ch = np.where(np.arange(len(W)) < 20, 0, 1)            # chunk 0: 20 spikes, under min_spikes 40
    f2, _ = fcc.residual_outliers(W, chunk=ch)
    check("a chunk short of min_spikes borrows its neighbour and is scored (its intruders flagged)",
          truth[:20].any() and f2[:20][truth[:20]].all())
    check("NEGATIVE CONTROL: under min_spikes, or both tails off, nothing is flagged",
          not fcc.residual_outliers(W[:39])[0].any() and not fcc.residual_outliers(W, k_on=0, k_off=0)[0].any())

    clu = np.r_[np.full(450, 5), np.full(30, 1)]
    spk = np.r_[W, rng.normal(0, 25, (30, 42, 8)).astype(np.float32)]
    res = np.arange(len(clu)) * 1000
    code, per = fc.tidy_units(spk, clu, [5], res, 10 ** 9, 32552.0, how="resid", k=3.0)
    check("tidy_units resid: code 2 on exactly the flagged spikes of the unit, counted per unit",
          np.array_equal(code[:450] == 2, f) and per == {5: (0, 54)} and not code[450:].any())
    code_c, per_c = fc.tidy_units(spk, clu, [5], res, 10 ** 9, 32552.0, how="core")
    keep = fcc.analyse(W, 32552.0)["keep"]
    check("tidy_units core: code 1 on the spikes past Klusters' core cut",
          np.array_equal(code_c[:450] == 1, ~keep) and per_c[5][0] == int((~keep).sum()))

    kind = np.zeros(len(clu), np.int8)
    k1 = np.full(len(clu), -1)
    p1 = np.full(len(clu), np.nan)
    fl = np.flatnonzero(code == 2)
    kind[fl[:10]] = fc.UNEXPLAINED
    kind[fl[10:12]] = fc.ONE
    k1[fl[10:12]] = 9
    uu = dict(kind=kind, k1=k1, p1=p1)
    tid = np.where(kind == fc.UNEXPLAINED, code, 0)
    par, chi, clp, tab, P = fc.build_children(clu, uu, None, None, tid)
    names = {r[1]: r for r in tab}
    check("build_children with tidy: unexplained tidied spikes are an 'outlier' child of their unit; the "
          "explained ones go under the collision cluster",
          (par[fl[:10]] == 5).all() and len(set(chi[fl[:10]])) == 1 and names["outlier"][2] == 5
          and clp[chi[fl[0]] - 1] == 5 and (par[fl[10:12]] == P).all() and fuc.check_nesting(par, chi))

    try:
        import jax  # noqa: F401
        import optax  # noqa: F401
    except ImportError:
        print(f"\ntest_cnn_tidy: {ok} checks, 0 failed (the command SKIPPED: no jax / optax)")
        return
    from test_deconv import NSAMP, PEAK                    # noqa: E402
    from test_unmix import build                           # noqa: E402
    fil, res, clu, _ = build(np.random.default_rng(3))
    o = np.argsort(res, kind="stable")
    res, clu = res[o], clu[o]
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "syn")
        fil.tofile(f"{base}.fil")
        res.astype(np.int64).tofile(f"{base}.res.1")
        nio.write_clu(base, 1, clu, variant="stderiv", tag="cur")
        np.stack([fil[r - PEAK:r - PEAK + NSAMP] for r in res]).astype(np.int16).tofile(f"{base}.spk.1")
        with open(f"{base}.yaml", "w") as fh:
            fh.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                     "spikeDetection:\n  channelGroups:\n"
                     "    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: 42\n      peakSampleIndex: 21\n"
                     "      nFeatures: 3\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cnn", base, "1", "--clu-method", "stderiv",
                            "--in", "cur", "--block-min", "3", "--tidy", "both", "--spk", f"{base}.spk.1",
                            "--steps", "600", "--width", "32"], capture_output=True, text=True, env=env, timeout=1800)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-3000:])
        check("fiber-cnn --tidy both exits 0 and logs what it took out", r.returncode == 0
              and "[cnn] tidy (both" in r.stdout + r.stderr)
        with open(f"{base}.cnn.stderiv.1.cur_cnn.tidy.tsv") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        check("the .tidy.tsv adds up per unit: core + residual = vouched + one + collision + shadow + unexplained",
              rows and all(int(x["core_cut"]) + int(x["residual"]) == sum(int(x[k]) for k in
                           ("vouched", "one", "collision", "shadow", "unexplained")) for x in rows))
        _, new = nio.read_clu_file(f"{base}.clu.stderiv.1.cur_cnn")
        man = {int(x["row"]) for x in csv.DictReader(Path(f"{base}.cnn.stderiv.1.cur_cnn.tsv").read_text().splitlines(), delimiter="\t")}
        units = {int(x["cluster"]) for x in rows}
        stay = np.isin(clu, list(units)) & ~np.isin(np.arange(len(clu)), list(man))
        check("every unit spike not in the manifest (kept, or tidied and named as its own unit) keeps its cluster",
              np.array_equal(np.asarray(new)[stay], clu[stay]))
        hp = {t_: np.asarray(nio.read_clu_file(f"{base}.{t_}.stderiv.1.cur_cnn_h")[1]) for t_ in ("clu", "clc")}
        ct = list(csv.DictReader(Path(f"{base}.cnn.stderiv.1.cur_cnn_h.children.tsv").read_text().splitlines(), delimiter="\t"))
        tidy_children = [x for x in ct if x["kind"] in ("spurious", "outlier")]
        check("the hierarchy nests; spurious / outlier children sit under their unit",
              fuc.check_nesting(hp["clu"], hp["clc"])
              and all(x["parent"] == x["unit"] and int(x["unit"]) in units for x in tidy_children))
    print(f"\ntest_cnn_tidy: {ok} checks, 0 failed")


if __name__ == "__main__":
    main()
