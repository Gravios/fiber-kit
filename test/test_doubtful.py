"""The doubtful list (fiber_doubtful) through the merge, fiber-unmix and the hierarchy step.

MERGE.  Unit A in two fragments (clusters 2 and 3), unit B apart (4).  fiber-xcorr-merge merges 2 and 3
when nothing is listed; with 3 listed as doubtful it leaves 3 alone and writes the list for its output
stage, a cut cluster's source sent through the merge (a cut of 3's partner follows it).

UNMIX.  test_unmix's synthetic group (three kept units A, B, C on a real .fil; cell D has no cluster).
Its noise rows are split up: the `one` rows (spikes of A/B/C the sort left out) become doubtful
cluster 50 (dirty), the rows of D alone become cut cluster 51 (cut from A).  Some D rows stay in
cluster 0, half of them marked as flagged collisions (mask value 2), half as artefacts (1).
  * 50 and 51 give no template: the kept units are A, B, C only;
  * cluster 50's rows are explained: >= 90 % leave it for their unit;
  * cluster 51's rows (nothing explains D) stay in 51: >= 90 %;
  * the flagged collisions left in cluster 0 go to one new cluster; the artefacts stay in 0;
  * the list is written for the output stage, with what is left in each.
HIERARCHY.  fiber-unmix-children puts cut cluster 51 under A as a child of its own (>= 20000, A's
self child untouched), keeps dirty 50 a parent, and lists the cut as a child entry.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from fiber_kit import fiber_doubtful as fdb          # noqa: E402
from fiber_kit import fiber_unmix as fu              # noqa: E402
from fiber_kit import fiber_unmix_children as fuc    # noqa: E402
from fiber_kit import neuro_io as nio                # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def env():
    e = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    e["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), e.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return e


def merge_part(td):
    rng = np.random.default_rng(4)
    T, C, PK = 32, 4, 16
    t = np.arange(T)

    def unit(foot):
        return -np.exp(-0.5 * ((t - (PK - 1)) / 1.4) ** 2)[:, None] * np.asarray(foot)[None, :] * 1500
    A, B = unit([1.0, 0.6, 0.3, 0.1]), unit([0.1, 0.3, 0.6, 1.0])
    W, ids = [], []
    for lab, tm, n in ((2, A, 300), (3, A, 300), (4, B, 300), (5, A, 120)):
        for _ in range(n):
            W.append(np.roll(tm, int(rng.integers(-3, 4)), axis=0) + rng.normal(0, 60, (T, C))); ids.append(lab)
    spk = np.clip(np.rint(np.array(W)), -32768, 32767).astype(np.int16); ids = np.array(ids)
    res = np.sort(rng.choice(np.arange(10 ** 7), ids.size, replace=False))
    base = os.path.join(td, "m")
    res.tofile(f"{base}.res.1"); spk.tofile(f"{base}.spk.standard.1")
    nio.write_clu(base, 1, ids, variant="standard", tag="in")
    with open(f"{base}.yaml", "w") as f:
        f.write("acquisitionSystem: {nChannels: 4, samplingRate: 32552, nBits: 16}\n"
                "spikeDetection:\n  channelGroups:\n"
                f"    - channels: [0,1,2,3]\n      nSamples: {T}\n      peakSampleIndex: {PK}\n      nFeatures: 3\n")

    def run(out):
        return subprocess.run([sys.executable, "-m", "fiber_kit.fiber_xcorr_merge", base, "1", "--clu-method", "standard",
                               "--clu-stage", "in", "--out-stage", out, "--cos-thr", "0.96", "--emit-drift", "0"],
                              capture_output=True, text=True, env=env(), timeout=900)
    r = run("plain")
    if r.returncode:
        print((r.stdout + r.stderr)[-2000:])
    _, g = nio.read_clu_file(f"{base}.clu.standard.1.plain")
    check(r.returncode == 0 and g[ids == 2][0] == g[ids == 3][0] == g[ids == 5][0],
          "no list: the merge joins A's fragments (2, 3 and 5)")
    # 3 doubtful (dirty), 5 a cut of 2
    fdb.write(base, 1, "standard", "in", [dict(cluster=3, kind="dirty", source=3, n=300),
                                          dict(cluster=5, kind="cut", source=2, n=120)])
    r = run("dbt")
    if r.returncode:
        print((r.stdout + r.stderr)[-2000:])
    _, g = nio.read_clu_file(f"{base}.clu.standard.1.dbt")
    check(r.returncode == 0 and (g[ids == 3] == 3).all() and (g[ids == 5] == 5).all(),
          "with the list: the doubtful clusters 3 and 5 pass through unmerged")
    out = fdb.read(base, 1, "standard", "dbt")
    check(out is not None and set(out) == {3, 5} and out[5]["source"] == int(g[ids == 2][0]),
          "the list is written for the output stage, the cut's source sent through the merge")
    r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_xcorr_merge", base, "1", "--clu-method", "standard",
                        "--clu-stage", "in", "--out-stage", "all", "--cos-thr", "0.96", "--emit-drift", "0",
                        "--merge-doubtful"], capture_output=True, text=True, env=env(), timeout=900)
    _, g = nio.read_clu_file(f"{base}.clu.standard.1.all")
    check(r.returncode == 0 and g[ids == 2][0] == g[ids == 3][0], "--merge-doubtful merges them as before")
    # one clean unit left, the rest doubtful: nothing to merge.  Both merges stopped the group
    # (exit 1, "too few clusters to merge"; a whole session's sort failed on it, 2026-12-11)
    fdb.write(base, 1, "standard", "in", [dict(cluster=c, kind="dirty", source=c, n=int((ids == c).sum()))
                                          for c in (3, 4, 5)])
    for mod, out in (("fiber_xcorr_merge", "one"), ("fiber_residual_merge", "one_rsm")):
        r = subprocess.run([sys.executable, "-m", f"fiber_kit.{mod}", base, "1", "--clu-method", "standard",
                            "--clu-stage", "in", "--out-stage", out, "--emit-drift", "0"],
                           capture_output=True, text=True, env=env(), timeout=900)
        ok = os.path.exists(f"{base}.clu.standard.1.{out}")
        g = nio.read_clu_file(f"{base}.clu.standard.1.{out}")[1] if ok else None
        check(r.returncode == 0 and ok and (np.asarray(g) == ids).all() and "passes through unchanged" in r.stdout
              and set(fdb.read(base, 1, "standard", out) or {}) == {3, 4, 5},
              f"{mod}: one clean unit and nothing to merge: the clustering and the doubtful list pass through, exit 0"
              + ("" if r.returncode == 0 else "  " + (r.stdout + r.stderr)[-300:]))


def unmix_part(td):
    import test_unmix as tu
    rng = np.random.default_rng(3)
    fil, res, clu, truth = tu.build(rng)
    kind = truth["kind"]
    clu = clu.copy()
    one = (clu == 1) & (kind == fu.ONE)
    dees = np.flatnonzero((clu == 1) & (kind == fu.UNEXPLAINED))
    to51, to0 = dees[: len(dees) // 2], dees[len(dees) // 2:]
    clu[one] = 50
    clu[to51] = 51
    clu[to0] = 0
    mask = np.zeros(clu.size, np.int64)
    coll0, art0 = to0[::2], to0[1::2]
    mask[coll0] = 2; mask[art0] = 1
    base = os.path.join(td, "u")
    fil.tofile(f"{base}.fil"); res.tofile(f"{base}.res.1")
    nio.write_clu(base, 1, clu, variant="stderiv", tag="xcm")
    nio.write_clu(base, 1, mask, variant="standard", tag="artifact")
    fdb.write(base, 1, "stderiv", "xcm", [dict(cluster=50, kind="dirty", source=50, n=int(one.sum())),
                                          dict(cluster=51, kind="cut", source=tu.A, n=int(to51.size))])
    with open(f"{base}.yaml", "w") as f:
        f.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                "spikeDetection:\n  channelGroups:\n"
                f"    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: {tu.NSAMP}\n      peakSampleIndex: {tu.PEAK}\n"
                "      nFeatures: 3\n")
    r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_unmix", base, "1", "--clu-method", "stderiv",
                        "--clu-stage", "xcm", "--block-min", "1", "--eap", "off", "--spkc", "0", "--children", "1"],
                       capture_output=True, text=True, env=env(), timeout=1800)
    if r.returncode:
        print((r.stdout + r.stderr)[-3000:])
    check(r.returncode == 0, "fiber-unmix (and the hierarchy step) exit 0")
    log = r.stderr
    check("in 3 kept units" in log and "2 doubtful clusters" in log,
          "the doubtful clusters give no template: 3 kept units (A, B, C)")
    _, g = nio.read_clu_file(f"{base}.clu.stderiv.1.xcm_unmix")
    left50 = float((g[one] == 50).mean())
    check(left50 <= 0.10, f"dirty 50's spikes of kept units are explained: {1 - left50:.0%} left it")
    kept51 = float((g[to51] == 51).mean())
    check(kept51 >= 0.90, f"cut 51's unexplained spikes (cell D) stay in 51: {kept51:.0%}")
    new_c = np.unique(g[coll0])
    check(new_c.size == 1 and new_c[0] > 51 and (g[art0] == 0).all(),
          f"flagged collisions left in cluster 0 -> cluster {new_c.tolist()}; the artefacts stay in 0")
    lst = fdb.read(base, 1, "stderiv", "xcm_unmix")
    check(lst is not None and 51 in lst and lst[51]["n"] == int((g == 51).sum()),
          "the list is written for the unmix stage with what is left in each")
    # hierarchy
    _, par = nio.read_clu_file(f"{base}.clu.stderiv.1.xcm_unmix_h")
    _, chi = nio.read_clu_file(f"{base}.clc.stderiv.1.xcm_unmix_h")
    rows51 = g == 51
    check((par[rows51] == tu.A).all() and np.unique(chi[rows51]).size == 1 and chi[rows51][0] >= fuc.FREE_CHILD_BASE,
          "the cut cluster is a child of its own under the cluster it was cut from (A)")
    own_a = (g == tu.A)
    check((chi[own_a] == tu.A + fuc.SELF_CHILD_BASE).all(), "A's own spikes stay A's self child")
    check((par[g == 50] == 50).all(), "the dirty cluster stays a parent")
    check(fuc.check_nesting(par, chi), "every child lies in one parent")
    lh = fdb.read(base, 1, "stderiv", "xcm_unmix_h")
    ch = int(chi[rows51][0])
    check(lh is not None and lh.get(ch, {}).get("level") == "child" and lh[ch]["source"] == tu.A and 51 not in lh,
          "the hierarchical stage's list names the cut as a child under A")


def main():
    with tempfile.TemporaryDirectory() as td:
        merge_part(td)
        unmix_part(td)
    print(f"test_doubtful: {'FAIL' if fails else 'PASS'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
