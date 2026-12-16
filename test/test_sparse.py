"""fiber-sparse: a sparse high-amplitude unit a sort swallowed becomes a cluster of its own.

Synthetic group (the units of test_clean.py, 52 x 8), one clustering:
  cluster 5   unit A (3000 spikes) with a SPARSE unit S mixed in: 60 large spikes of another shape on
              other channels, their amplitude spread over a factor of 1.6 -- 2 % of the cluster
  cluster 6   another unit (2000 spikes), with its own large end (the same shape, larger): NOT a cell
  cluster 7   a unit of 200 spikes, half of them a second, large shape: taking them would SPLIT it
  cluster 1   the noise (300 small spikes) and 25 more spikes of S
  cluster 0   artifacts (40), and a reserved chunk cluster (50), each holding 10 spikes of S

Checked:
  * candidates: the sparse unit's spikes in cluster 5 and in the noise are candidates; the body of the
    large clusters is not;
  * the sparse unit is found: one new cluster holds >= 80 % of its spikes outside cluster 0 and the
    reserved cluster, and >= 90 % of that cluster is the sparse unit; spikes come from cluster 5 AND
    from the noise;
  * NEGATIVE CONTROLS  cluster 6's large end is not made a unit (it fits its host: --host-fit);
    cluster 7 is not split (--host-share); nothing leaves cluster 0 or the reserved cluster; no spike
    outside the new clusters changes cluster;
  * the hierarchy: each new cluster has one new child, and every child lies in one cluster;
  * the report has a row per seed, and the kept one names cluster 5 as its main host;
  * knobs: --amp-min above every amplitude finds nothing and writes the input's .clu; --max-rate
    below the unit's rate drops it as "not sparse"; --host-share 1 (with --host-fit 0) lets cluster 7 be split;
    --host-fit 0 makes cluster 6's large end a unit;
  * a stage without a hierarchy writes none; bad values are refused by name; the plan runner runs it.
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
from fiber_kit import fiber_chunks as fch          # noqa: E402
from fiber_kit import fiber_sparse as fsp          # noqa: E402
from fiber_kit import neuro_io as nio              # noqa: E402
import test_clean as TC                            # noqa: E402

SR, NS, NC = TC.SR, TC.NS, TC.NC
YAML = ("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
        "spikeDetection:\n  channelGroups:\n"
        "    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: 52\n      peakSampleIndex: 26\n      nFeatures: 3\n")


def build(td, hierarchy=True):
    rng = np.random.default_rng(0)
    TA, TD, TE = TC.template(0, 420), TC.template(70, 380), TC.template(40, 300)
    TS = TC.template(150, 1500, 1.5)                       # the sparse unit: large, wider, on other channels
    TF = TC.template(110, 1300, 0.5)                       # cluster 7's second shape
    resv = int(fch.RESERVED_LO)

    def sparse(k):
        return TC.spikes(rng, TS, k, amp_sd=0.0) * rng.uniform(0.75, 1.2, (k, 1, 1))
    big6 = TC.spikes(rng, TD, 60, amp_sd=0.0) * rng.uniform(1.9, 2.3, (60, 1, 1))     # cluster 6's own large end
    #        waveforms                    cluster child kind (0 body, 1 sparse S, 2 large end, 3 second shape)
    parts = [(TC.spikes(rng, TA, 3000), 5, 2, 0), (sparse(60), 5, 2, 1),
             (TC.spikes(rng, TD, 2000), 6, 3, 0), (big6, 6, 3, 2),
             (TC.spikes(rng, TE, 100), 7, 4, 0), (TC.spikes(rng, TF, 100), 7, 4, 3),
             (TC.spikes(rng, 0.3 * TA, 300), 1, 1, 0), (sparse(25), 1, 1, 1),
             (TC.spikes(rng, TA, 40), 0, 1, 0), (sparse(10), 0, 1, 1),
             (TC.spikes(rng, TA, 50), resv, 1, 0), (sparse(10), resv, 1, 1)]
    wav = np.concatenate([p[0] for p in parts])
    clu = np.concatenate([np.full(len(p[0]), p[1]) for p in parts])
    clc = np.concatenate([np.full(len(p[0]), p[2]) for p in parts])
    kind = np.concatenate([np.full(len(p[0]), p[3]) for p in parts])
    o = rng.permutation(len(clu)); wav, clu, clc, kind = wav[o], clu[o], clc[o], kind[o]
    wav = np.clip(np.rint(wav), -32768, 32767).astype(np.int16)
    n = len(clu)
    res = np.sort(rng.choice(int(3600 * SR), n, replace=False)).astype(np.int64)
    base = os.path.join(td, "syn")
    res.tofile(f"{base}.res.1")
    wav.tofile(f"{base}.spk.standard.1")
    nio.write_clu(base, 1, clu, variant="standard", tag="in")
    if hierarchy:
        nio.write_clu_file(nio.session_path(base, "clc", 1, variant="standard", tag="in"), clc)
        nio.write_clu_file(nio.session_path(base, "clp", 1, variant="standard", tag="in"), np.array([1, 5, 6, 7]))
    with open(f"{base}.yaml", "w") as f:
        f.write(YAML)
    return base, wav, clu, clc, kind, res, resv


def run(base, *args, out="sp"):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["PYTHONPATH"] = os.path.join(HERE, "..", "src")
    r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_sparse", base, "1", "--clu-method", "standard",
                        "--clu-stage", "in", "--out-tag", out, *args], capture_output=True, text=True, env=env)
    P = lambda k: nio.session_path(base, k, 1, variant="standard", tag=out)   # noqa: E731
    rd = lambda k: np.asarray(nio.read_clu_file(P(k))[1], np.int64) if os.path.exists(P(k)) else None   # noqa: E731
    rep = P("sparse") + ".tsv"
    rows = []
    if os.path.exists(rep):
        with open(rep) as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
    return r, rd("clu"), rd("clc"), rd("clp"), rows


def main():
    ok = 0

    def check(name, cond, extra=""):
        nonlocal ok
        assert cond, f"{name} {extra}"
        ok += 1
        print(f"  ok  {name}")

    with tempfile.TemporaryDirectory() as td:
        base, wav, clu, clc, kind, res, resv = build(td)
        S = kind == 1
        free = S & (clu != 0) & (clu != resv)                       # the sparse unit's spikes the stage may take
        amp = fsp.amplitudes(wav, fsp.channel_noise(wav))
        cand = fsp.candidates(wav, clu, amp)
        print(f"      amplitude: sparse unit median {np.median(amp[S]):.0f}, cluster 5 body {np.median(amp[(clu == 5) & ~S]):.0f}; "
              f"candidates {int(cand.sum())}")
        check("candidates: >= 90 % of the sparse unit's free spikes, none of the large clusters' bodies",
              cand[free].mean() >= 0.9 and not cand[(kind == 0) & np.isin(clu, (5, 6))].any())
        r, c1, k1, p1, rows = run(base)
        check("the stage exits 0 and writes .clu, .clc, .clp and the report", r.returncode == 0 and c1 is not None
              and k1 is not None and p1 is not None and rows, r.stderr[-500:])
        newc = np.unique(c1[c1 != clu])
        best = max(newc, key=lambda c: int(((c1 == c) & S).sum()))
        rec, pur = ((c1 == best) & free).sum() / free.sum(), ((c1 == best) & S).sum() / (c1 == best).sum()
        print(f"      new clusters {newc.tolist()}; the sparse unit: recall {rec:.2f}, purity {pur:.2f}, n {(c1 == best).sum()}")
        check("the sparse unit is a new cluster: >= 80 % of its free spikes, >= 90 % of the cluster",
              best > clu[clu < resv].max() and rec >= 0.8 and pur >= 0.9)
        src = clu[c1 == best]
        check("... its spikes come from cluster 5 AND from the noise", (src == 5).sum() >= 40 and (src == 1).sum() >= 15)
        check("NEGATIVE CONTROL: cluster 6's own large end is not made a unit (--host-fit)", (c1[kind == 2] == 6).all()
              and any(x["why"] == "its host's shape" for x in rows))
        check("NEGATIVE CONTROL: cluster 7 is not split (--host-share)", (c1[clu == 7] == 7).all()
              and any(x["why"] == "splits its host" for x in rows))
        check("NEGATIVE CONTROL: nothing leaves cluster 0 or the reserved cluster",
              (c1[clu == 0] == 0).all() and (c1[clu == resv] == resv).all())
        check("no spike outside the new clusters changes cluster", np.array_equal(c1[~np.isin(c1, newc)], clu[~np.isin(c1, newc)]))
        kid = np.unique(k1[c1 == best])
        check("the hierarchy: the new cluster has one new child; every child lies in one cluster",
              len(kid) == 1 and kid[0] > clc.max() and p1[kid[0] - 1] == best
              and all(len(np.unique(c1[k1 == k])) == 1 for k in np.unique(k1) if k > 1))
        kept = [x for x in rows if x["kept"] == "1"]
        check("the report: a row per seed; the kept one names cluster 5 as its main host",
              len(rows) >= 2 and len(kept) == len(newc) and any(x["hosts"].startswith("5:") and int(x["cluster"]) == best for x in kept))
        # knobs
        r0, c0, _, _, rows0 = run(base, "--amp-min", "1000", out="none")
        check("NEGATIVE CONTROL --amp-min above every amplitude: nothing found, the input's .clu written",
              r0.returncode == 0 and np.array_equal(c0, clu) and rows0 == [])
        rr, cr, _, _, rowsr = run(base, "--max-rate", "0.001", out="rate")
        check("--max-rate under the unit's rate drops it as not sparse", rr.returncode == 0 and np.array_equal(cr, clu)
              and any(x["why"] == "not sparse" for x in rowsr))
        rs, cs, _, _, rws = run(base, "--host-share", "1", "--host-fit", "0", out="share")
        check("--host-share 1 (and --host-fit 0): cluster 7 is split", rs.returncode == 0
              and (cs[kind == 3] != 7).mean() >= 0.5, str([(x["n"], x["why"], x["hosts"]) for x in rws]))
        rf, cf, _, _, _ = run(base, "--host-fit", "0", out="fit")
        check("--host-fit 0: cluster 6's large end becomes a unit", rf.returncode == 0 and (cf[kind == 2] != 6).mean() >= 0.5)
        os.makedirs(td + "/h")
        base2, _, clu2, _, kind2, _, resv2 = build(td + "/h", hierarchy=False)
        rh, ch, kh, ph, _ = run(base2, out="nh")
        f2 = (kind2 == 1) & (clu2 != 0) & (clu2 != resv2)
        check("a stage without a hierarchy: the unit is found and no hierarchy is written",
              rh.returncode == 0 and kh is None and ph is None and (ch[f2] != clu2[f2]).mean() >= 0.8)
        rb = run(base, "--seed-dist", "0", out="bad")[0]
        check("--seed-dist 0 is refused by name", rb.returncode != 0 and "--seed-dist" in rb.stderr)
        # the library agrees with the stage
        unit, lrows, _ = fsp.recover(wav, clu, res, SR)
        lc, lk, lp = fsp.apply_units(clu, clc, np.array([1, 5, 6, 7]), unit, lrows)
        check("recover() + apply_units() give the stage's labels", np.array_equal(lc, c1) and np.array_equal(lk, k1)
              and np.array_equal(lp, p1))
        ln = fsp.Line(fsp._centred(wav, np.flatnonzero(free)), fsp.channel_noise(wav))
        Xs, Xb = fsp._centred(wav, np.flatnonzero(free)).astype(float), fsp._centred(wav, np.flatnonzero((clu == 6) & (kind == 0))[:300]).astype(float)
        check("Line: the unit's own spikes lie within the threshold (~ the accept quantile), another unit's do not",
              (ln.residual(Xs) <= ln.thr).mean() >= 0.85 and (ln.residual(Xb) <= ln.thr).mean() <= 0.02)

        # through the plan runner
        pipe = os.path.join(HERE, "..", "scripts", "fiber-pipeline")
        bind = os.path.join(td, "bin"); os.makedirs(bind)
        with open(os.path.join(bind, "fiber-sparse"), "w") as fh:
            fh.write(f"#!/bin/sh\nexec {sys.executable} -m fiber_kit.fiber_sparse \"$@\"\n")
        os.chmod(os.path.join(bind, "fiber-sparse"), 0o755)
        plan = os.path.join(td, "plan.yaml")
        with open(plan, "w") as fh:
            fh.write("pipeline:\n  - {stage: fiber-sparse, name: sparse, in: in, out: viaplan}\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env.update(PATH=bind + os.pathsep + env.get("PATH", ""), PYTHONPATH=os.path.join(HERE, "..", "src"))
        rp = subprocess.run(["bash", pipe, "1", "--session", base, "--plan", plan, "--method", "standard"],
                            capture_output=True, text=True, env=env, cwd=td)
        via = nio.session_path(base, "clu", 1, variant="standard", tag="viaplan")
        check("scripts/fiber-pipeline runs the plan step and it writes the stage it names",
              rp.returncode == 0 and os.path.exists(via)
              and np.array_equal(np.asarray(nio.read_clu_file(via)[1], np.int64), c1), (rp.stdout + rp.stderr)[-600:])
    print(f"test_sparse: {ok} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
