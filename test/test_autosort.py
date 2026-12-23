"""fiber-autosort (0.137.0; speed 0.138.0; plan step 0.139.0): small fragments grouped by the agreement of their realigned medians.

Synthetic session (32 samples x 8 channels): low-amplitude cells cut into fragments of 25-80 spikes,
each fragment misaligned by its own offset (-1.5..+1.5 samples) and scaled by 0.9-1.1:
  A: trough on channels 1-3 (0.7 / 1.0 / 0.8), 5 fragments;
  B: A's channels 1-3, plus a trough on channel 6 (0.5) -- alike where the spike is largest;
  C: other ratios on channels 1-3 (1.0 / 0.6 / 0.3), 4 fragments;
  D: a large unit elsewhere on the shank (2,000 spikes).
Checks:
  * A's, B's and C's fragments each form one group; no group mixes cells; D stays alone;
  * channel 6 vetoes A + B;
  * the command: stage <in>_autosort (.clu relabelled to the smallest member id, .clc a child per
    original cluster, .clp, the report); Klusters plugin mode: %final with one id per group from 2 and a
    .clc beside it whose children are the original clusters;
  * the drift: one cell whose place moves 8 um each way is one group only with the drift brought back
    (NEGATIVE CONTROL: its sign flipped); --drift <tag>, a missing table (error / skip);
  * FK_AUTOSORT_THR sets --thr (the CLI wins); the plan runner runs the step;
  * --jobs 2 and --gpu (no device here) give the same groups; the shift matrix equals the Fourier shift;
  * NEGATIVE CONTROLS: --veto-k 0 lets A and B merge; --thr 0.005 merges nothing; --max-depth below the
    cells' troughs leaves them alone; fragments of pure noise do not join a cell.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import fiber_autosort as fa, neuro_io as nio      # noqa: E402

NS, NC, PEAK = 32, 8, 13
fails = 0


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def shape(off=0.0):
    s = np.arange(NS) - PEAK - off
    return -np.exp(-0.5 * (s / 1.5) ** 2) + 0.35 * np.exp(-0.5 * ((s - 5) / 2.5) ** 2)


def session(rng):
    prof = {"A": [0.7, 1.0, 0.8, 0.05, 0.05, 0.05, 0.05, 0.05],
            "B": [0.7, 1.0, 0.8, 0.05, 0.05, 0.5, 0.05, 0.05],
            "C": [1.0, 0.6, 0.3, 0.05, 0.05, 0.05, 0.05, 0.05],
            "D": [0.05, 0.05, 0.05, 0.3, 0.8, 1.0, 0.6, 0.2]}
    amp = {"A": 160, "B": 160, "C": 170, "D": 700}
    nfrag = {"A": 5, "B": 3, "C": 4, "D": 1}
    W, clu, cell = [], [], []
    cid = 2
    for u in "ABCD":
        for _f in range(nfrag[u]):
            n = 2000 if u == "D" else int(rng.integers(25, 81))
            off, sc = rng.uniform(-1.5, 1.5), rng.uniform(0.9, 1.1)
            for _ in range(n):
                w = amp[u] * sc * rng.normal(1, 0.05) * np.outer(shape(off + rng.normal(0, 0.25)), prof[u])
                W.append(w + rng.normal(0, 18, (NS, NC))); clu.append(cid); cell.append(u)
            cid += 1
    for _f in range(3):                                           # fragments of noise only
        for _ in range(40):
            W.append(rng.normal(0, 18, (NS, NC))); clu.append(cid); cell.append("noise")
        cid += 1
    o = rng.permutation(len(clu))
    return (np.clip(np.array(W)[o], -32000, 32000).astype(np.int16), np.array(clu)[o], np.array(cell)[o])


def refractory_checks():
    """Two cells of one waveform, told apart by their spike times alone, in three fragments each."""
    rng = np.random.default_rng(8)
    T, clu, cell = [], [], []
    for u, ids in (("E", (2, 3, 4)), ("F", (5, 6, 7))):
        t = np.cumsum(100 + rng.exponential(1500, 1500)).astype(np.int64)      # none nearer than 100 samples
        T.append(t); clu.append(rng.choice(ids, len(t))); cell += [u] * len(t)
    T, clu = np.concatenate(T), np.concatenate(clu)
    prof = np.array([0.7, 1.0, 0.8, 0.05, 0.05, 0.05, 0.05, 0.05])
    W = 160 * np.outer(shape(), prof)[None] + rng.normal(0, 18, (len(T), NS, NC))
    kw = dict(times=T, refrac=65)
    print("refractory veto")
    r = fa.autosort(clu, W, **kw)
    check("two cells of one shape: each cell's fragments join, the two do not", r["groups"] == [[2, 3, 4], [5, 6, 7]],
          str(r["groups"]))
    check("... and the refused merges are kept with their ratio", r["refused"] and all(q[4] > 0.3 for q in r["refused"]))
    r0 = fa.autosort(clu, W)
    check("NEGATIVE CONTROL: without the spike times all six are one group", r0["groups"] == [[2, 3, 4, 5, 6, 7]]
          and not r0["refused"], str(r0["groups"]))
    r1 = fa.autosort(clu, W, **kw, refrac_min_exp=1e9)
    check("NEGATIVE CONTROL: with too few expected pairs to judge it says nothing", len(r1["groups"]) == 1)
    with tempfile.TemporaryDirectory() as td:
        p = fa.write_report(os.path.join(td, "r.tsv"), r, clu)
        with open(p) as fh:
            L = [ln.rstrip("\n").split("\t") for ln in fh][1:]
        check("the report has a 'refused' row with the ratio, every row as wide as the header",
              any(q[0] == "refused" and float(q[6]) > 0.3 for q in L[1:]) and {len(q) for q in L} == {7})


def cells_of(groups, clu, cell):
    first = {int(c): cell[clu == c][0] for c in np.unique(clu)}
    return [sorted({first[m] for m in g}) for g in groups], first


def drift_checks():
    """One cell whose place moves 8 um each way along the shank: its early and late fragments differ unless
    each spike is brought back by the drift (sites 20 um apart)."""
    rng = np.random.default_rng(11)
    y = np.arange(NC) * 20.0
    W, clu, dz = [], [], []
    for f in range(6):
        late = f >= 3
        d = 8.0 if late else -8.0
        for _ in range(int(rng.integers(40, 70))):
            dd = d + rng.normal(0, 0.5)
            prof = np.exp(-0.5 * ((y - 60.0 - dd) / 22.0) ** 2) + 0.03
            W.append(170 * rng.normal(1, 0.05) * np.outer(shape(rng.uniform(-1, 1) * 0.3), prof)
                     + rng.normal(0, 18, (NS, NC)))
            clu.append(2 + f); dz.append(dd)
    W = np.clip(np.array(W), -32000, 32000).astype(np.int16); clu = np.array(clu); dz = np.array(dz)
    early, late = [2, 3, 4], [5, 6, 7]

    def joined(r):
        g = [g for g in r["groups"] if 2 in g][0]
        return any(c in g for c in late)
    r0 = fa.autosort(clu, W, veto_k=0)
    check("without the drift the early and late fragments stay apart", not joined(r0)
          and all(any(set(early) <= set(g) for g in r0["groups"]) for _ in [0]), str(r0["groups"]))
    r1 = fa.autosort(clu, W, veto_k=0, drift=(dz, y))
    check("with the drift every fragment of the cell is one group", [sorted(early + late)] == [g for g in r1["groups"]
          if 2 in g], str(r1["groups"]))
    r2 = fa.autosort(clu, W, veto_k=0, drift=(-dz, y))
    check("NEGATIVE CONTROL: the drift with its sign flipped does not join them", not joined(r2), str(r2["groups"]))
    X = fa.drift_correct(W[:5].astype(float), np.zeros(5), y)
    check("drift_correct with no drift returns the spikes", np.allclose(X, W[:5]))


def span_checks():
    """One shape at five sizes, each 1.2 x the last: min_ratio 0.75 lets every step pass."""
    rng = np.random.default_rng(8)
    clu = np.repeat(np.arange(2, 7), 150)
    W = np.array([500 * 1.2 ** (c - 2) * np.outer(shape(), np.linspace(1, 0.2, NC)) + rng.normal(0, 12, (NS, NC)) for c in clu])
    kw = dict(thr=0.2, veto_k=0)
    g0 = [g for g in fa.autosort(clu, W, **kw)["groups"] if len(g) > 1]
    g1 = fa.autosort(clu, W, **kw, amp_span=1.3)["groups"]
    check("amp_span 1.3: no group's clusters lie further apart in size", all(1.2 ** (max(g) - min(g)) <= 1.31 for g in g1)
          and any(len(g) > 1 for g in g1), g1)
    check("NEGATIVE CONTROL: without it the steps chain past 1.3", any(1.2 ** (max(g) - min(g)) > 1.4 for g in g0), g0)


def main():
    rng = np.random.default_rng(3)
    spk, clu, cell = session(rng)
    print("autosort()")
    span_checks()
    r = fa.autosort(clu, spk)
    kinds, first = cells_of(r["groups"], clu, cell)
    for u in "ABC":
        frags = sorted(c for c, k in first.items() if k == u)
        g = [g for g in r["groups"] if frags[0] in g][0]
        check(f"{u}'s {len(frags)} fragments form one group", sorted(g) == frags, f"{g} vs {frags}")
    check("no group mixes cells (noise fragments aside)", all(len([k for k in ks if k != "noise"]) <= 1 for ks in kinds),
          str(kinds))
    d = [c for c, k in first.items() if k == "D"][0]
    check("the large unit D stays alone", [d] in r["groups"])
    nz = [c for c, k in first.items() if k == "noise"]
    check("NEGATIVE CONTROL: fragments of pure noise do not join a cell",
          all(all(first[m] == "noise" for m in g) for g in r["groups"] if set(g) & set(nz)))
    check("channel 6 vetoes merges of A with B", r["vetoed"] > 0)
    r0 = fa.autosort(clu, spk, veto_k=0)
    a0 = [c for c, k in first.items() if k == "A"][0]
    b0 = [c for c, k in first.items() if k == "B"][0]
    ga = [g for g in r0["groups"] if a0 in g][0]
    check("NEGATIVE CONTROL: --veto-k 0 lets A and B merge", b0 in ga, str(r0["groups"]))
    r1 = fa.autosort(clu, spk, thr=0.005)
    check("NEGATIVE CONTROL: --thr 0.005 merges nothing", not r1["merges"], str(r1["merges"][:3]))
    r2 = fa.autosort(clu, spk, max_depth=50)
    check("NEGATIVE CONTROL: --max-depth below the cells' troughs leaves them alone", not r2["merges"])
    with tempfile.TemporaryDirectory() as td:
        fn = os.path.join(td, "w.spk")
        spk.tofile(fn)
        mm = np.memmap(fn, np.int16, "r", shape=spk.shape)
        rj = fa.autosort(clu, mm, jobs=2)
        check("--jobs 2 (spawned workers on the .spk file) gives the same groups", rj["groups"] == r["groups"],
              f"{rj['groups']} vs {r['groups']}")
    rg = fa.autosort(clu, spk, gpu=True)
    check("--gpu without a device runs on the CPU with the same groups", rg["groups"] == r["groups"])
    W = spk[:50].astype(np.float64)
    S = fa.shifted(W, [-0.5, 0.0, 1.25], PEAK, 6)
    E = W - W[:, :3].mean(1, keepdims=True)
    F = np.fft.rfft(np.concatenate([E, E[:, ::-1]], axis=1), axis=1)
    fr = np.fft.rfftfreq(2 * NS)[None, :, None]
    ref = np.fft.irfft(F * np.exp(-2j * np.pi * fr * 1.25), axis=1)[:, :NS][:, PEAK - 6:PEAK + 7]
    check("the shift matrix equals the Fourier shift of the mirror-padded window", np.allclose(S[2], ref, atol=1e-6),
          f"max {np.abs(S[2] - ref).max():.2e}")
    check("relabel: every member takes the group's smallest id",
          all((fa.relabel(clu, r["groups"])[np.isin(clu, g)] == g[0]).all() for g in r["groups"]))

    print("drift")
    refractory_checks()
    drift_checks()
    print("the command")
    with tempfile.TemporaryDirectory() as td:
        b = os.path.join(td, "s")
        with open(b + ".yaml", "w") as fh:
            fh.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                     "spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2, 3, 4, 5, 6, 7]\n"
                     f"      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n")
        nio.write_res_file(nio.session_path(b, "res", 1, variant="stderiv"), np.arange(len(clu), dtype=np.int64) * 977)
        nio.write_clu_file(nio.session_path(b, "clu", 1, variant="stderiv", tag="cur"), clu)
        spk.tofile(nio.session_path(b, "spk", 1, variant="standard"))
        env = dict(os.environ, PYTHONPATH=SRC)
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", b, "1", "--clu-stage", "cur"],
                           capture_output=True, text=True, env=env)
        check("fiber-autosort runs", p.returncode == 0, p.stderr[-800:])
        q = lambda k, t: nio.session_path(b, k, 1, variant="stderiv", tag=t)     # noqa: E731
        new = np.asarray(nio.read_clu_file(q("clu", "cur_autosort"))[1])
        check("stage cur_autosort: the .clu is the groups under their smallest id", np.array_equal(new, fa.relabel(clu, r["groups"])))
        clc = np.asarray(nio.read_clu_file(q("clc", "cur_autosort"))[1])
        clp = np.asarray(nio.read_clu_file(q("clp", "cur_autosort"))[1])
        check("... a child per original cluster, each under its group (.clp)",
              all(len(np.unique(clc[clu == c])) == 1 for c in np.unique(clu))
              and len(np.unique(clc)) == len(np.unique(clu)) and all(clp[a - 1] == new[clc == a][0] for a in np.unique(clc) if a > 1))
        check("... and the report", os.path.exists(q("autosort", "cur_autosort") + ".tsv"))
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", b, "1", "--clu-stage", "cur", "--out", "cur"],
                           capture_output=True, text=True, env=env)
        check("NEGATIVE CONTROL: --out equal to --clu-stage is refused", p.returncode != 0)
        # knobs: FK_AUTOSORT_THR sets --thr's default (a tiny one merges nothing); the CLI still wins
        ek = dict(env, FK_AUTOSORT_THR="0.005")
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", b, "1", "--in", "cur", "--out", "knob"],
                           capture_output=True, text=True, env=ek)
        kn = np.asarray(nio.read_clu_file(q("clu", "knob"))[1]) if p.returncode == 0 else None
        check("FK_AUTOSORT_THR=0.005 in the environment: nothing merges (--in/--out aliases)",
              kn is not None and np.array_equal(kn, clu), p.stderr[-400:])
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", b, "1", "--in", "cur", "--out", "knob2",
                            "--thr", "0.12"], capture_output=True, text=True, env=ek)
        check("... and --thr on the command line wins over it",
              p.returncode == 0 and np.array_equal(np.asarray(nio.read_clu_file(q("clu", "knob2"))[1]), new))
        # --drift: a table with its sites line; a missing table stops the stage unless --drift-missing skip
        sys.path.insert(0, SRC)
        from fiber_kit import morpho_drift as mdr
        tp = nio.session_path(b, "morpho-drift", 1, variant="stderiv", tag="cur") + ".tsv"
        mdr.write_table(tp, np.zeros(4), np.ones(4), np.full(4, 5), 1e6,
                        ["test", mdr.SITES_HEAD + ",".join(str(v) for v in np.arange(NC) * 20.0)])
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", b, "1", "--in", "cur", "--out", "dz",
                            "--drift", "cur"], capture_output=True, text=True, env=env)
        check("NEGATIVE CONTROL: a table without its morpho-moves file stops the stage (--drift-by places)",
              p.returncode != 0 and "morpho-moves" in p.stderr, p.stderr[-400:])
        from fiber_kit import morpho_places as mpl
        c_, n_ = np.unique(clu[clu > 1], return_counts=True)
        mpl.write_moves(mpl.moves_path(tp), {int(c): mpl.PlaceFit(np.ones((len(mpl.SHIFTS), NC)) * 0.0, 0.0, (0, 0, 0, 0, 0))
                                             for c in c_}, dict(zip(c_.tolist(), n_.tolist())))
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", b, "1", "--in", "cur", "--out", "dzp",
                            "--drift", "cur", "--jobs", "2"], capture_output=True, text=True, env=env)
        check("with it, no change of the amplitudes gives the same .clu (two processes)",
              p.returncode == 0 and "its cell's place" in p.stderr
              and np.array_equal(np.asarray(nio.read_clu_file(q("clu", "dzp"))[1]), new), p.stderr[-400:])
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", b, "1", "--in", "cur", "--out", "dz",
                            "--drift", "cur", "--drift-by", "sites"], capture_output=True, text=True, env=env)
        check("--drift <tag> --drift-by sites: a table of zero drift gives the same .clu",
              p.returncode == 0 and "drift" in p.stderr
              and np.array_equal(np.asarray(nio.read_clu_file(q("clu", "dz"))[1]), new), p.stderr[-400:])
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", b, "1", "--in", "cur", "--out", "dz2",
                            "--drift", "nope"], capture_output=True, text=True, env=env)
        check("NEGATIVE CONTROL: a missing drift table stops the stage", p.returncode != 0 and "drift table" in p.stderr)
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", b, "1", "--in", "cur", "--out", "dz3",
                            "--drift", "nope", "--drift-missing", "skip"], capture_output=True, text=True, env=env)
        check("... and with --drift-missing skip it sorts without", p.returncode == 0
              and np.array_equal(np.asarray(nio.read_clu_file(q("clu", "dz3"))[1]), new))
        # through the plan runner
        pipe = os.path.join(HERE, "..", "scripts", "fiber-pipeline")
        bind = os.path.join(td, "bin"); os.makedirs(bind)
        with open(os.path.join(bind, "fiber-autosort"), "w") as fh:
            fh.write(f"#!/bin/sh\nexec {sys.executable} -m fiber_kit.fiber_autosort \"$@\"\n")
        os.chmod(os.path.join(bind, "fiber-autosort"), 0o755)
        plan = os.path.join(td, "plan.yaml")
        with open(plan, "w") as fh:
            fh.write("pipeline:\n  - {stage: fiber-autosort, name: autosort, in: cur, out: viaplan}\n")
        envp = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        envp.update(PATH=bind + os.pathsep + envp.get("PATH", ""), PYTHONPATH=SRC)
        rp = subprocess.run(["bash", pipe, "1", "--session", b, "--plan", plan, "--method", "stderiv"],
                            capture_output=True, text=True, env=envp, cwd=td)
        via = q("clu", "viaplan")
        check("scripts/fiber-pipeline runs the plan step and it writes the stage it names",
              rp.returncode == 0 and os.path.exists(via) and np.array_equal(np.asarray(nio.read_clu_file(via)[1]), new),
              (rp.stdout + rp.stderr)[-600:])
        # Klusters plugin mode: the sub-session's seed has no stage tag
        sub = os.path.join(td, "s--sel--t")
        for ext in ("yaml",):
            with open(b + "." + ext) as fi, open(sub + "." + ext, "w") as fo:
                fo.write(fi.read())
        spk.tofile(nio.session_path(sub, "spk", 1, variant="standard"))
        nio.write_clu_file(nio.session_path(sub, "clu", 1, variant="stderiv"), clu)
        final = sub + ".clu.klusters.1"
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort", sub, "1", "--clu-method", "stderiv",
                            "--final-clu", final], capture_output=True, text=True, env=env, cwd=td)
        check("plugin mode runs and writes %final", p.returncode == 0 and os.path.exists(final), p.stderr[-800:])
        if os.path.exists(final):
            lab = np.asarray(nio.read_clu_file(final)[1])
            check("... one id per group, all >= 2", (lab >= 2).all() and len(np.unique(lab)) == len(r["groups"])
                  + len([c for c in np.unique(clu) if c not in {m for g in r["groups"] for m in g}]))
            fc = np.asarray(nio.read_clu_file(sub + ".clc.klusters.1")[1])
            check("... the .clc beside it: the original clusters as children",
                  all(len(np.unique(fc[clu == c])) == 1 for c in np.unique(clu)) and len(np.unique(fc)) == len(np.unique(clu))
                  and os.path.exists(sub + ".clp.klusters.1"))
    print(f"test_autosort: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
