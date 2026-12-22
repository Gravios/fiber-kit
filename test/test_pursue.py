"""fiber-pursue: the spikes the detector missed, found with each cluster's own median waveform.

A synthetic .fil of 8 channels: three cells (2, 3, 4) of other places, part of whose spikes the .res lacks; a
cluster of windows of plain noise (5); a cluster of a slow common wave that looks the same backwards (6).

  * the added-rows index equals neurosuite-3's own file byte for byte, and bad ones are refused;
  * the stage finds the missed spikes of the three cells, on their sample, and gives each to its cell;
  * a missed spike close to a detected one (a collision) is left out, whether the other row is a cell's or the
    noise cluster's; NEGATIVE CONTROL: --collision 0 takes those beside the noise rows;
  * 5 and 6 get nothing; NEGATIVE CONTROL: with the decoy and the blind limit off, 6 does;
  * the refractory test: a cluster holding half of a cell's spikes does not collect the other cell's (judge());
  * the deltas hold what the group's own files hold for a spike at that time (.spk, .fet and the lag space);
  * the group's files and the input stage are unchanged, the .clc has one child per cluster, a rerun replaces;
  * --jobs 2 gives the same bytes; no .fil stops the stage, or --signal-missing skip writes nothing.
"""
import glob
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from fiber_kit import fiber_pca as fpca            # noqa: E402
from fiber_kit import fiber_pursue as fp           # noqa: E402
from fiber_kit import fiber_realign as fr          # noqa: E402
from fiber_kit import neuro_io as nio              # noqa: E402

SR, NS, NC, PK = 32552, 32, 8, 14
IDX = PK - 1
DUR = 400                                          # s
fails = 0


def check(name, cond):
    global fails
    print(("  ok    " if cond else "  FAIL  ") + name)
    fails += not cond


def env():
    e = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    e["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), e.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    e["FIBER_KIT_GPU"] = "0"
    return e


def shape(depth, amp):
    """A spike: a sharp trough and a slower positive tail, unlike itself backwards."""
    t = np.arange(NS) - IDX
    w = -np.exp(-0.5 * (t / 2.0) ** 2) + 0.45 * np.exp(-0.5 * ((t - 8) / 4.0) ** 2)
    return amp * w[:, None] * np.exp(-0.5 * ((np.arange(NC) - depth) / 1.1) ** 2)[None]


def train(rng, n, gap):
    t = np.cumsum(gap + rng.exponential(DUR * SR / n - gap, n)).astype(np.int64)
    return t[(t > 200) & (t < DUR * SR - 200)]


def recording(rng):
    x = rng.normal(0, 20, (DUR * SR, NC)).astype(np.float32)
    truth = {c: train(rng, n, int(0.003 * SR)) for c, n in ((2, 4000), (3, 2500), (4, 1500))}
    # some of cell 4's spikes 6 samples after one of cell 2's
    near = np.sort(rng.choice(truth[2], 60, replace=False)) + 6
    truth[4] = np.unique(np.r_[truth[4][fp.distance_to(truth[4], near) > 200], near])
    for c, (d, amp) in {2: (1, 420), 3: (4, 300), 4: (6, 260)}.items():
        a = np.exp(rng.normal(0, 0.1, len(truth[c])))
        for k in range(NS):
            np.add.at(x, truth[c] - IDX + k, a[:, None] * shape(d, amp)[k])
    hum = train(rng, 1500, 200)                    # a slow wave on all channels, the same backwards
    s = np.exp(-0.5 * ((np.arange(NS) - IDX) / 5.0) ** 2)
    for k in range(NS):
        np.add.at(x, hum - IDX + k, -90 * s[k])
    return np.clip(np.rint(x), -32768, 32767).astype("<i2"), truth, near, hum


def write_session(d, x, truth, near, hum, rng):
    base = os.path.join(d, "s")
    x.tofile(f"{base}.fil")
    with open(f"{base}.yaml", "w") as f:
        f.write(f"acquisitionSystem: {{nChannels: {NC}, samplingRate: {SR}, nBits: 16}}\nspikeDetection:\n  channelGroups:\n"
                f"    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: {NS}\n      peakSampleIndex: {PK}\n      nFeatures: 3\n"
                "      sdiffPairs: 'c0-c1, c1-c2, c2-c3, c3-c4, c4-c5, c5-c6, c6-c7, c7-c6'\n")
    T, L, missed = [], [], {}
    for c, t in truth.items():
        lose = rng.random(len(t)) < 0.3
        lose[np.isin(t, near)] = True              # every collision's second spike
        T.append(t[~lose]); L.append(np.full((~lose).sum(), c)); missed[c] = t[lose]
    noise = np.sort(rng.choice(np.arange(500, DUR * SR - 500), 900, replace=False))
    noise[:60] = missed[3][5:305:5] + 9            # rows of the noise cluster beside missed spikes of cell 3
    some = np.sort(rng.choice(hum, 500, replace=False))
    T += [noise, some]; L += [np.full(900, 5), np.full(500, 6)]
    T, L = np.concatenate(T), np.concatenate(L)
    o = np.argsort(T, kind="stable")
    T, L = T[o].astype("<i8"), L[o]
    T.tofile(f"{base}.res.1")
    from fiber_kit import session_yaml as sy
    cfg = sy.resolve_session_params(base, 1, require=("channels", "ntotal", "nsamp", "peak", "sr"), verbose=False)
    raw = fr.reextract_from_fil(nio.open_signal(f"{base}.fil", NC), cfg["channels"], T, NS + 1, IDX + 1)
    for v in ("standard", "stderiv"):
        w = np.asarray(fr._derive_from_fil(v, raw, cfg, 1), "<i2")
        w.tofile(f"{base}.spk.{v}.1")
        q = w[:, 8:22].astype(float)
        ev = np.stack([np.linalg.svd(q[:, :, ch] - q[:, :, ch].mean(0), full_matrices=False)[2][:3] for ch in range(NC)])
        for tok in (v, "stderivex") if v == "stderiv" else (v,):       # stderivex: a lag space's basis on stderiv windows
            fpca.write_pcad(f"{base}.pca.{tok}.1", q.mean(0).T, ev, 8, centered=1)
            nio.write_fet(base, 1, fr.refeaturize(w, T, fpca.read_pcad(f"{base}.pca.{tok}.1")), variant=tok)
    nio.write_clu(base, 1, L, variant="stderiv", tag="fin")
    return base, T, L, missed


def blob(p):
    with open(p, "rb") as f:
        return f.read()


def run(base, *args):
    return subprocess.run([sys.executable, "-m", "fiber_kit.fiber_pursue", base, "1", "--in", "fin", "--chunk-min", "3",
                           "--chunk-overlap-min", "1", "--min-spikes", "40", *args], capture_output=True, text=True, env=env())


def added(base, out):
    n, pos = fp.read_addrows(fp.addrows_path(base, 1, out))
    clu = np.asarray(nio.read_clu_file(f"{base}.clu.stderiv.1.{out}")[1])
    t = np.fromfile(f"{base}.resadd.1.{out}", "<i8")
    return n, pos, clu, t


def snapshot(base):
    return {p: blob(p) for p in glob.glob(base + ".*") if ".fil" not in p}


def index_file(d):
    print("[the index]")
    gold = os.path.join(HERE, "golden", "golden.addrows.1.rs")
    n, pos = fp.read_addrows(gold)
    p = os.path.join(d, "x")
    fp.write_addrows(p, n, pos)
    check("a rewritten index is neurosuite-3's own, byte for byte", blob(p) == blob(gold))
    for what, bad in (("not ascending", [3, 2]), ("past the end", [n + 2]), ("negative", [-1])):
        try:
            fp.write_addrows(p, n, bad)
            check(f"positions {what} are refused", False)
        except ValueError:
            check(f"positions {what} are refused", True)
    with open(p, "ab") as f:
        f.write(b"\0" * 8)
    try:
        fp.read_addrows(p)
        check("an index longer than its header is refused", False)
    except ValueError:
        check("an index longer than its header is refused", True)
    pos = fp.places_among([10, 20, 20, 30], [5, 20, 25, 40])
    check("a row goes after the group's last one at or before its time", pos.tolist() == [0, 4, 5, 7]
          and fp.interleave(np.array([10, 20, 20, 30]), np.array([5, 20, 25, 40]), pos).tolist() == [5, 10, 20, 20, 20, 25, 30, 40])


def the_judge():
    print("[the cut-off's tests]")
    rng = np.random.default_rng(3)
    kw = dict(max_decoy=0.05, refrac=(1.3, 2.5), ratio=0.25, min_exp=5.0, blind_corr=0.8)
    cell, other = train(rng, 12000, 100), train(rng, 12000, 100)
    half = np.sort(rng.permutation(cell)[:6000])
    rest = np.setdiff1d(cell, half)
    check("the cell's own missed spikes pass", fp.judge(rest, half, 0, SR, corr=0.6, **kw)[0])
    check("another cell's fail on the refractory period", fp.judge(other, half, 0, SR, corr=0.9, **kw)[1] == "refractory")
    mixed = np.sort(np.r_[rest[:3000], other[:3000]])
    check("half of each fails too", fp.judge(mixed, half, 0, SR, corr=0.9, **kw)[1] == "refractory")
    check("  CONTROL ratio 9: it passes", fp.judge(mixed, half, 0, SR, corr=0.9, **{**kw, "ratio": 9.0})[0])
    check("reversed templates that find a tenth fail", fp.judge(rest, half, 700, SR, corr=0.9, **kw)[1] == "decoy")
    few, own = rest[:60], half[::100]
    check("too few pairs to judge: 0.8 passes, 0.75 not", fp.judge(few, own, 0, SR, corr=0.8, **kw)[0]
          and fp.judge(few, own, 0, SR, corr=0.75, **kw)[1] == "no power")
    o, e = fp.pairs(cell, cell, SR, 10, 50)
    brute = sum(((cell - t) * 1000 / SR > 10).sum() - ((cell - t) * 1000 / SR > 50).sum() for t in cell[:200])
    o2, _ = fp.pairs(cell[:200], cell, SR, 10, 50)
    back = sum(((t - cell) * 1000 / SR > 10).sum() - ((t - cell) * 1000 / SR > 50).sum() for t in cell[:200])
    check("pairs are counted both ways, and once within a train", abs(o2 - brute - back) <= 3 and o == e)


def the_stage(d):
    print("[the stage]")
    rng = np.random.default_rng(1)
    x, truth, near, hum = recording(rng)
    base, T, L, missed = write_session(d, x, truth, near, hum, rng)
    before = snapshot(base)
    r = run(base, "--jobs", "1")
    check("runs", r.returncode == 0) or print(r.stderr[-3000:] if r.returncode else "", end="")
    if r.returncode:
        return
    n, pos, clu, t = added(base, "fin_pursue")
    c = clu[pos]
    check("the group's rows keep their clusters", n == len(T) and np.array_equal(np.delete(clu, pos), L))
    allt = fp.interleave(T, t, pos)
    check("the stage's times ascend", np.all(np.diff(allt) >= 0))
    for k in (2, 3, 4):
        far = missed[k][fp.distance_to(missed[k], T) > 40]
        hit = fp.distance_to(far, np.sort(t[c == k])) <= 2
        wrong = fp.distance_to(t[c == k], truth[k]) > 2
        print(f"        cell {k}: {len(far)} missed, {hit.mean():.3f} found, {wrong.mean():.3f} of {(c == k).sum()} added are not its spikes")
        check(f"cell {k}: at least 0.9 of the missed spikes, at most 0.02 wrong", hit.mean() > 0.9 and wrong.mean() <= 0.02)
    coll = near[fp.distance_to(near, T) <= 18]
    beside = missed[3][5:305:5]
    check("collisions are left out", len(coll) > 40 and (fp.distance_to(coll, np.sort(t)) > 5).all()
          and (fp.distance_to(beside, np.sort(t)) > 5).all())
    check("the noise windows and the symmetric wave get nothing", not np.isin(c, (5, 6)).any())
    clc = np.asarray(nio.read_clu_file(f"{base}.clc.stderiv.1.fin_pursue")[1])
    clp = np.asarray(nio.read_clu_file(f"{base}.clp.stderiv.1.fin_pursue")[1])
    check("one new child per cluster, under its cluster", all(len(np.unique(clc[pos][c == k])) == 1 for k in (2, 3, 4))
          and not np.isin(clc[pos], np.delete(clc, pos)).any() and np.array_equal(clp[clc - 1], clu))
    after = snapshot(base)
    check("the group's files and the input stage are unchanged", all(after[p] == b for p, b in before.items()))
    raw = np.stack([x[s - IDX:s - IDX + NS] for s in t])
    std = np.fromfile(f"{base}.spkadd.standard.1.fin_pursue", "<i2").reshape(-1, NS, NC)
    check("the .spk delta is the .fil at the new times", np.array_equal(std, raw))
    der = np.fromfile(f"{base}.spkadd.stderiv.1.fin_pursue", "<i2").reshape(-1, NS, NC)
    for tok, w in (("standard", std), ("stderiv", der), ("stderivex", der)):
        want = fr.refeaturize(w, t, fpca.read_pcad(f"{base}.pca.{tok}.1"))
        raw = blob(f"{base}.fetadd.{tok}.1.fin_pursue")
        got = np.frombuffer(raw, "<i8", offset=4).reshape(len(t), -1)
        nd = int(np.frombuffer(raw, "<i4", 1)[0])
        check(f"the .fet delta of {tok}: its basis' features, the time last",
              nd == want.shape[1] == got.shape[1] and np.array_equal(got, want) and np.array_equal(got[:, -1], t))
    rep = blob(f"{base}.pursue.stderiv.1.fin_pursue.tsv").decode().splitlines()[1:]
    head, rows = rep[0].split("\t"), {v.split("\t")[0]: v.split("\t") for v in rep[1:]}
    check("the report counts what was added", sum(int(v[head.index("added")]) for v in rows.values()) == len(t))

    r = run(base, "--jobs", "2", "--out", "two")
    mine = {p.replace("fin_pursue", "two"): b for p, b in after.items() if "fin_pursue" in p}
    now = snapshot(base)
    check("--jobs 2: the same bytes", r.returncode == 0 and len(mine) > 8 and all(now.get(p) == b for p, b in mine.items()))
    r = run(base, "--collision", "0", "--out", "coll")
    _, p2, c2, t2 = added(base, "coll")
    check("  CONTROL --collision 0: those beside noise rows are taken", (fp.distance_to(beside, np.sort(t2)) <= 2).mean() > 0.8)
    r = run(base, "--max-decoy", "99", "--blind-corr", "0.6", "--refrac-ratio", "99", "--out", "open")
    _, p3, c3, t3 = added(base, "open")
    check("  CONTROL without the tests: the wave's cluster takes spikes", (c3[p3] == 6).sum() > 100)
    r = run(base, "--min-new", "100000")
    check("a rerun that adds nothing leaves no index or delta behind, and a whole .clu", r.returncode == 0
          and not glob.glob(f"{base}.*add*.fin_pursue") and np.array_equal(nio.read_clu_file(f"{base}.clu.stderiv.1.fin_pursue")[1], L))
    r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_pursue", base, "1", "--in", "two"], capture_output=True, text=True, env=env())
    check("an added-rows stage is refused as input", r.returncode != 0 and "added-rows" in r.stderr)
    os.rename(f"{base}.fil", f"{base}.filx")
    r = run(base, "--out", "none")
    check("no .fil stops the stage", r.returncode != 0 and ".fil" in r.stderr)
    r = run(base, "--out", "none", "--signal-missing", "skip")
    check("--signal-missing skip writes nothing", r.returncode == 0 and not glob.glob(f"{base}.*.none"))


def main():
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as d:
        index_file(d)
        the_judge()
        the_stage(d)
    print("ALL OK" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
