"""fiber-partner-rows and stage_rows: the second spikes of collision rows become rows, and the stages after read them.

A synthetic .fil of 8 channels with three cells (2, 3, 4) at different depths.  The sort `fin` holds every spike
of 2 and 3 and most of 4's.  Planted, and in no row: spikes of cell 4 twelve samples after 150 rows of cell 2
(and ten before 100 rows of cell 3), spikes of cell 3 twelve samples after 60 other rows of cell 2, and spikes of a
shape no unit has twelve samples after 80 more.  The
.eap of `fin` names:

  * the planted spikes of cell 4 as partner 4 at their offset (true);
  * the planted spikes of cell 3, and those of no unit's shape, as partner 4 (a spike is there, the name is wrong);
  * partner 4 at +12 on 150 rows of cell 2 that hold nothing else (NEGATIVE CONTROL: nothing is there);
  * partner 4 at +5 on 60 rows of cell 2 where a spike of 4 was planted 5 samples on (nearer than --gap).

Checked:

  * the true partners become rows, on their sample, in cluster 4, as one new child of 4;
  * the wrongly named ones become rows of the unit whose shape they have (3), as a new child of it (NEGATIVE
    CONTROL: --any-unit 0 sends them to the new cluster); planted spikes of no unit's shape go to one new cluster;
  * NEGATIVE CONTROL: of the names with nothing there, (almost) none becomes a row;
  * the partners nearer than --gap stay names; --gap 4 makes rows of them (the control of that rule);
  * the new rows' records are the recording at their time; the stage's .eap names, for a new row, its row's unit;
  * a partner that was tested and is not there is no longer named (NEGATIVE CONTROL: --drop-empty 0 keeps it);
  * stage_rows: times and waveforms of the stage are the group's with the new ones among them, a stage of the
    group's own rows is returned as it is, and carry passes the index and the deltas on;
  * after fiber-pursue: the rows it added are in the output too;
  * fiber-cells, fiber-divide, fiber-sift and fiber-collide run one after the other from the stage, as the plan
    runs them, and each writes a stage that holds the same rows;
  * no .fil stops the stage; --signal-missing skip passes the input on.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from fiber_kit import fiber_decollide as fdc       # noqa: E402
from fiber_kit import fiber_pca as fpca            # noqa: E402
from fiber_kit import fiber_realign as fr          # noqa: E402
from fiber_kit import neuro_io as nio              # noqa: E402
from fiber_kit import session_yaml as sy           # noqa: E402
from fiber_kit import stage_rows as srw            # noqa: E402

SR, NS, NC, PK = 32552, 32, 8, 14
IDX = PK - 1
DUR = 300                                          # s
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
    t = np.arange(NS) - IDX
    w = -np.exp(-0.5 * (t / 2.0) ** 2) + 0.45 * np.exp(-0.5 * ((t - 8) / 4.0) ** 2)
    return amp * w[:, None] * np.exp(-0.5 * ((np.arange(NC) - depth) / 1.1) ** 2)[None]


CELLS = {2: (1, 420), 3: (4, 300), 4: (6, 260)}


def train(rng, n):
    t = np.cumsum(120 + rng.exponential(DUR * SR / n - 120, n)).astype(np.int64)      # no two within 120 samples
    return t[(t > 300) & (t < DUR * SR - 300)]


def build(d, rng):
    x = rng.normal(0, 20, (DUR * SR, NC)).astype(np.float32)
    t = {c: train(rng, n) for c, n in ((2, 3000), (3, 2000), (4, 1500))}
    # keep the three trains 200 samples apart, so the only close pairs are the planted ones
    allt = np.sort(np.concatenate(list(t.values())))
    lonely = lambda v: v[np.array([np.sum(np.abs(allt - q) < 200) == 1 for q in v])]      # noqa: E731
    t = {c: lonely(v) for c, v in t.items()}
    pick2 = rng.permutation(len(t[2]))
    a, b, empty, close, odd = (t[2][pick2[i:j]] for i, j in ((0, 150), (150, 210), (210, 360), (360, 420), (420, 500)))
    c3 = t[3][rng.permutation(len(t[3]))[:100]]
    planted = {"true_after_2": (a + 12, 4), "true_before_3": (c3 - 10, 4), "wrong_name": (b + 12, 3), "close": (close + 5, 4),
               "stranger": (odd + 12, 99)}
    tk = np.arange(NS) - IDX                                   # a spike of no unit of the sort: two troughs, on channels 2 and 3
    strange = 330 * (-np.exp(-0.5 * (tk / 1.2) ** 2) - 0.9 * np.exp(-0.5 * ((tk - 6) / 1.5) ** 2))[:, None] \
        * np.exp(-0.5 * ((np.arange(NC) - 2.5) / 0.6) ** 2)[None]
    for k in range(NS):
        np.add.at(x, planted["stranger"][0] - IDX + k, strange[k])
    for c, (dep, amp) in CELLS.items():
        tt = np.concatenate([t[c]] + [p for p, cc in planted.values() if cc == c])
        g = np.exp(rng.normal(0, 0.08, len(tt)))
        for k in range(NS):
            np.add.at(x, tt - IDX + k, g[:, None] * shape(dep, amp)[k])
    x = np.clip(np.rint(x), -32768, 32767).astype("<i2")
    base = os.path.join(d, "s")
    x.tofile(f"{base}.fil")
    with open(f"{base}.yaml", "w") as f:
        f.write(f"acquisitionSystem: {{nChannels: {NC}, samplingRate: {SR}, nBits: 16}}\nspikeDetection:\n  channelGroups:\n"
                f"    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: {NS}\n      peakSampleIndex: {PK}\n      nFeatures: 3\n"
                "      sdiffPairs: 'c0-c1, c1-c2, c2-c3, c3-c4, c4-c5, c5-c6, c6-c7, c7-c6'\n")
    T = np.concatenate([t[2], t[3], t[4]])
    L = np.concatenate([np.full(len(t[c]), c) for c in (2, 3, 4)])
    o = np.argsort(T, kind="stable")
    T, L = T[o].astype("<i8"), L[o]
    T.tofile(f"{base}.res.1")
    cfg = sy.resolve_session_params(base, 1, require=("channels", "ntotal", "nsamp", "peak", "sr"), verbose=False)
    raw = fr.reextract_from_fil(nio.open_signal(f"{base}.fil", NC), cfg["channels"], T, NS + 1, IDX + 1)
    for v in ("standard", "stderiv"):
        w = np.asarray(fr._derive_from_fil(v, raw, cfg, 1), "<i2")
        w.tofile(f"{base}.spk.{v}.1")
        q = w[:, 8:22].astype(float)
        ev = np.stack([np.linalg.svd(q[:, :, ch] - q[:, :, ch].mean(0), full_matrices=False)[2][:3] for ch in range(NC)])
        fpca.write_pcad(f"{base}.pca.{v}.1", q.mean(0).T, ev, 8, centered=1)
        nio.write_fet(base, 1, fr.refeaturize(w, T, fpca.read_pcad(f"{base}.pca.{v}.1")), variant=v)
    nio.write_clu(base, 1, L, variant="stderiv", tag="fin")
    row = {int(tt): i for i, tt in enumerate(T)}
    names = [(a, 12), (b, 12), (empty, 12), (close, 5), (odd, 12)]
    manifest = [dict(source_idx=row[int(q)], k1=2, tau1=0, k2=4, tau2=lag) for ts, lag in names for q in ts]
    manifest += [dict(source_idx=row[int(q)], k1=3, tau1=0, k2=4, tau2=-10) for q in c3]
    named = {m["source_idx"] for m in manifest}
    rest = np.array([i for i in range(len(T)) if i not in named], np.int64)
    fdc.write_eap_membership(base, 1, parent_tag="fin", n_spikes=len(T), manifest=manifest, own=(rest, L[rest]), fresh=True)
    return base, T, L, planted, empty + 12, cfg


def run(mod, base, *args):
    return subprocess.run([sys.executable, "-m", f"fiber_kit.{mod}", base, "1", *args], capture_output=True, text=True, env=env())


def stage(base, tag):
    n, pos = srw.read_addrows(srw.addrows_path(base, 1, tag))
    clu = np.asarray(nio.read_clu_file(f"{base}.clu.stderiv.1.{tag}")[1])
    return n, pos, clu, np.fromfile(f"{base}.resadd.1.{tag}", "<i8")


def hit(found, want, tol=1):
    """Share of `want` with one of `found` within tol samples."""
    f = np.sort(found)
    i = np.searchsorted(f, want)
    d = np.minimum(np.abs(want - f[np.maximum(i - 1, 0)]), np.abs(f[np.minimum(i, len(f) - 1)] - want)) if len(f) else np.full(len(want), 99)
    return float((d <= tol).mean())


def main():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as d:
        base, T, L, planted, empty_t, cfg = build(d, rng)
        r = run("fiber_partner_rows", base, "--in", "fin", "--out", "rows")
        check("the stage runs" + ("" if r.returncode == 0 else ": " + r.stderr[-600:]), r.returncode == 0)
        if r.returncode:
            return 1
        n, pos, clu, add = stage(base, "rows")
        new_clu = clu[pos]
        t4 = np.concatenate([planted["true_after_2"][0], planted["true_before_3"][0]])
        check(f"the true partners become rows on their sample ({hit(add, t4):.2f})", hit(add, t4) >= 0.9)
        is4 = np.array([np.min(np.abs(t4 - q)) <= 1 for q in add])
        check("... and are rows of cluster 4", (new_clu[is4] == 4).mean() >= 0.95)
        clc = np.asarray(nio.read_clu_file(f"{base}.clc.stderiv.1.rows")[1])
        clp = np.asarray(nio.read_clu_file(f"{base}.clp.stderiv.1.rows")[1])
        kids = np.unique(clc[pos][is4 & (new_clu == 4)])
        check("... as one new child of 4, which holds no old row", len(kids) == 1 and clp[kids[0] - 1] == 4
              and not np.isin(np.delete(clc, pos), kids).any())
        wrong = planted["wrong_name"][0]
        isw = np.array([np.min(np.abs(wrong - q)) <= 1 for q in add])
        kw = np.unique(clc[pos][isw & (new_clu == 3)])
        check(f"the wrongly named ones become rows ({hit(add, wrong):.2f}) of the unit whose shape they have, 3, as one new child of it",
              hit(add, wrong) >= 0.9 and (new_clu[isw] == 3).mean() >= 0.9 and len(kw) == 1 and clp[kw[0] - 1] == 3
              and not np.isin(np.delete(clc, pos), kw).any())
        odd_t = planted["stranger"][0]
        iso = np.array([np.min(np.abs(odd_t - q)) <= 2 for q in add])
        other = int(clu.max())
        check(f"spikes of no unit's shape become rows ({hit(add, odd_t, 2):.2f}) of one new cluster",
              hit(add, odd_t, 2) >= 0.8 and other > 4 and (new_clu[iso] == other).mean() >= 0.9)
        r0 = run("fiber_partner_rows", base, "--in", "fin", "--out", "named", "--any-unit", "0")
        n0, p0, c0, a0 = stage(base, "named") if r0.returncode == 0 else (0, np.zeros(0, int), np.zeros(0, int), np.zeros(0))
        w0 = np.array([np.min(np.abs(wrong - q)) <= 1 for q in a0]) if len(a0) else np.zeros(0, bool)
        check("NEGATIVE CONTROL: --any-unit 0 asks only the unit named, and the wrongly named ones go to the new cluster",
              r0.returncode == 0 and w0.sum() >= 0.9 * len(wrong) and (c0[p0][w0] == int(c0.max())).mean() >= 0.95 and int(c0.max()) > 4)
        check(f"NEGATIVE CONTROL: where the .eap names a partner and nothing is there, no row is made ({hit(add, empty_t, 3):.3f})",
              hit(add, empty_t, 3) <= 0.03)
        close = planted["close"][0]
        check("a partner nearer than --gap stays a name", hit(add, close, 2) == 0.0)
        r4 = run("fiber_partner_rows", base, "--in", "fin", "--out", "rows4", "--gap", "4", "--near", "4")
        check("... and --gap 4 makes rows of those too (the control of that rule)",
              r4.returncode == 0 and hit(stage(base, "rows4")[3], close, 1) >= 0.8)
        # the records and the .eap
        sig = nio.open_signal(f"{base}.fil", NC)
        raw = fr.reextract_from_fil(sig, cfg["channels"], add, NS + 1, IDX + 1)
        want = np.asarray(fr._derive_from_fil("standard", raw, cfg, 1), "<i2")
        got = np.fromfile(f"{base}.spkadd.standard.1.rows", "<i2").reshape(-1, NS, NC)
        check("a new row's record is the recording at its time", got.shape == want.shape and np.array_equal(got, want))
        e = nio.read_eap(base, 1, tag="rows")
        two = (e["cells"][pos] != nio.EAP_ABSENT).sum(1)
        check("the stage's .eap holds every row, and a new row names two classes (its unit and its row's)",
              e["ok"] and e["nSpikes"] == len(clu) and (two == 2).mean() >= 0.95)
        old = np.delete(np.arange(len(clu)), pos)
        e0 = nio.read_eap(base, 1, tag="fin")
        n_cls, n_cls0 = (e["cells"][old] != nio.EAP_ABSENT).sum(1), (e0["cells"] != nio.EAP_ABSENT).sum(1)
        row_of = {int(q): i for i, q in enumerate(T)}
        rows_empty = np.array([row_of[int(q) - 12] for q in empty_t])
        rows_true = np.array([row_of[int(q) - 12] for q in planted["true_after_2"][0]])
        rows_close = np.array([row_of[int(q) - 5] for q in planted["close"][0]])
        check("a partner that is not there is no longer named: its row is a clean row again",
              (n_cls0[rows_empty] == 2).all() and (n_cls[rows_empty] == 1).mean() >= 0.97)
        check("the rows of the true and of the near partners, and every other row, keep what the .eap said",
              (n_cls[rows_true] == 2).all() and (n_cls[rows_close] == 2).all()
              and np.array_equal(np.delete(n_cls, rows_empty), np.delete(n_cls0, rows_empty)))
        rk = run("fiber_partner_rows", base, "--in", "fin", "--out", "keep", "--drop-empty", "0")
        ek = nio.read_eap(base, 1, tag="keep")
        check("NEGATIVE CONTROL: --drop-empty 0 keeps those names",
              rk.returncode == 0 and ek["ok"] and ((ek["cells"][np.delete(np.arange(ek["nSpikes"]), stage(base, "keep")[1])][rows_empty]
                                                   != nio.EAP_ABSENT).sum(1) == 2).all())
        # stage_rows
        spk = nio.open_spk_file(f"{base}.spk.standard.1", NS, NC)
        res = srw.times(T, f"{base}.res.1", base, 1, "rows")
        w = srw.waves(spk, f"{base}.spk.standard.1", "rows")
        check("stage_rows: the stage's times are the group's with the new ones among them, in time order",
              len(res) == len(T) + len(add) and np.array_equal(np.delete(res, pos), T) and np.array_equal(res[pos], add)
              and np.all(np.diff(res) >= 0))
        some = np.r_[pos[:5], old[:5], pos[-3:]]
        check("stage_rows: its waveforms by index, mask, slice and number",
              len(w) == len(res) and np.array_equal(w[pos], got) and np.array_equal(w[old[:50]], spk[srw.group_rows(n, pos)[old[:50]]])
              and np.array_equal(w[some][:5], got[:5]) and np.array_equal(w[int(pos[0])], got[0])
              and np.array_equal(w[2:9], np.stack([w[i] for i in range(2, 9)]))
              and np.array_equal(w[np.isin(np.arange(len(w)), pos)], got))
        check("stage_rows: a stage of the group's own rows is returned as it is",
              srw.waves(spk, f"{base}.spk.standard.1", "fin") is spk and srw.times(T, f"{base}.res.1", base, 1, "fin") is T)
        k = srw.carry(base, 1, "rows", "copy")
        check("stage_rows: carry passes the index and the deltas on",
              k >= 3 and np.array_equal(srw.read_addrows(srw.addrows_path(base, 1, "copy"))[1], pos)
              and np.array_equal(np.asarray(srw.waves(spk, f"{base}.spk.standard.1", "copy")[pos]), got))
        srw.clear_stage(base, 1, "copy")
        # the stages after it
        prev = "rows"                                      # one after the other, as the plan runs them
        for mod, out, extra in (("fiber_cells", "cells2", ()), ("fiber_divide", "div2", ()), ("fiber_sift", "sifted", ()),
                                ("fiber_collide", "final2", ("--min-unit", "100"))):
            rr = run(mod, base, "--in", prev, "--out", out, *extra)
            good = rr.returncode == 0 and os.path.exists(f"{base}.clu.stderiv.1.{out}")
            if good:
                c2 = np.asarray(nio.read_clu_file(f"{base}.clu.stderiv.1.{out}")[1])
                good = len(c2) == len(clu) and np.array_equal(srw.read_addrows(srw.addrows_path(base, 1, out))[1], pos)
            check(f"{mod.replace('_', '-')} runs on .{prev} and its output holds the same rows" + ("" if good else ": " + rr.stderr[-500:]), good)
            prev = out if good else prev
        ef = nio.read_eap(base, 1, tag="final2")
        check("... and the last one's .eap holds every row", ef["ok"] and ef["nSpikes"] == len(clu))
        # after fiber-pursue: remove some of cell 4's rows from a sort, pursue finds them, and they are carried
        drop = np.flatnonzero(L == 4)[::4]
        keep = np.setdiff1d(np.arange(len(T)), drop)
        b2 = os.path.join(d, "p")
        for ext in ("fil", "yaml"):
            os.symlink(f"{base}.{ext}", f"{b2}.{ext}")
        T[keep].tofile(f"{b2}.res.1")
        for v in ("standard", "stderiv"):
            np.fromfile(f"{base}.spk.{v}.1", "<i2").reshape(-1, NS, NC)[keep].tofile(f"{b2}.spk.{v}.1")
            nio.write_fet(b2, 1, nio.read_fet_file(f"{base}.fet.{v}.1").values[keep], variant=v)
            os.symlink(f"{base}.pca.{v}.1", f"{b2}.pca.{v}.1")
        nio.write_clu(b2, 1, L[keep], variant="stderiv", tag="fin")
        e0c = e0["cells"][keep]
        nio.write_eap(b2, 1, e0c, group=1, tag="fin")
        os.symlink(f"{base}.tcl.1", f"{b2}.tcl.1")
        rp = run("fiber_pursue", b2, "--in", "fin", "--out", "pur", "--chunk-min", "3", "--chunk-overlap-min", "1", "--min-spikes", "40")
        ok = rp.returncode == 0 and os.path.exists(srw.addrows_path(b2, 1, "pur"))
        check("fiber-pursue adds rows to the thinned sort" + ("" if ok else ": " + rp.stderr[-400:]), ok)
        if ok:
            pt = np.fromfile(f"{b2}.resadd.1.pur", "<i8")
            rq = run("fiber_partner_rows", b2, "--in", "pur", "--eap-stage", "fin", "--out", "both")
            okq = rq.returncode == 0
            check("fiber-partner-rows runs after it, with the .eap of the stage before" + ("" if okq else ": " + rq.stderr[-500:]), okq)
            if okq:
                both = np.fromfile(f"{b2}.resadd.1.both", "<i8")
                check(f"its output holds the pursued rows ({len(pt)}) and the partners' ({hit(both, t4):.2f})",
                      len(pt) > 0 and np.isin(pt, both).all() and hit(both, t4) >= 0.85 and np.all(np.diff(both) > 0))
        # no signal
        os.rename(f"{base}.fil", f"{base}.away")
        r5 = run("fiber_partner_rows", base, "--in", "fin", "--out", "nofil")
        check("no .fil stops the stage", r5.returncode != 0 and not os.path.exists(f"{base}.clu.stderiv.1.nofil"))
        r6 = run("fiber_partner_rows", base, "--in", "fin", "--out", "nofil", "--signal-missing", "skip")
        check("--signal-missing skip passes the input stage on", r6.returncode == 0
              and np.array_equal(nio.read_clu_file(f"{base}.clu.stderiv.1.nofil")[1], L)
              and not os.path.exists(srw.addrows_path(base, 1, "nofil")))
    print("ALL OK" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
