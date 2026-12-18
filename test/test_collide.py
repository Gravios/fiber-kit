"""fiber-collide (0.136.0): collisions inside kept clusters, fitted with local templates.

Synthetic session (32 samples x 8 channels, 1 group): units A (high rate), B, C at different depths,
spikes as template x amplitude jitter + noise; A's template changes slowly over time (so a global
template would leave a residual).  300 of A's rows hold B at a known lag (-8..+8); 100 of C's rows
hold A.  Checks:
  * collide(): >= 85 % of the planted collisions found with the right partner, the lag within 1
    sample; <= 1 % of the clean rows accepted;
  * local templates: a global template (one block) finds no more and accepts more clean rows;
  * pair_counts: found vs independent expectation; --cap keeps at most cap x expectation;
  * the command: stage <out> .clu copied, .eap with the partner's class at the lag in planted rows and
    only the own class in clean rows, .spkc rows = the accepted rows, the table;
  * NEGATIVE CONTROLS: no planted collision -> <= 1 % accepted; partners outside --lag not found; a
    partner amplitude outside --b-min..--b-max is not accepted; --out-tag equal to --clu-stage refused.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import fiber_collide as fc, neuro_io as nio      # noqa: E402

NS, NC, PEAK, SR = 32, 8, 13, 32552.0
fails = 0


def check(name, cond, detail=""):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"  [{detail}]"))
    fails += not cond


def templ(depth, amp, width=1.0, tilt=0.0):
    s = np.arange(NS)[:, None]; c = np.arange(NC)[None, :]
    w = -np.exp(-0.5 * ((s - PEAK) / (1.6 * width)) ** 2) + 0.35 * np.exp(-0.5 * ((s - PEAK - 5 * width) / (2.5 * width)) ** 2)
    return (amp * w * (np.exp(-0.5 * ((c * 20.0 - depth - tilt) / 28.0) ** 2) + 0.05)).astype(np.float32)


def shift(w, s):
    o = np.zeros_like(w)
    if s >= 0:
        o[s:] = w[:NS - s]
    else:
        o[:s] = w[-s:]
    return o


def session(rng, plant=True, b_amp=1.0, lag_max=8):
    T = 1800.0
    n = {"A": 12000, "B": 2500, "C": 2500}
    times, clu, W, truth = [], [], [], []
    for u, depth, amp, cid in (("A", 40, 420, 2), ("B", 110, 380, 3), ("C", 75, 360, 4)):
        t = np.sort(rng.uniform(0, T, n[u]))
        for tt in t:
            tilt = 18.0 * tt / T if u == "A" else 0.0                     # A's profile drifts slowly
            w = templ(depth, amp, tilt=tilt) * rng.normal(1, 0.05) + rng.normal(0, 14, (NS, NC))
            times.append(tt); clu.append(cid); W.append(w); truth.append((-1, 0))
    times = np.array(times); clu = np.array(clu); W = np.array(W, np.float32)
    truth = np.array(truth)
    if plant:
        a_rows = rng.choice(np.flatnonzero(clu == 2), 300, replace=False)
        lags = rng.integers(-lag_max, lag_max + 1, 300)
        for r, L in zip(a_rows, lags):
            W[r] += b_amp * shift(templ(110, 380), int(L)); truth[r] = (3, L)
        c_rows = rng.choice(np.flatnonzero(clu == 4), 100, replace=False)
        lc = rng.integers(-6, 7, 100)
        for r, L in zip(c_rows, lc):
            tilt = 18.0 * times[r] / T
            W[r] += shift(templ(40, 420, tilt=tilt), int(L)); truth[r] = (2, L)
    o = np.argsort(times)
    return times[o], clu[o], np.clip(W[o], -32000, 32000).astype(np.int16), truth[o]


def score(r, truth):
    planted = truth[:, 0] >= 0
    acc = np.zeros(len(truth), bool); par = np.full(len(truth), -1); lag = np.zeros(len(truth), int)
    acc[r["rows"]] = r["accepted"]; par[r["rows"]] = r["partner"]; lag[r["rows"]] = r["lag"]
    hit = acc & planted & (par == truth[:, 0]) & (np.abs(lag - truth[:, 1]) <= 1)
    return hit.sum() / max(planted.sum(), 1), (acc & ~planted).sum() / max((~planted).sum(), 1)


def main():
    rng = np.random.default_rng(3)
    times, clu, spk, truth = session(rng)
    r = fc.collide(times, clu, spk, sr=SR, bucket_s=300.0, local_n=300)
    rec, fp = score(r, truth)
    check(f"planted collisions found: {100 * rec:.0f} % with partner and lag (>= 85 %); clean rows accepted "
          f"{100 * fp:.2f} % (<= 1 %)", rec >= 0.85 and fp <= 0.01)
    rg = fc.collide(times, clu, spk, sr=SR, bucket_s=1e9, local_n=12000)
    rec_g, fp_g = score(rg, truth)
    check(f"local templates beat one global template: recall {100 * rec:.0f} vs {100 * rec_g:.0f} %, clean "
          f"accepted {100 * fp:.2f} vs {100 * fp_g:.2f} %", rec >= rec_g - 0.02 and fp <= fp_g + 1e-9)
    pairs = fc.pair_counts(r, times, clu, 10)
    d = {(u, p): (n, e) for u, p, n, e, _ in pairs}
    check("pair_counts: A+B found ~300, its independent expectation far below",
          (2, 3) in d and d[(2, 3)][0] >= 250 and d[(2, 3)][1] < 50, str(d))
    import copy
    rc = copy.deepcopy(r)
    pc = fc.pair_counts(rc, times, clu, 10, cap=2.0)
    check("--cap 2 keeps at most 2 x the expectation of a pair (rounded up)",
          all(k <= max(np.ceil(2 * e), 0) + 1e-9 or n <= 2 * e for u, p, n, e, k in pc)
          and rc["accepted"].sum() < r["accepted"].sum())
    print("negative controls")
    t0, c0, s0, tr0 = session(np.random.default_rng(4), plant=False)
    r0 = fc.collide(t0, c0, s0, sr=SR)
    check(f"NEGATIVE CONTROL: nothing planted -> {100 * r0['accepted'].mean():.2f} % accepted (<= 1 %)",
          r0["accepted"].mean() <= 0.01)
    t1, c1, s1, tr1 = session(np.random.default_rng(5), b_amp=0.3)
    r1 = fc.collide(t1, c1, s1, sr=SR)
    rec1, _ = score(r1, np.where(tr1[:, :1] == 3, tr1, [[-1, 0]]))
    check(f"NEGATIVE CONTROL: a partner at 0.3 of its amplitude (below --b-min) is not taken as B ({100 * rec1:.0f} %)",
          rec1 < 0.05)
    r2 = fc.collide(times, clu, spk, sr=SR, lag=3)
    big = np.abs(truth[:, 1]) >= 6
    acc2 = np.zeros(len(truth), bool); par2 = np.full(len(truth), -1)
    acc2[r2["rows"]] = r2["accepted"]; par2[r2["rows"]] = r2["partner"]
    check("NEGATIVE CONTROL: --lag 3 does not find the partner at lags of 6 or more",
          (acc2 & big & (par2 == truth[:, 0])).sum() <= 0.1 * (big & (truth[:, 0] >= 0)).sum())
    print("the command")
    with tempfile.TemporaryDirectory() as td:
        b = os.path.join(td, "s")
        with open(b + ".yaml", "w") as fh:
            fh.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                     "spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2, 3, 4, 5, 6, 7]\n"
                     f"      nSamples: {NS}\n      peakSampleIndex: {PEAK}\n")
        nio.write_res_file(nio.session_path(b, "res", 1, variant="stderiv"), np.round(times * SR).astype(np.int64))
        np.r_[clu.max() + 1, clu].astype(np.int32).tofile(nio.session_path(b, "clu", 1, variant="stderiv", tag="cur"))
        spk.tofile(nio.session_path(b, "spk", 1, variant="standard"))
        env = dict(os.environ, PYTHONPATH=SRC)
        p = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_collide", b, "1", "--clu-stage", "cur"],
                           capture_output=True, text=True, env=env)
        check("fiber-collide runs", p.returncode == 0, p.stderr[-800:])
        out_clu = nio.session_path(b, "clu", 1, variant="stderiv", tag="cur_coll")
        check("stage cur_coll: its .clu is the sort's", os.path.exists(out_clu)
              and np.array_equal(np.fromfile(out_clu, np.int32)[1:], clu))
        e = nio.read_eap(b, 1, tag="cur_coll")
        tcl = nio.read_tcl(b, 1)
        col = {int(x["provenance_clu"]): int(x["col"]) for x in tcl["entries"] if x.get("status") == "active"}
        rows = fc.read_table(nio.session_path(b, "collide", 1, variant="stderiv", tag="cur_coll") + ".tsv")["row"]
        ok_e = e["ok"] and e["nSpikes"] == len(clu) and len(rows) > 300
        if ok_e:
            cells = e["cells"]
            pres = cells != nio.EAP_ABSENT
            ok_e = bool(np.all(pres[rows].sum(1) == 2)) and bool(np.all(pres[np.setdiff1d(np.arange(len(clu)), rows)].sum(1) <= 1))
            pl = rows[truth[rows, 0] == 3]
            ok_e = ok_e and np.mean(np.abs(cells[pl, col[3]].astype(int) - truth[pl, 1]) <= 1) >= 0.95
        check(".eap: the accepted rows hold their unit and the partner, at the planted lag; the others one class", ok_e)
        sc = nio.read_spkc(b, 1, variant="standard", tag="cur_coll")
        check(".spkc: rows are the accepted collisions", sc["ok"] and set(sc["rows"].tolist()) <= set(rows.tolist())
              and len(sc["rows"]) >= 0.9 * len(rows))
        p2 = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_collide", b, "1", "--clu-stage", "cur",
                             "--out-tag", "cur"], capture_output=True, text=True, env=env)
        check("NEGATIVE CONTROL: --out-tag equal to --clu-stage is refused", p2.returncode != 0 and "must differ" in p2.stderr)
    print("test_collide:", "PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
