"""fiber-realign keeps the sub-sample part of each spike time in the .rsf beside the .res.

fiber-realign --upsample 4 --reextract on spikes planted between samples: the .res takes the whole
samples, the .rsf beside it the rest (each within 0.15 sample of the planted time), every window is
cut there, so the windows of a unit agree at its peak sample, a second realign moves nothing, and
--recut with the .rsf re-cuts the same bytes.  NEGATIVE CONTROL: the same realign without --upsample
keeps whole samples and writes no .rsf -- the windows of a unit then disagree at its peak sample by
several times as much.
"""
import os
import sys
import tempfile

import numpy as np
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_realign as frl   # noqa: E402
from fiber_kit import neuro_io as nio        # noqa: E402

fails = 0


def check(ok, what, extra=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what + ("" if ok or not extra else "\n        " + str(extra)))
    fails += not ok


SR, NCH, NTOTAL, NSAMP, PK = 20000, 3, 4, 32, 11
FRACS = (0.0, 0.5, -0.25, 0.375, -0.4375, 0.125)


def session(td):
    rng = np.random.default_rng(7)
    base = os.path.join(td, "rs")
    n_t = 200000
    fil = rng.normal(0, 3, (n_t, NTOTAL))
    t = np.arange(-10, 22, dtype=float)
    true, lab, frac = [], [], []
    for u, sh in ((2, [1.0, 0.6, 0.3]), (3, [0.3, 0.6, 1.0])):
        tt = np.sort(rng.choice(np.arange(1000 + 50 * u, n_t - 1000, 300), 200, replace=False))
        ff = np.array(FRACS)[np.arange(tt.size) % len(FRACS)]
        for s, f in zip(tt, ff):
            w = -3000 * np.exp(-0.5 * ((t - f) / 2.5) ** 2) + 800 * np.exp(-0.5 * ((t - f - 6) / 3.0) ** 2)
            fil[s + t.astype(int), :NCH] += w[:, None] * np.array(sh)[None, :]
        true.append(tt); lab.append(np.full(tt.size, u)); frac.append(ff)
    o = np.argsort(np.concatenate(true), kind="stable")
    true = np.concatenate(true)[o]; lab = np.concatenate(lab)[o]; frac = np.concatenate(frac)[o]
    fil = fil.round().clip(-32768, 32767).astype(np.int16)
    fil.tofile(base + ".fil")
    true.astype(np.int64).tofile(base + ".res.1")
    c = frl.timestamp_index(PK)
    nio.write_spk(base, 1, np.stack([fil[r - c:r - c + NSAMP, :NCH] for r in true]), variant="standard")
    nio.write_clu_file(base + ".clu.standard.1", lab)
    with open(base + ".yaml", "w") as fh:
        fh.write(f"acquisitionSystem: {{nBits: 16, nChannels: {NTOTAL}, samplingRate: {SR}}}\n"
                 "spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2]\n"
                 f"      nSamples: {NSAMP}\n      peakSampleIndex: {PK}\n")
    return base, fil, true, frac


def quiet(f, *a):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        f(*a)
    return buf.getvalue()


def main():
    # fiber-realign
    with tempfile.TemporaryDirectory() as td:
        base, fil, true, frac = session(td)
        args = [base, "1", "--clu", base + ".clu.standard.1", "--variant", "standard", "--min-score", "0.1",
                "--variants", "standard"]
        out = quiet(frl.main, args + ["--reextract"])
        spk = np.asarray(nio.open_spk_file(base + ".spk.standard.1", NSAMP, NCH)).astype(float)
        c = frl.timestamp_index(PK)
        check(not os.path.exists(base + ".rsf.1"),
              "NEGATIVE CONTROL: without --upsample the realign keeps whole samples and writes no .rsf")
        lab = nio.read_clu_file(base + ".clu.standard.1", n_spikes=true.size)[1]

        def spread(w):                                  # per unit: sd of the trough sample on its largest channel
            return max(float(np.std(w[lab == u, c, :].min(1))) for u in (2, 3))
        sd_int = spread(spk)
        out = quiet(frl.main, args + ["--reextract", "--upsample", "4"])
        res1 = nio.read_res_file(base + ".res.1")
        r = nio.read_rsf(base + ".rsf.1")
        check(r["ok"] and r["offsets"].size == true.size, "--upsample 4 --reextract writes the .rsf beside the .res", out[-1500:])
        if r["ok"]:
            t_got = res1 + r["offsets"].astype(float)
            err = np.abs(t_got - (true + frac))
            err -= np.median(t_got - (true + frac))                  # the unit's own reference may sit a hair off
            check(np.percentile(np.abs(err), 95) <= 0.15,
                  f"the .res + .rsf time is the planted time (95th percentile {np.percentile(np.abs(err), 95):.3f} sample)")
            spk = np.asarray(nio.open_spk_file(base + ".spk.standard.1", NSAMP, NCH)).astype(float)
            want = nio.cut_fractional(fil, [0, 1, 2], res1, NSAMP, c, offsets=r["offsets"])
            check(np.array_equal(spk, want), "every window is cut at res + offset (cut_fractional)")
            sd_sub = spread(spk)
            check(sd_sub < 0.4 * sd_int, f"the windows of a unit agree at its peak sample: sd {sd_sub:.0f} "
                                         f"(whole samples, NEGATIVE CONTROL: {sd_int:.0f})")
            before = Path(base + ".spk.standard.1").read_bytes()
            quiet(frl.main, [base, "1", "--clu", base + ".clu.standard.1", "--variant", "standard", "--recut",
                             "--variants", "standard"])
            check(Path(base + ".spk.standard.1").read_bytes() == before
                  and np.array_equal(nio.read_res_file(base + ".res.1"), res1)
                  and np.array_equal(nio.read_rsf(base + ".rsf.1")["offsets"], r["offsets"]),
                  "--recut with the .rsf re-cuts the same bytes and keeps .res and .rsf")
            out = quiet(frl.main, args + ["--reextract", "--upsample", "4"])
            r2 = nio.read_rsf(base + ".rsf.1")
            moved = np.abs((nio.read_res_file(base + ".res.1") + r2["offsets"]) - t_got)
            check(np.percentile(moved, 95) <= 0.13, f"a second realign moves nothing (95th percentile "
                                                    f"{np.percentile(moved, 95):.3f} sample)")
    print("test_realign_rsf:", "PASS" if not fails else f"{fails} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
