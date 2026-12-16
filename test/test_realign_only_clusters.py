"""fiber-realign --only-clusters: Klusters' realign after an edit touches only the clusters the edit made.

Two units of 300 spikes, each detected with +-2 samples of jitter.  A side-by-side commit (--out-tag,
--shift-spk) with --only-clusters 2:

  * cluster 2's spikes move (the jitter is taken out), cluster 3's keep their time and window exactly;
  * the shared .res and .spk are left as they are; the tagged .res/.spk are written;
  * '@file' lists work like '2,5' lists; an empty list is refused.
Negative control: without --only-clusters cluster 3's spikes move too.
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_realign as frl            # noqa: E402
from fiber_kit import neuro_io as nio                 # noqa: E402

SR, NCH, NTOTAL, NSAMP, PK = 20000, 3, 4, 42, 21
fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def session(td):
    rng = np.random.default_rng(5)
    base = os.path.join(td, "oc")
    n_t = 400000
    fil = rng.normal(0, 20, (n_t, NTOTAL))
    t = np.arange(-8, 9)
    det, lab = [], []
    for u, (amp, sh) in enumerate(((3000.0, [1.0, 0.6, 0.3]), (2400.0, [0.3, 0.7, 1.0])), start=2):
        tt = np.sort(rng.choice(np.arange(1000, n_t - 1000, 61), 300, replace=False))
        wav = -amp * np.exp(-0.5 * (t / 1.5) ** 2) + 0.3 * amp * np.exp(-0.5 * ((t - 5) / 2.5) ** 2)
        for s in tt:
            fil[s + t, :NCH] += wav[:, None] * np.array(sh)[None, :]
        det.append(tt + rng.integers(-2, 3, tt.size)); lab.append(np.full(tt.size, u))
    det = np.concatenate(det); lab = np.concatenate(lab); o = np.argsort(det, kind="stable")
    det, lab = det[o].astype(np.int64), lab[o]
    fil = fil.round().clip(-32768, 32767).astype(np.int16)
    det.tofile(base + ".res.1")
    c0 = frl.timestamp_index(PK)
    nio.write_spk(base, 1, np.stack([fil[d - c0:d - c0 + NSAMP, :NCH] for d in det]), variant="standard")
    nio.write_clu(base, 1, lab, variant="standard", tag="st")
    with open(base + ".yaml", "w") as fh:
        fh.write(f"acquisitionSystem: {{nBits: 16, nChannels: {NTOTAL}, samplingRate: {SR}}}\n"
                 "spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2]\n"
                 f"      nSamples: {NSAMP}\n      peakSampleIndex: {PK}\n")
    return base, det, lab


def _bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def commit(base, tag, *extra):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        frl.main([base, "1", "--clu", base + ".clu.standard.1.st", "--align-algo", "klusters", "--shift-spk",
                  "--variants", "standard", "--variant", "standard", "--no-emit-clu", "--no-park-duplicates",
                  "--out-tag", tag, "--min-score", "0.1", *extra])
    return buf.getvalue(), np.asarray(nio.read_res_file(nio.session_path(base, "res", 1, tag=tag)), np.int64) \
        if os.path.exists(nio.session_path(base, "res", 1, tag=tag)) else None


def main():
    with tempfile.TemporaryDirectory() as td:
        base, det, lab = session(td)
        res0, spk0 = _bytes(base + ".res.1"), _bytes(base + ".spk.standard.1")
        log, r1 = commit(base, "one", "--only-clusters", "2")
        if r1 is None:
            print("  FAIL: no tagged .res written\n" + log[-1500:]); return 1
        m2 = np.mean(r1[lab == 2] != det[lab == 2]); m3 = np.mean(r1[lab == 3] != det[lab == 3])
        check(m2 > 0.3 and m3 == 0, f"--only-clusters 2: cluster 2's spikes move ({m2:.0%}), cluster 3's keep their time ({m3:.0%})")
        s1 = np.fromfile(nio.session_path(base, "spk", 1, variant="standard", tag="one"), np.int16).reshape(-1, NSAMP, NCH)
        s0 = np.frombuffer(spk0, np.int16).reshape(-1, NSAMP, NCH)
        check(np.array_equal(s1[lab == 3], s0[lab == 3]) and not np.array_equal(s1[lab == 2], s0[lab == 2]),
              "cluster 3's windows are written unchanged, cluster 2's rolled")
        check(_bytes(base + ".res.1") == res0 and _bytes(base + ".spk.standard.1") == spk0,
              "the shared .res and .spk are left as they are")
        check("1 cluster(s) realigned" in log, "the run says how many clusters it realigned")
        with open(os.path.join(td, "ids"), "w") as fh:
            fh.write("# the merged cluster\n2\n")
        _, r2 = commit(base, "two", "--only-clusters", "@" + os.path.join(td, "ids"))
        check(r2 is not None and np.array_equal(r2, r1), "an @file list does the same")
        _, r3 = commit(base, "all")
        check(np.mean(r3[lab == 3] != det[lab == 3]) > 0.3, "without --only-clusters cluster 3 moves too (negative control)")
        try:
            frl._only_clusters(","); ok = False
        except SystemExit:
            ok = True
        check(ok and frl._only_clusters("") is None and frl._only_clusters("2, 5") == {2, 5}, "the list is parsed; an empty one is refused")
    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
