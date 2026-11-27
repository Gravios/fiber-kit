"""fiber-realign keeps the .res in time order.

A realign moves spike times and never rows: a spike moved past the spike of the row before or after
it would leave the .res out of order, and means the alignment slipped onto a colliding spike.  Such a
spike stays where it is (fiber_realign.keep_in_order; Klusters' realign and nudge do the same).

  * keep_in_order: moves between the neighbours are kept; one past the next or the previous row is put
    back; landing on a neighbour's time is in order; putting one back can put its neighbour back;
    an inversion that was in the .res before does not hold a spike back;
  * a session of two units on one grid of times (some of their spikes coincide), every .res time
    jittered by -3..+3 samples, unit 3 in cluster 0 (so it is not aligned and its rows stay
    where they are): NEGATIVE CONTROL, the offsets the alignment finds, applied to every spike,
    leave the .res out of order; realign() returns a corrected .res in order, its offsets zero
    for the spikes it held back, and moves the others.
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_realign as frl   # noqa: E402
from fiber_kit import neuro_io as nio        # noqa: E402

SR, NCH, NTOTAL, NSAMP, PK = 20000, 3, 4, 42, 21
fails = 0


def check(name, cond, out=""):
    global fails
    print(("  ok:   " if cond else "  FAIL: ") + name + ("" if cond else f"\n        {out}"))
    fails += not cond


def inversions(t):
    return int(np.count_nonzero(np.diff(np.asarray(t, np.int64)) < 0))


def _session(td):
    rng = np.random.default_rng(5)
    base = os.path.join(td, "ro")
    n_t = 400000
    fil = rng.normal(0, 20, (n_t, NTOTAL))
    t = np.arange(-8, 9)
    wav = -3000 * np.exp(-0.5 * (t / 1.5) ** 2) + 900 * np.exp(-0.5 * ((t - 5) / 2.5) ** 2)
    times, lab, true = [], [], []
    for u, sh in ((2, [1.0, 0.6, 0.3]), (3, [0.3, 0.6, 1.0])):
        tt = np.sort(rng.choice(np.arange(2000, n_t - 2000, 60), 500, replace=False))   # one grid: some coincide
        for s in tt:
            fil[s + t, :NCH] += wav[:, None] * np.array(sh)[None, :]
        true.append(tt)
        times.append(tt + rng.integers(-3, 4, tt.size))
        lab.append(np.full(tt.size, u if u == 2 else 0))   # unit 3 in cluster 0: it is not aligned
    o = np.argsort(np.concatenate(times), kind="stable")
    res = np.concatenate(times)[o].astype(np.int64)
    lab = np.concatenate(lab)[o]
    fil = fil.round().clip(-32768, 32767).astype(np.int16)
    fil.tofile(base + ".fil")
    res.tofile(base + ".res.1")
    c = frl.timestamp_index(PK)
    nio.write_spk(base, 1, np.stack([fil[r - c:r - c + NSAMP, :NCH] for r in res]), variant="standard")
    nio.write_clu_file(base + ".clu.standard.1", lab)
    with open(base + ".yaml", "w") as fh:
        fh.write(f"acquisitionSystem: {{nBits: 16, nChannels: {NTOTAL}, samplingRate: {SR}}}\n"
                 "spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2]\n"
                 f"      nSamples: {NSAMP}\n      peakSampleIndex: {PK}\n")
    return base, res, lab


def main():
    r = np.array([100, 110, 120, 130, 140])
    new, held = frl.keep_in_order(r, [100, 113, 127, 130, 140])
    check("keep_in_order: moves between the neighbours are kept", not held.any() and list(new) == [100, 113, 127, 130, 140])
    new, held = frl.keep_in_order(r, [100, 125, 120, 130, 140])
    check("keep_in_order: a spike moved past the next row's is put back", list(held) == [0, 1, 0, 0, 0] and new[1] == 110)
    new, held = frl.keep_in_order(r, [100, 110, 105, 130, 140])
    check("keep_in_order: a spike moved before the previous row's is put back", held[2] and new[2] == 120)
    new, held = frl.keep_in_order(r, [100, 120, 120, 130, 140])
    check("keep_in_order: the same time as a neighbour is in order", not held.any())
    new, held = frl.keep_in_order(r, [100, 110, 133, 145, 140])
    check("keep_in_order: putting one back can put its neighbour back", list(held) == [0, 0, 1, 1, 0] and list(new) == list(r))
    new, held = frl.keep_in_order(np.array([100, 125, 120, 130]), [100, 127, 120, 130])
    check("keep_in_order: an inversion that was there before does not hold a spike back", not held.any() and new[1] == 127)

    with tempfile.TemporaryDirectory() as td:
        base, res0, lab = _session(td)
        res, off, ioff, res_corr, spk, _, labels = frl.realign(base, 1, NSAMP, NCH, base + ".clu.standard.1",
                                                              max_shift=4, method="klusters", peak=PK, min_score=0.1,
                                                              verbose=False)
        _, ioff_free = frl.klusters_offsets(np.asarray(spk), labels, frl.timestamp_index(PK), 4, 2, 20, 0.1, 1)
        free = res + np.asarray(ioff_free, np.int64)
        check("NEGATIVE CONTROL: the alignment's offsets applied to every spike leave the .res out of order",
              inversions(free) > 0, f"{inversions(free)} inversions")
        held = (np.asarray(ioff_free) != 0) & (np.asarray(ioff) == 0)
        check("realign(): the corrected .res is in order", inversions(res_corr) == 0, f"{inversions(res_corr)} inversions")
        check("realign(): the spikes held back have no offset, and the others moved",
              held.any() and np.count_nonzero(ioff) > 0 and np.array_equal(res_corr, res + np.asarray(ioff, np.int64))
              and not np.any(np.asarray(off)[held]),
              f"held {int(held.sum())}, moved {int(np.count_nonzero(ioff))}")
    print("FAILED" if fails else "PASSED", f"({fails} failure(s))" if fails else "")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
