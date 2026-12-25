"""fiber-rounds: round 2's spikes given to round 1's curated units, and the two rounds merged.

A synthetic 150 s group (test_unmix's units).  Round 1's signal holds units A, B, C; round 1 detected
and curated most of their spikes.  Round 2's signal is round 1's with those spikes subtracted, so it
holds what round 1 missed -- spikes of A, B and C -- and a cell D that round 1 never had, plus residues
of a subtraction (25 % or 70 % of the spike) on some round-1 spikes: the strong ones look like the unit
and are caught by the refractory guard.  Round 2 detects all of them, and detections of pure
noise as a NEGATIVE CONTROL.

Checked: the names (parent_base); with --assign template and (with JAX) cnn, round 2's spikes of A, B, C
go to their unit, D's do not, residues are not given to the unit they sit on, noise detections stay
new; the guards (refractory, cap); the .clu ids (relabel); the merge rules (ids kept only for units the
assign stage could give spikes to, a new id otherwise, duplicates dropped, time order, rounds); and the
command, both --do assign and --do merge, on files.

Reserved clusters (fiber_chunks: the spikes a sort did not sort, 16777116-16777215) in round 1 are not
units (reserved_checks): no round-2 spike is given to one, new ids are counted from round 1's highest
unit and stay below the block, and the merge keeps the reserved ids.  A spike of round 1's reserved
cluster that round 2 detected again is in the merged sort once: round 1's row takes the cluster round 2
gave it and round 2's row is left out.  NEGATIVE CONTROLS: the same spikes under an ordinary id are a
unit and keep both rows; the reserved cluster passed as a unit (the rule before) takes the spikes of a
cell round 1 never separated; a round-2 spike 4 samples away, or nearer to another round-1 row, is not
the same spike; a spike round 2 left unsorted or in the residues does not move round 1's row.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from fiber_kit import fiber_chunks as fch          # noqa: E402
from fiber_kit import fiber_deconv as fd           # noqa: E402
from fiber_kit import fiber_rounds as fr           # noqa: E402
from fiber_kit import neuro_io as nio              # noqa: E402
from test_deconv import NSAMP, PEAK, SR, C, noise, place, raw_template   # noqa: E402
from test_unmix import A, B, CC, D, SHAPES         # noqa: E402

TRUE_NEW, TRUE_RESIDUE, TRUE_NOISE = -1, -2, -3


def build(rng, dur_s=150.0):
    """(fil1, fil2, res1, clu1, spk1, res2, truth2): round 1's and round 2's signals (int16), round 1's
    curated detections and raw waveforms, round 2's detections with the truth (a unit, or TRUE_*)."""
    dur = int(dur_s * SR)
    base_noise = noise(rng, dur, 14.0)
    fil1, fil2 = base_noise.copy(), base_noise.copy()
    T = {k: raw_template(*v) for k, v in SHAPES.items()}
    r1, r2 = [], []
    t = 2000.0
    while t < dur - 3000:
        case = rng.choice(["kept", "missed", "D", "residue", "noise"], p=[0.70, 0.12, 0.08, 0.04, 0.06])
        k = int(rng.choice([A, B, CC]))
        tf = t + rng.uniform(0, 1)
        a = rng.normal(1.0, 0.06)
        if case == "kept":
            place(fil1, T[k], tf, a); r1.append((tf, k))
        elif case == "residue":              # a round-1 spike, 25 % or 70 % of it left behind by the subtraction
            g = float(rng.choice([0.25, 0.7]))
            place(fil1, T[k], tf, a); place(fil2, T[k], tf, g * a); r1.append((tf, k)); r2.append((tf, TRUE_RESIDUE))
        elif case == "missed":
            place(fil1, T[k], tf, a); place(fil2, T[k], tf, a); r2.append((tf, k))
        elif case == "D":
            place(fil1, T[D], tf, a); place(fil2, T[D], tf, a); r2.append((tf, TRUE_NEW))
        else:
            r2.append((tf, TRUE_NOISE))
        t += rng.uniform(4 * NSAMP, 9 * NSAMP)
    q = lambda x: np.clip(np.round(x), -32768, 32767).astype(np.int16)   # noqa: E731
    fil1, fil2 = q(fil1), q(fil2)
    res1 = np.array([int(round(e[0])) for e in r1], np.int64)
    clu1 = np.array([e[1] for e in r1], np.int64)
    res2 = np.array([int(round(e[0])) for e in r2], np.int64)
    truth2 = np.array([e[1] for e in r2], np.int64)
    spk1 = np.stack([fil1[x - PEAK:x - PEAK + NSAMP] for x in res1])
    return fil1, fil2, res1, clu1, spk1, res2, truth2


def reserved_checks(check, fil1, fil2, res1, clu1, res2, truth2):
    """Round 1 with a reserved cluster (fiber_chunks.COLLIDED: the collided spikes that fit no unit)."""
    RSV = fch.COLLIDED
    units = sorted([A, B, CC])
    top = units[-1]
    read2 = fd.memmap_reader(fil2, np.arange(C))
    cut1 = lambda times: np.stack([fil1[x - PEAK:x - PEAK + NSAMP] for x in times])   # noqa: E731

    def with_rows(times, cid):
        """Round 1 with rows at `times` added in cluster cid: (res, clu, spk), in time order."""
        r = np.r_[res1, times]
        o = np.argsort(r, kind="stable")
        return r[o], np.r_[clu1, np.full(len(times), cid, np.int64)][o], cut1(r[o])

    def stops(f):
        try:
            f()
        except SystemExit as e:
            return "reserved block" in str(e)
        return False

    # the ids
    k = np.array([0, 1, A, B, CC, RSV, fch.RESERVED_LO + 14], np.int64)
    k77 = np.where(fch.is_reserved(k), 77, k)
    check("units_of: not 0, 1 or a reserved id; top_id: the highest id below the reserved block (1 without a unit)",
          fr.units_of(k) == units and fr.top_id(k) == top and fr.top_id(np.array([0, 1, RSV])) == 1
          and fr.top_id(np.zeros(0, np.int64)) == 1)
    check("NEGATIVE CONTROL: the same spikes under an ordinary id (77) are a unit, and the top id",
          fr.units_of(k77) == units + [77] and fr.top_id(k77) == 77)
    check("an id above the reserved block in round 1: stops, and says to renumber",
          stops(lambda: fr.top_id(np.array([A, fch.RESERVED_HI + 1], np.int64))))

    uu = dict(kind=np.array([fr.ONE, fr.RESIDUE, fr.UNEXPLAINED, fr.UNEXPLAINED, fr.UNEXPLAINED], np.int8),
              unit=np.array([A, A, -1, -1, -1], np.int64))
    lab, R, mp = fr.relabel(uu, np.array([RSV, 5, RSV, 5, 1]), top=10)
    check("relabel: a round-2 reserved cluster keeps its id (a given spike of it goes to its unit), the others "
          "are numbered from top+2", lab.tolist() == [A, 11, RSV, 12, 1] and R == 11 and mp == {5: 12, RSV: RSV, 1: 1})
    labn, _, mpn = fr.relabel(uu, np.array([77, 5, 77, 5, 1]), top=10)
    check("NEGATIVE CONTROL: relabel: the same cluster under an ordinary id (77) is renumbered",
          labn.tolist() == [A, 11, 13, 12, 1] and mpn[77] == 13)
    check("NEGATIVE CONTROL: relabel counted from the reserved id (the rule before: top = round 1's highest id) "
          "would number above the block: stops", stops(lambda: fr.relabel(uu, np.array([RSV, 5, RSV, 5, 1]), top=RSV))
          and stops(lambda: fr.relabel(uu, None, top=RSV)))

    m1 = np.array([100, 300, 500, 700], np.int64); k1 = np.array([A, RSV, B, RSV], np.int64)
    m2 = np.array([300, 200, 700, 600], np.int64); k2 = np.array([RSV, A, 9, RSV], np.int64)
    new = max(A, B) + 1
    top1 = fr.top_id(k1)
    st = {}
    o, labm, rd, mp, nd = fr.merge(m1, k1, m2, k2, units={A, B}, top=top1, stats=st)
    check("merge: a round-2 reserved cluster keeps its id; a new cluster is numbered from round 1's highest unit "
          "on.  Round 1's reserved row that round 2 detected again and sorted (700 -> cluster 9) takes that "
          "cluster and round 2's row is left out; the one round 2 left reserved (300) stays, once",
          np.r_[m1, m2][o].tolist() == [100, 200, 300, 500, 600, 700] and labm.tolist() == [A, A, RSV, B, RSV, new]
          and rd.tolist() == [1, 2, 1, 1, 2, 1] and nd == 1 and mp == {RSV: RSV, A: A, 9: new}
          and st == dict(again=2, moved=1, in_unit=1), f"{labm.tolist()} {mp} {st}")
    o, lab0, rd0, _, _ = fr.merge(m1, k1, m2, k2, units={A, B}, top=top1, same_spike=None)
    check("NEGATIVE CONTROL: merge without the rule (same_spike=None): the spike at 700 is in the sort twice, "
          "round 1's row reserved and round 2's in its cluster",
          np.r_[m1, m2][o].tolist() == [100, 200, 300, 500, 600, 700, 700] and lab0.tolist() == [A, A, RSV, B, RSV, RSV, new]
          and rd0.tolist() == [1, 2, 1, 1, 2, 1, 2], f"{lab0.tolist()}")
    one = lambda t, c, **kw: fr.merge(m1, k1, np.array([t], np.int64), np.array([c], np.int64), units={A, B},  # noqa: E731
                                      top=top1, **kw)
    o, lab4, rd4, _, _ = one(704, 9)
    check("NEGATIVE CONTROL: a round-2 spike 4 samples from the reserved row is another spike: both rows stay",
          np.r_[m1, [704]][o].tolist() == [100, 300, 500, 700, 704] and lab4.tolist() == [A, RSV, B, RSV, new])
    st = {}
    o, labr, _, _, ndr = one(701, 9, drop=(9,), stats=st)
    check("NEGATIVE CONTROL: found again but in the residue cluster (dropped): round 1's row stays reserved",
          labr.tolist() == [A, RSV, B, RSV] and ndr == 1 and st == dict(again=1, moved=0, in_unit=0), f"{labr.tolist()} {st}")
    st = {}
    o, labu, rdu, _, _ = one(699, 1, stats=st)
    check("found again and in round 2's cluster 1 (MUA): round 1's row takes 1, counted as moved, not as a unit's",
          labu.tolist() == [A, RSV, B, 1] and rdu.tolist() == [1, 1, 1, 1] and st == dict(again=1, moved=1, in_unit=0),
          f"{labu.tolist()} {st}")
    k77 = np.where(k1 == RSV, 77, k1)
    o, labp, _, _, _ = fr.merge(m1, k77, np.array([700], np.int64), np.array([9], np.int64), units={A, B}, top=77)
    check("NEGATIVE CONTROL: the same rows under an ordinary id (77) keep it, and round 2's row stays beside",
          np.r_[m1, [700]][o].tolist() == [100, 300, 500, 700, 700] and labp.tolist() == [A, 77, B, 77, 78], f"{labp.tolist()}")
    _, lab77, _, mp77, _ = fr.merge(m1, np.where(k1 == RSV, 77, k1), m2, np.where(k2 == RSV, 77, k2), units={A, B}, top=77)
    check("NEGATIVE CONTROL: merge: the same round-2 cluster under an ordinary id (77) gets a new id (9 -> 78, 77 -> 79)",
          mp77 == {A: A, 9: 78, 77: 79} and lab77.tolist().count(79) == 2 and lab77.tolist().count(77) == 2,
          f"{mp77} {lab77.tolist()}")
    check("NEGATIVE CONTROL: merge counted from the reserved id would number from 2**24 on: stops",
          stops(lambda: fr.merge(m1, k1, m2, k2, units={A, B}, top=int(k1.max()))))
    r1rows, r2rows = fr.found_again(m1, k1, np.array([301, 200, 704, 600], np.int64))
    check("found_again: round 1's reserved rows with a round-2 spike within 3 samples (300 ~ 301; not 700 ~ 704)",
          r1rows.tolist() == [1] and r2rows.tolist() == [0])
    fa = lambda t1, c1, t2: tuple(x.tolist() for x in fr.found_again(np.array(t1, np.int64), np.array(c1, np.int64),  # noqa: E731
                                                                      np.array(t2, np.int64)))
    check("found_again is one to one: of two reserved rows that claim one round-2 spike the nearer has it "
          "(the earlier row at a tie)", fa([700, 705], [RSV, RSV], [703]) == ([1], [0])
          and fa([700, 704], [RSV, RSV], [702]) == ([0], [0]))
    check("a round-2 spike nearer to a round-1 row of another cluster is not the reserved row's "
          "(it may be that spike's residue)", fa([700, 703], [RSV, A], [702]) == ([], []))
    check("NEGATIVE CONTROL: with the other row farther than the reserved one it is",
          fa([700, 705], [RSV, A], [702]) == ([0], [0]))
    check("NEGATIVE CONTROL: found_again without a reserved cluster in round 1, or without round-2 spikes: none",
          len(fr.found_again(m1, np.where(k1 == RSV, 77, k1), m2)[0]) == 0
          and len(fr.found_again(m1, k1, np.zeros(0, np.int64))[0]) == 0)

    # assign: half of D's spikes (a cell round 1 never separated) sit in round 1's reserved cluster, detected
    # but not sorted; round 2 found the other half.  A reserved cluster is a mixture, not a unit to give to.
    isD = np.flatnonzero(truth2 == TRUE_NEW)
    held = isD[::2]
    r1d, c1d, s1d = with_rows(res2[held], RSV)
    keep2 = np.ones(len(res2), bool)
    keep2[held] = False
    r2d, t2d = res2[keep2], truth2[keep2]
    kw = dict(n_samples=fil2.shape[0], block_min=3.0, min_n=30, how="template")
    un = fr.assign(read2, r1d, c1d, s1d, r2d, NSAMP, PEAK, SR, units=fr.units_of(c1d), **kw)
    uo = fr.assign(read2, r1d, c1d, s1d, r2d, NSAMP, PEAK, SR, units=sorted(set(c1d.tolist()) - {0, 1}), **kw)
    gn, go, d2 = np.isin(un["kind"], fr.GIVEN), np.isin(uo["kind"], fr.GIVEN), t2d == TRUE_NEW
    abc = np.isin(t2d, units)
    to_rsv = float((go & (uo["unit"] == RSV))[d2].mean())
    print(f"      round 1 holds {len(held)} of D's spikes in cluster {RSV}; of round 2's {int(d2.sum())}: given to a unit "
          f"{float(gn[d2].mean()):.1%}; with the reserved cluster passed as a unit, given to it {to_rsv:.1%}")
    check("assign: none of D's round-2 spikes is given to round 1's reserved cluster, <= 10 % to a unit; the "
          "spikes of A, B, C go to their unit as before (>= 85 %)",
          not (un["unit"] == RSV).any() and float(gn[d2].mean()) <= 0.10
          and float((gn & (un["unit"] == t2d))[abc].mean()) >= 0.85)
    check("NEGATIVE CONTROL: the reserved cluster passed as a unit (the rule before) is given >= 30 % of them",
          to_rsv >= 0.30)

    # the command: a third of round 2's spikes of A, B, C are also rows of round 1's reserved cluster -- round 1
    # detected them and did not sort them, the strip left them in the recording, round 2 detected them again
    again = np.flatnonzero(np.isin(truth2, units))[::3]
    r1a, c1a, s1a = with_rows(res2[again], RSV)
    spk2 = np.stack([fil2[x - PEAK:x - PEAK + NSAMP] for x in res2]).astype(np.int16)
    with tempfile.TemporaryDirectory() as td:
        y = ("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\nspikeDetection:\n  channelGroups:\n"
             "    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: 42\n      peakSampleIndex: 21\n      nFeatures: 3\n")
        b1, b2 = os.path.join(td, "syn-e"), os.path.join(td, "syn-es1")
        for b in (b1, b2):
            Path(f"{b}.yaml").write_text(y)
        r1a.tofile(f"{b1}.res.1"); s1a.astype(np.int16).tofile(f"{b1}.spk.1")
        s1a.astype(np.int16).tofile(f"{b1}.spk.stderiv.1")
        nio.write_clu(b1, 1, c1a, variant="stderiv", tag="curated")
        fil2.tofile(f"{b2}.fil"); res2.tofile(f"{b2}.res.1")
        spk2.tofile(f"{b2}.spk.1"); spk2.tofile(f"{b2}.spk.stderiv.1")
        env = {k_: v for k_, v in os.environ.items() if not k_.startswith("FK_")}
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        run = lambda *x: subprocess.run([sys.executable, "-m", "fiber_kit.fiber_rounds", b2, "1", *x],  # noqa: E731
                                        capture_output=True, text=True, env=env, timeout=1800)
        r = run("--assign", "template", "--block-min", "3", "--r1-stage", "curated")
        if r.returncode:
            print(r.stderr[-3000:])
        _, got = nio.read_clu_file(f"{b2}.clu.stderiv.1.r1")
        h = fr.read_manifest_header(f"{b2}.rounds.stderiv.1.r1.tsv")
        check("--do assign, round 1 with a reserved cluster: it is not among the units, the residue cluster is "
              "top + 1, no id reaches the block, and the log says the cluster is no unit",
              r.returncode == 0 and h["units"] == ",".join(map(str, units)) and int(h["residue_cluster"]) == top + 1
              and int(got.max()) == top + 2 and f"{RSV}: {len(again):,} spikes) are not units" in r.stderr, r.stderr[-800:])
        right = float((got[again] == truth2[again]).mean())
        check(f"the spikes round 1 held unsorted and round 2 detected again go to their unit ({right:.1%} >= 85 %)",
              right >= 0.85)
        nio.write_clu(b1, 1, np.where(c1a == RSV, 77, c1a), variant="stderiv", tag="plain")
        r7 = run("--assign", "template", "--block-min", "3", "--r1-stage", "plain", "--out", "r77")
        h7 = fr.read_manifest_header(f"{b2}.rounds.stderiv.1.r77.tsv")
        check("NEGATIVE CONTROL: the same rows under an ordinary id (77): a unit, and the ids are counted from it",
              r7.returncode == 0 and h7["units"] == ",".join(map(str, units + [77])) and int(h7["residue_cluster"]) == 78
              and "are not units" not in r7.stderr, r7.stderr[-800:])
        r = run("--do", "merge", "--r1-stage", "curated")
        if r.returncode:
            print(r.stderr[-3000:])
        tm = nio.read_res_file(f"{b1}.res.1.rounds")
        _, km = nio.read_clu_file(f"{b1}.clu.stderiv.1.rounds")
        _, rnd = nio.read_clu_file(f"{b1}.rnd.stderiv.1.rounds")
        sm = nio.open_spk_file(f"{b1}.spk.standard.1.rounds", NSAMP, C)
        n_res = int((got == top + 1).sum())                   # the residue cluster, which the merge leaves out
        n_a = len(again)
        moved = int((got[again] != top + 1).sum())            # a left-in spike in the residues does not move its row
        rows = np.flatnonzero(np.isin(tm, res2[again]))       # the merged rows at those spikes' times
        t_of = {int(t): int(c) for t, c in zip(res2[again], got[again])}
        want = np.array([t_of[int(t)] for t in tm[rows]])
        want = np.where(want == top + 1, RSV, want)
        said = (f"held {n_a:,} spikes of no unit ({RSV}: {n_a:,}): round 2 detected {n_a:,} of them again (a round-2 "
                f"spike within 3 samples).  {moved:,} of those rows take the cluster round 2 gave the spike "
                f"({moved:,} a unit's) and round 2's {n_a:,} rows are left out; {n_a - moved:,} of round 1's rows "
                "stay in a reserved cluster")
        check(f"--do merge: each of the {n_a} spikes round 1 held unsorted and round 2 detected again is in the sort "
              f"once, in round 1's row, with the cluster round 2 gave it ({moved} moved); the log says so",
              r.returncode == 0 and len(tm) == len(r1a) + len(res2) - n_res - n_a and len(rows) == n_a
              and np.all(rnd[rows] == 1) and np.array_equal(km[rows], want)
              and int((km == RSV).sum()) == n_a - moved and said in r.stderr, r.stderr[-1500:])
        check("... round 1's rows are as they were (time and waveform), in their order",
              np.array_equal(tm[rnd == 1], r1a) and np.array_equal(np.asarray(sm)[rnd == 1], s1a.astype(np.int16)))
        r7 = run("--do", "merge", "--r1-stage", "plain", "--assign-tag", "r77", "--out", "m77")
        t77 = nio.read_res_file(f"{b1}.res.1.m77")
        _, g77 = nio.read_clu_file(f"{b2}.clu.stderiv.1.r77")
        twice = int(np.isin(t77, res2[again]).sum())
        check("NEGATIVE CONTROL: the same rows under an ordinary id: both rows stay (each such spike twice, less "
              "those in the residues), and the merge has no line on reserved clusters",
              r7.returncode == 0 and "reserved clusters held" not in r7.stderr
              and twice == 2 * n_a - int((g77[again] == 78).sum()) and len(t77) == len(r1a) + len(res2) - int((g77 == 78).sum()),
              r7.stderr[-800:])


def main():
    ok = 0

    def check(name, cond, detail=""):
        nonlocal ok
        if not cond:
            print(f"  FAIL {name} {detail}")
        assert cond, name
        ok += 1
        print(f"  ok  {name}")

    # names
    check("parent_base: rat01-es1 -> rat01-e (round 1); rat01-s1 -> rat01; rat01-es1s2 -> rat01-es1 (round 2)",
          fr.parent_base("/d/rat01-es1") == ("/d/rat01-e", 1) and fr.parent_base("rat01-s1") == ("rat01", 1)
          and fr.parent_base("rat01-es1s2") == ("rat01-es1", 2))
    check("NEGATIVE CONTROL: parent_base of a base that is no subtraction: none",
          fr.parent_base("rat01") == (None, None) and fr.parent_base("rat01-e") == (None, None)
          and fr.parent_base("rat-2026s1x") == (None, None) and fr.parent_base("rat01-qs1") == (None, None))

    rng = np.random.default_rng(5)
    fil1, fil2, res1, clu1, spk1, res2, truth2 = build(rng)
    read2 = fd.memmap_reader(fil2, np.arange(C))
    units = [A, B, CC]
    given_unit = np.isin(truth2, units)

    def rates(u, how):
        g = np.isin(u["kind"], fr.GIVEN)
        right = float((g & (u["unit"] == truth2))[given_unit].mean())
        wrong = float((g & (u["unit"] != truth2))[given_unit].mean())
        dg = float(g[truth2 == TRUE_NEW].mean())
        rg = float(g[truth2 == TRUE_RESIDUE].mean())
        ng = float(g[truth2 == TRUE_NOISE].mean())
        print(f"      {how}: missed spikes to their unit {right:.1%} (another unit {wrong:.1%}) | D given {dg:.1%} | "
              f"residues given {rg:.1%} | noise given {ng:.1%}")
        return right, wrong, dg, rg, ng

    kw = dict(units=units, n_samples=fil2.shape[0], block_min=3.0, min_n=30)
    ut = fr.assign(read2, res1, clu1, spk1, res2, NSAMP, PEAK, SR, how="template", log=print, **kw)
    right, wrong, dg, rg, ng = rates(ut, "template")
    check("template: >= 85 % of round 2's spikes of A, B, C go to their unit, <= 3 % to another", right >= 0.85 and wrong <= 0.03)
    check("template: <= 10 % of D's spikes (a cell round 1 never had) are given to a unit", dg <= 0.10)
    check("template: <= 5 % of the residues are given to a unit", rg <= 0.05)
    check("NEGATIVE CONTROL: template: <= 3 % of noise detections are given to a unit", ng <= 0.03)

    try:
        import jax  # noqa: F401
        import optax  # noqa: F401
        have_jax = True
    except ImportError:
        have_jax = False
    if have_jax:
        uc = fr.assign(read2, res1, clu1, spk1, res2, NSAMP, PEAK, SR, how="cnn", steps=800, width=32, log=print, **kw)
        right, wrong, dg, rg, ng = rates(uc, "cnn")
        check("cnn: >= 85 % of round 2's spikes of A, B, C go to their unit, <= 3 % to another", right >= 0.85 and wrong <= 0.03)
        check("cnn: <= 10 % of D's spikes are given to a unit", dg <= 0.10)
        check("cnn: <= 5 % of the residues are given to a unit", rg <= 0.05)
        check("NEGATIVE CONTROL: cnn: <= 3 % of noise detections are given to a unit", ng <= 0.03)
    else:
        print("  -- cnn: SKIP (no jax / optax)")

    # the guards, on a hand-made answer
    ref = int(round(1e-3 * SR))
    r1g = np.array([10_000, 50_000], np.int64)
    c1g = np.array([A, A], np.int64)
    r2g = np.array([10_000 + ref // 2, 30_000, 30_000 + ref // 3, 70_000], np.int64)
    u = dict(kind=np.array([fr.ONE] * 4, np.int8), unit=np.array([A] * 4, np.int64), resid=np.array([1.0, 2.0, 1.5, 3.0]))
    fr.guard(u, r1g, c1g, r2g, SR, refractory_ms=1.0, cap_ratio=0.5, cap_min=1)
    check("guard: within 1 ms of a round-1 spike of the unit -> refractory; of two round-2 spikes 1/3 ms apart the "
          "worse fit -> refractory; beyond the cap (1) the worse fit -> capped",
          u["kind"].tolist() == [fr.REFRACTORY, fr.REFRACTORY, fr.ONE, fr.CAPPED])
    u2 = dict(kind=np.array([fr.ONE] * 2, np.int8), unit=np.array([A, A], np.int64), resid=np.array([1.0, 1.0]))
    fr.guard(u2, r1g, c1g, np.array([20_000, 40_000], np.int64), SR, cap_min=50)
    check("NEGATIVE CONTROL: guard: spikes far apart, under the cap: untouched", u2["kind"].tolist() == [fr.ONE, fr.ONE])
    # the guard on many spikes: the same answer as the pairwise rule, in n log n
    import time
    gr = np.random.default_rng(1)
    tg = np.sort(gr.integers(0, 40_000, 400)).astype(np.int64)
    ug = dict(kind=np.full(400, fr.ONE, np.int8), unit=np.full(400, A, np.int64), resid=gr.random(400))
    fr.guard(ug, np.zeros(0, np.int64), np.zeros(0, np.int64), tg, SR, cap_min=10 ** 9)
    kept = []
    for r in np.argsort(ug["resid"], kind="stable"):
        if all(abs(int(tg[r]) - int(tg[q])) >= ref for q in kept):
            kept.append(r)
    want = np.full(400, fr.REFRACTORY, np.int8); want[kept] = fr.ONE
    check("guard on 400 crowded spikes: the same as testing every pair", np.array_equal(ug["kind"], want)
          and 0 < len(kept) < 400)
    nb = 60_000
    ub = dict(kind=np.full(nb, fr.ONE, np.int8), unit=np.full(nb, A, np.int64), resid=gr.random(nb))
    t0 = time.time()
    fr.guard(ub, np.zeros(0, np.int64), np.zeros(0, np.int64), np.sort(gr.integers(0, 10 ** 9, nb)).astype(np.int64),
             SR, cap_min=10 ** 9)
    check(f"guard on 60,000 spikes of one unit in {time.time() - t0:.1f} s (< 20 s; the pairwise loop took minutes)",
          time.time() - t0 < 20)

    # relabel
    uu = dict(kind=np.array([fr.ONE, fr.COLLISION, fr.RESIDUE, fr.REFRACTORY, fr.UNEXPLAINED, fr.CAPPED, fr.UNEXPLAINED], np.int8),
              unit=np.array([A, B, A, A, -1, CC, -1], np.int64))
    lab, R, mp = fr.relabel(uu, np.array([5, 5, 6, 7, 1, 8, 9]), top=10)
    check("relabel: given -> the unit, residues -> top+1, the rest keep their round-2 cluster from top+2 on (1 stays 1)",
          R == 11 and lab.tolist() == [A, B, 11, 11, 1, 12 + [5, 6, 7, 8, 9].index(8), 12 + [5, 6, 7, 8, 9].index(9)])
    lab0, _, _ = fr.relabel(uu, None, top=10)
    check("relabel without round-2 clusters: the rest in top+2", lab0.tolist() == [A, B, 11, 11, 12, 12, 12])

    # merge
    m1 = np.array([100, 300, 500], np.int64); k1 = np.array([A, B, 1], np.int64)
    m2 = np.array([300, 200, 400, 600], np.int64); k2 = np.array([B, A, CC, 1], np.int64)
    o, labm, rd, mp, nd = fr.merge(m1, k1, m2, k2, units={A, B}, top=5)
    t = np.r_[m1, m2][o]
    check("merge: time order; a round-2 spike on the same sample as a round-1 spike of the same cluster dropped",
          t.tolist() == [100, 200, 300, 400, 500, 600] and nd == 1 and rd.tolist() == [1, 2, 1, 2, 1, 2])
    check("merge: round-2 clusters that are round-1 units the assign stage could give keep their id; 1 stays 1",
          labm.tolist() == [A, A, B, 6, 1, 1] and mp[A] == A and mp[B] == B and mp[1] == 1)
    check("NEGATIVE CONTROL: merge: a round-2 cluster numbered like a round-1 unit it was not given (CC) gets a new id",
          mp[CC] == 6)
    o, labd, rdd, _, ndd = fr.merge(m1, k1, m2, k2, units={A, B}, top=5, drop=(CC,))
    check("merge: a dropped round-2 cluster (the residues) is left out; the others are as before",
          np.r_[m1, m2][o].tolist() == [100, 200, 300, 500, 600] and labd.tolist() == [A, A, B, 1, 1])
    o, labm, rd, mp, nd = fr.merge(np.array([100, 90, 500], np.int64), k1, np.array([95, 600], np.int64),
                                   np.array([A, B], np.int64), units={A, B}, top=5)
    check("merge: round 1's rows keep their order (one out of time order), round 2's go among them by time",
          np.r_[[100, 90, 500], [95, 600]][o].tolist() == [95, 100, 90, 500, 600] and rd.tolist() == [2, 1, 1, 1, 2],
          str(np.r_[[100, 90, 500], [95, 600]][o].tolist()))

    # the merged .fet: round 2's rows through round 1's PCA basis, checked on round 1 first
    from fiber_kit import fiber_pca as fp
    spk2 = np.stack([fil2[x - PEAK:x - PEAK + NSAMP] for x in res2]).astype(np.int16)
    W = spk1.astype(np.float64)
    means = W.mean(0).T                                                  # (C, NSAMP)
    evec = np.stack([np.linalg.svd(W[:, :, c] - means[c], full_matrices=False)[2][:3] for c in range(C)])
    basis = dict(nCh=C, data2use=NSAMP, nComp=3, centered=1, recShift=0, method=0, nInputChannels=0,
                 means=means, evec=evec)
    pk = lambda w: np.abs(w.astype(np.float64)).max(1).round()           # noqa: E731
    P1 = fp.cluster_features(spk1.astype(np.float32), basis, realign=False)
    fet1 = np.hstack([np.round(P1), pk(spk1), res1[:, None]]).astype(np.int64)
    rows2, why = fr.merged_fet(fet1, spk1, spk2, basis, res2)
    want = np.hstack([np.round(fp.cluster_features(spk2.astype(np.float32), basis, realign=False)), pk(spk2),
                      res2[:, None]]).astype(np.int64)
    check("merged .fet: round 2's rows are their waveforms through round 1's basis, the peaks and the time",
          rows2 is not None and np.array_equal(rows2, want), why)
    bad = fet1.copy(); bad[:, :3 * C] *= 3
    check("NEGATIVE CONTROL: merged .fet: a round-1 .fet the basis does not reproduce gives none",
          fr.merged_fet(bad, spk1, spk2, basis, res2)[0] is None)

    # the command
    with tempfile.TemporaryDirectory() as td:
        y = ("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\nspikeDetection:\n  channelGroups:\n"
             "    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: 42\n      peakSampleIndex: 21\n      nFeatures: 3\n")
        b1, b2 = os.path.join(td, "syn-e"), os.path.join(td, "syn-es1")
        for b in (b1, b2):
            Path(f"{b}.yaml").write_text(y)
        res1.tofile(f"{b1}.res.1"); spk1.astype(np.int16).tofile(f"{b1}.spk.1")
        spk1.astype(np.int16).tofile(f"{b1}.spk.stderiv.1")               # stands in for the method's waveforms
        nio.write_clu(b1, 1, clu1, variant="stderiv", tag="curated")
        fil2.tofile(f"{b2}.fil"); res2.tofile(f"{b2}.res.1")
        spk2.tofile(f"{b2}.spk.1"); spk2.tofile(f"{b2}.spk.stderiv.1")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        run = lambda *x: subprocess.run([sys.executable, "-m", "fiber_kit.fiber_rounds", b2, "1", *x],  # noqa: E731
                                        capture_output=True, text=True, env=env, timeout=1800)
        r = run("--assign", "template", "--block-min", "3")
        if r.returncode:
            print(r.stderr[-3000:])
        check("fiber-rounds --do assign exits 0", r.returncode == 0)
        _, got = nio.read_clu_file(f"{b2}.clu.stderiv.1.r1")
        lab_ref, R, _ = fr.relabel(ut, None, top=int(clu1.max()))
        check("assign writes relabel() of the same answer (round 1 read from syn-e, the curated stage)",
              np.array_equal(got, lab_ref) and "syn-e.clu.stderiv.1.curated" in r.stderr, r.stderr[-800:])
        man = f"{b2}.rounds.stderiv.1.r1.tsv"
        h = fr.read_manifest_header(man)
        rows = [l for l in Path(man).read_text().splitlines() if not l.startswith("#")]
        check("the manifest: units and residue cluster in its header, a row per round-2 spike",
              h["units"] == f"{A},{B},{CC}" and int(h["residue_cluster"]) == R and len(rows) - 1 == len(res2)
              and rows[0].split("\t") == list(fr.MANIFEST_COLS))
        # curation: the D spikes the stage left new become a unit of their own (id 40), the residues are deleted
        cur = got.copy()
        cur[(got == int(clu1.max()) + 2) & (truth2 == TRUE_NEW)] = 40
        cur[got == R] = 0
        nio.write_clu(b2, 1, cur, variant="stderiv", tag="r1")
        r = run("--do", "merge")
        if r.returncode:
            print(r.stderr[-3000:])
        check("fiber-rounds --do merge exits 0", r.returncode == 0)
        tm = nio.read_res_file(f"{b1}.res.1.rounds")
        _, km = nio.read_clu_file(f"{b1}.clu.stderiv.1.rounds")
        _, rnd = nio.read_clu_file(f"{b1}.rnd.stderiv.1.rounds")
        sm = nio.open_spk_file(f"{b1}.spk.stderiv.1.rounds", NSAMP, C)
        o, labm, rd, mp, nd = fr.merge(res1, clu1, res2, cur, {A, B, CC}, top=int(clu1.max()))
        check("merge writes the .res (in time order), .clu, .rnd and .spk of merge() on round 1's base, stage 'rounds'",
              np.array_equal(tm, np.r_[res1, res2][o]) and np.all(np.diff(tm) >= 0) and np.array_equal(km, labm)
              and np.array_equal(rnd, rd) and len(sm) == len(tm)
              and np.array_equal(np.asarray(sm[rnd == 2][:5]), spk2[o[rd == 2][:5] - len(res1)]))
        given = np.isin(ut["kind"], fr.GIVEN)
        check("merge: a unit holds its round-1 spikes and the round-2 spikes given to it; D is a new unit above "
              "round 1's ids",
              all(int((km == k).sum()) == int((clu1 == k).sum()) + int((given & (ut["unit"] == k)).sum()) for k in units)
              and mp[40] > int(clu1.max()) and int((km == mp[40]).sum()) == int((cur == 40).sum()))
        check("merge says it wrote no .fet without round 1's PCA basis", "no .fet.stderiv written" in r.stderr, r.stderr[-600:])
        # assign again after the merge: round 1's curated sort is still the curated stage, not the merge's
        # own (newer) .clu on round 1's base
        nio.write_clu(b2, 1, got, variant="stderiv", tag="keep")
        r = run("--assign", "template", "--block-min", "3", "--out", "again")
        _, got2 = nio.read_clu_file(f"{b2}.clu.stderiv.1.again")
        check("assign again after the merge: reads the curated stage (the merge's .clu is skipped), same answer",
              r.returncode == 0 and "syn-e.clu.stderiv.1.rounds: not" in r.stderr and np.array_equal(got2, got),
              r.stderr[:600])
        os.remove(f"{b2}.clu.stderiv.1.keep"); os.remove(f"{b2}.clu.stderiv.1.again")
        # residues the curator left in their cluster are not merged, unless asked
        nio.write_clu(b2, 1, got, variant="stderiv", tag="r1")
        n_res = int((got == R).sum())
        r = run("--do", "merge", "--out", "m2")
        _, km2 = nio.read_clu_file(f"{b1}.clu.stderiv.1.m2")
        r3 = run("--do", "merge", "--out", "m3", "--keep-residues", "on")
        _, km3 = nio.read_clu_file(f"{b1}.clu.stderiv.1.m3")
        check(f"merge leaves the {n_res} spikes of the residue cluster out and says so; round 2 read from the assign "
              "stage r1", r.returncode == 0 and n_res > 0 and len(km2) == len(res1) + len(res2) - n_res
              and "not merged" in r.stderr and "round 2: syn-es1.clu.stderiv.1.r1" in r.stderr, r.stderr[-800:])
        check("NEGATIVE CONTROL: --keep-residues on merges them", r3.returncode == 0 and len(km3) == len(res1) + len(res2))
        # the extended records (.spkx) of round-2 rows near a round-1 spike: cut from round 2's .fil
        mg = NSAMP // 2
        def near_rows(tm, rdm):
            r1s = np.sort(res1)
            rows_ = np.flatnonzero(rdm == 2)
            j = np.searchsorted(r1s, tm[rows_])
            d = np.minimum(np.abs(tm[rows_] - r1s[np.clip(j, 0, len(r1s) - 1)]),
                           np.abs(tm[rows_] - r1s[np.clip(j - 1, 0, len(r1s) - 1)]))
            return rows_[d <= NSAMP + mg + 1]
        t2m = nio.read_res_file(f"{b1}.res.1.m2")
        _, rd2 = nio.read_clu_file(f"{b1}.rnd.stderiv.1.m2")
        x2 = nio.read_spkx(f"{b1}.spkx.standard.1.m2") if os.path.exists(f"{b1}.spkx.standard.1.m2") else None
        n_res_truth = int(np.isin(t2m[near_rows(t2m, rd2)], res2[truth2 == TRUE_RESIDUE]).sum())
        check(f"merge: a .spkx.standard record for each round-2 row near a round-1 spike ({len(near_rows(t2m, rd2))}, "
              f"{n_res_truth} of them true residues the curation kept)",
              x2 is not None and np.array_equal(x2["rows"], near_rows(t2m, rd2)), r.stderr[-600:])
        x3 = nio.read_spkx(f"{b1}.spkx.standard.1.m3") if os.path.exists(f"{b1}.spkx.standard.1.m3") else None
        t3 = nio.read_res_file(f"{b1}.res.1.m3")
        s3 = np.asarray(nio.open_spk_file(f"{b1}.spk.standard.1.m3", NSAMP, C))
        _, rd3 = nio.read_clu_file(f"{b1}.rnd.stderiv.1.m3")
        res_rows = np.flatnonzero((rd3 == 2) & np.isin(t3, res2[got == R]))
        check("--keep-residues on: the residue rows (on a round-1 spike) have records too; margin half a window",
              x3 is not None and np.all(np.isin(res_rows, x3["rows"])) and np.array_equal(x3["rows"], near_rows(t3, rd3))
              and x3["margin"] == mg and x3["n_spikes"] == len(t3) and np.array_equal(x3["times"], t3[x3["rows"]])
              and np.all(x3["sources"] == -1), r3.stderr[-800:])
        far = np.setdiff1d(np.flatnonzero(rd3 == 2), near_rows(t3, rd3))[:50]
        check("NEGATIVE CONTROL: a round-2 row with no round-1 spike near is round 1's .fil cut as it is (no record "
              "needed)", np.array_equal(np.stack([fil1[tt - PEAK:tt - PEAK + NSAMP] for tt in t3[far]]), s3[far]))
        if x3 is not None:
            mid_ok = np.array_equal(x3["records"][:, mg:mg + NSAMP], s3[x3["rows"]])
            wide2 = np.stack([fil2[tt - PEAK - mg:tt - PEAK + NSAMP + mg] for tt in x3["times"]])
            wide1 = np.stack([fil1[tt - PEAK - mg:tt - PEAK + NSAMP + mg] for tt in x3["times"]])
            check("a record's window is the merged .spk row; the whole record is round 2's .fil over the window "
                  "+- half a window", mid_ok and np.array_equal(x3["records"], wide2))
            check("NEGATIVE CONTROL: round 1's .fil there (what Klusters would re-cut) is the collision, not the row",
                  not np.array_equal(wide1, wide2)
                  and float(np.abs(wide1.astype(float) - wide2).mean()) > 5 * float(np.abs(wide2.astype(float)).mean()) / 100)
        check("the method's .spk not cut from round 2's .fil (a stand-in here): said, no .spkx of it",
              not os.path.exists(f"{b1}.spkx.stderiv.1.m3") and "is not cut from syn-es1.fil" in r3.stderr, r3.stderr[-800:])
        # a stderiv record: the temporal difference of the span reads the sample before it
        cfgx = {"channels": list(range(C))}
        mmx = np.ascontiguousarray(fil2)
        tt = res2[got == R][:5]
        ex = fr.extended_records(mmx, cfgx, 1, "stderiv_S3", tt, NSAMP, PEAK, mg)
        from fiber_kit import fiber_realign as frl
        w = frl.reextract_from_fil(mmx, cfgx["channels"], tt, NSAMP + 1, PEAK + 1)
        check("extended_records stderiv_S3: its window is the stderiv window cut from the .fil",
              ex is not None and ex.shape == (len(tt), NSAMP + 2 * mg, C)
              and np.array_equal(ex[:, mg:mg + NSAMP], np.asarray(frl._derive_from_fil("stderiv_S3", w, cfgx, 1), np.int16)))
        # carried over: a record Klusters' residual rows had on round 2's stage stays with its row
        rows_c = np.array([3, 7], np.int64)
        recs_c = np.full((2, NSAMP + 2 * mg, C), 77, np.int16)
        recs_c[:, mg:mg + NSAMP] = spk2[rows_c]
        nio.write_spkx(f"{b2}.spkx.standard.1.r1", rows_c, res2[rows_c], [-1, 3], recs_c, n_spikes=len(res2),
                       n_samples=NSAMP, group=1, margin=mg)
        r5 = run("--do", "merge", "--out", "m6", "--keep-residues", "on")
        x6 = nio.read_spkx(f"{b1}.spkx.standard.1.m6") if os.path.exists(f"{b1}.spkx.standard.1.m6") else None
        t6 = nio.read_res_file(f"{b1}.res.1.m6")
        okc = False
        if x6 is not None:
            pos = [int(np.flatnonzero(x6["rows"] == rr)[0]) for rr in x6["rows"] if np.all(x6["records"][list(x6["rows"]).index(rr)][:mg] == 77)]
            okc = len(pos) == 2 and set(t6[x6["rows"][pos]]) == set(res2[rows_c]) and -1 in x6["sources"][pos] \
                and any(t6[s_] == res2[3] for s_ in x6["sources"][pos] if s_ >= 0)
        check("records on round 2's stage (Klusters' residual rows) are carried over, rows and sources renumbered",
              r5.returncode == 0 and okc and "2 extended records carried over" in r5.stderr, r5.stderr[-800:])
        os.remove(f"{b2}.spkx.standard.1.r1")
        # with round 1's .pca and .fet on disk the merge writes the .fet
        Wm = spk1.astype(np.float64)
        fp.write_pcad(f"{b1}.pca.stderiv.1", means, evec, 0, centered=1)
        nio.write_fet(b1, 1, fet1, variant="stderiv")
        r = run("--do", "merge", "--out", "m4")
        f4 = nio.read_fet_file(f"{b1}.fet.stderiv.1.m4") if os.path.exists(f"{b1}.fet.stderiv.1.m4") else None
        check("merge with round 1's .pca and .fet: the .fet of the merged rows is written",
              r.returncode == 0 and f4 is not None and f4.n_spikes == len(km2) and f4.n_features == fet1.shape[1]
              and Wm.shape[0] == len(res1), r.stderr[-800:])
        # the curated sort recorded in <session>.lineage (neurosuite-3 ndm_gate): round 1's and round 2's
        import time
        import yaml
        decoy = clu1.copy()
        decoy[:] = 1
        nio.write_clu(b1, 1, decoy, variant="stderiv", tag="decoy")       # newer than 'curated', same rows
        later = time.time() + 5
        os.utime(f"{b1}.clu.stderiv.1.decoy", (later, later))
        assert fr.lineage_curated(b1, 1) is None
        tg, p = fr.pick_stage(b1, 1, "stderiv", "auto", n_spikes=len(res1))
        check("NEGATIVE CONTROL: no .lineage: round 1's stage is the newest that fits (the decoy)", tg == "decoy", tg)
        lin = os.path.join(td, "syn.lineage")

        def point(entries):
            with open(lin, "w") as fh:
                fh.write(yaml.safe_dump(
                    [{"base": "syn-e", "parent": "syn", "code": "e", "step": "ndm_extractemg"}]
                    + [dict(kind="curated", gate="n10@r1", **e) for e in entries], sort_keys=False))
        point([{"base": "syn-e", "group": 1, "clu": "syn-e.clu.stderiv.1.curated"},
               {"base": "syn-es1", "group": 1, "clu": "syn-es1.clu.stderiv.1.cur2"}])
        nio.write_clu(b2, 1, cur, variant="stderiv", tag="cur2")
        check("lineage_curated: the recorded .clu of the base and group; another group has none",
              fr.lineage_curated(b1, 1) == f"{b1}.clu.stderiv.1.curated" and fr.lineage_curated(b1, 2) is None
              and fr.lineage_file(b2) == lin)
        tg, p = fr.pick_stage(b1, 1, "stderiv", "auto", n_spikes=len(res1))
        check("round 1's stage auto: the recorded curated sort, not the newer decoy", tg == "curated", tg)
        r = run("--do", "merge", "--out", "m5")
        _, km5 = nio.read_clu_file(f"{b1}.clu.stderiv.1.m5")
        check("merge: round 1 and round 2 read from the recorded sorts (cur2, not the assign stage r1)",
              r.returncode == 0 and "round 2: syn-es1.clu.stderiv.1.cur2" in r.stderr
              and "syn-e.clu.stderiv.1.curated" in r.stderr and np.array_equal(km5, labm), r.stderr[-800:])
        tg, p = fr.pick_stage(b1, 1, "stderiv", "decoy", n_spikes=len(res1))
        check("a stage named wins over the record", tg == "decoy")
        point([{"base": "syn-e", "group": 1, "clu": "syn-e.clu.stderiv.1.curated"},
               {"base": "syn-es1", "group": 1, "clu": "syn-es1.clu.other.1"}])
        nio.write_clu(b2, 1, cur, variant="other")
        logs = []
        tg, p = fr.pick_stage(b2, 1, "stderiv", "auto", n_spikes=len(res2), prefer=("r1",), log=logs.append)
        check("NEGATIVE CONTROL: a recorded .clu of another method is not used (said); the assign stage is",
              tg == "r1" and any("is not a stage of" in m for m in logs), "; ".join(logs))
        point([{"base": "syn-e", "group": 1, "clu": "syn-e.clu.stderiv.1.m2"}])   # a merge's: other rows
        logs = []
        tg, p = fr.pick_stage(b1, 1, "stderiv", "auto", n_spikes=len(res1), log=logs.append)
        check("NEGATIVE CONTROL: a recorded .clu of another row count is not used (said); the newest that fits is",
              tg == "decoy" and any("does not label" in m for m in logs), "; ".join(logs))
        # the signal under the merged sort: round 1's retired .fil made again (ndm_lineage refil)
        check("merge without ndm_lineage (auto): says how to make round 1's .fil, the sort is written",
              "ndm_lineage refil syn-e" in r.stderr and not os.path.exists(f"{b1}.fil"), r.stderr[-600:])
        def _txt(f):
            with open(f) as fh:
                return fh.read()
        fake = os.path.join(td, "ndm_lineage")
        with open(fake, "w") as fh:
            fh.write("#!/bin/sh\necho \"$@\" >> \"$(dirname \"$0\")/calls\"\n: > \"$2.fil\"\n")
        os.chmod(fake, 0o755)
        logs = []
        ok_ = fr.refil_signal(b1, "auto", logs.append, which=lambda _: fake)
        calls = _txt(os.path.join(td, "calls")).split()
        check("refil_signal auto: runs ndm_lineage refil on round 1's base; the .fil is there",
              ok_ and calls == ["refil", b1] and os.path.exists(f"{b1}.fil"), " ".join(calls) + " | " + "; ".join(logs))
        fr.refil_signal(b1, "on", logs.append, which=lambda _: fake)
        check("a .fil on disk: not made again", _txt(os.path.join(td, "calls")).count("refil") == 1)
        os.remove(f"{b1}.fil")
        logs = []
        check("NEGATIVE CONTROL: FK_ROUNDS_REFIL off: nothing run, the log says how",
              not fr.refil_signal(b1, "off", logs.append, which=lambda _: fake) and not os.path.exists(f"{b1}.fil")
              and any("ndm_lineage refil syn-e" in m for m in logs))
        try:
            fr.refil_signal(b1, "on", logs.append, which=lambda _: None)
            stopped = False
        except SystemExit:
            stopped = True
        check("NEGATIVE CONTROL: on, no ndm_lineage: stops", stopped)
        with open(fake, "w") as fh:
            fh.write("#!/bin/sh\nexit 3\n")
        logs = []
        check("auto, refil fails: said, not an error", not fr.refil_signal(b1, "auto", logs.append, which=lambda _: fake)
              and any("failed (exit 3)" in m for m in logs), "; ".join(logs))
    reserved_checks(check, fil1, fil2, res1, clu1, res2, truth2)
    print(f"\ntest_rounds: {ok} checks, 0 failed")


if __name__ == "__main__":
    main()
