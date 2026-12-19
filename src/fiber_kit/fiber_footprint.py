#!/usr/bin/env python3
"""fiber-footprint -- each unit's average waveform on EVERY channel of the probe, with the part its
co-firing neighbours put there taken out.

    fiber-footprint SESSION GROUP [--clu-method M] [--clu-stage S | --in-clu PATH] [options]

A unit is sorted on its own group's channels, but a large cell, or one between two shanks, also
reaches the other shanks.  A single spike there is far below the noise; the average of n spikes is
not, because the noise falls as 1/sqrt(n) (100x for 10,000 spikes).  That far-field footprint is
what constrains where the cell is (and, on a probe with dendritic coverage, what it is).

The catch is correlated firing.  Cells that fire with the unit -- in theta, in ripples, a monosynaptic
partner -- leave their own spikes in the average at the unit's times, and on a far channel that can
be larger than the unit's own signal.  So each footprint comes with a control:

  A = mean window at the unit's times t
  C = mean window at t - shift and t + shift   (default 5 ms: the slow co-firing is still there,
                                                the unit's own spike is not)
  F = A - C                                    the footprint

This control removes co-firing that is broad on the scale of the shift (theta, slow modulation,
a residue of a common reference).  It cannot remove a cell LOCKED to the unit within a millisecond or
two: that cell's spike sits inside the window at t and nowhere near t +- shift.  For cells that are
themselves detected there is a direct fix, on by default (--isolate-ms): the average on a group's
channels uses only the unit's spikes with no detection of THAT group within +-isolate of them, other
than at the same time (within --same-ms, so a large cell detected on two shanks keeps its own spikes).
What remains is co-firing of cells too small to be detected, and a cell firing at the very same time
(within --same-ms), which no averaging can tell from the unit's own far field.

And a noise level from random times: two averages of as many windows at random times, their
difference scaled to F's null variance (F = A - (C1 + C2)/2 has variance 1.5 sigma^2/n, the
difference of two random means 2 sigma^2/n).  A channel carries the unit if the peak-to-peak of F
there exceeds --k times that noise peak-to-peak (median of --null-reps draws).

Values are in the recording's counts (int16 of the .fil); nothing here needs the gain.

Writes <base>.footprint.<method>.<group>[.<stage>].npz and .tsv:
  npz:  units, n (units x groups: spikes used for each group's channels), groups, channels (global ids), chan_group (1-based spike group of each),
        A, C, F (units x nsamp x channels, float32), ptp (units x channels, of F), noise_ptp,
        sig (bool), peak_channel, own_group, shift, k
  tsv:  one row per unit -- spikes used (own group, and the fewest on any group after isolation), peak channel and group, peak ptp, control fraction (ptp of C over ptp
        of A on the peak channel: how much of the average was co-firing), the groups with signal,
        the significant channel count, and two_shank (signal on a group other than the unit's own).

Only the spike groups' channels are read (EMG, accelerometer etc. are not on the probe); --all-channels
reads every channel of the file.
"""
import argparse
import os
import sys

import numpy as np

try:
    from . import neuro_io as nio, session_yaml as sy
except ImportError:                                     # run from a checkout
    import neuro_io as nio
    import session_yaml as sy


def probe_channels(base, ntotal, all_channels=False):
    """(channels, chan_group): the global channel ids of every spike group, in group order, and the
    1-based group each belongs to (0 for a channel in no group, with --all-channels)."""
    groups = sy.spike_groups(base)
    chans, grp, seen = [], [], set()
    for g in groups:
        try:
            info = sy.load_session(base, g)
        except (ValueError, FileNotFoundError):
            continue
        for c in info["channels"]:
            if c not in seen:
                seen.add(c); chans.append(int(c)); grp.append(int(g))
    if all_channels or not chans:
        rest = [c for c in range(int(ntotal)) if c not in seen]
        chans += rest; grp += [0] * len(rest)
    return np.asarray(chans, np.int64), np.asarray(grp, np.int64)


def isolated(t, r, iso, same):
    """Mask over t: no time of r within +-iso of it except within +-same (the same spike)."""
    r = np.sort(np.asarray(r, np.int64))
    near = np.searchsorted(r, t + iso, "right") - np.searchsorted(r, t - iso, "left")
    here = np.searchsorted(r, t + same, "right") - np.searchsorted(r, t - same, "left")
    return (near - here) == 0


def window_reader(mm, channels, nsamp, peak, chunk=2000):
    """read(times) -> (n, nsamp, len(channels)) float32 windows starting at t - peak."""
    off = np.arange(nsamp, dtype=np.int64) - int(peak)
    ch = np.asarray(channels, np.int64)

    def read(times):
        t = np.asarray(times, np.int64)
        out = np.empty((len(t), nsamp, len(ch)), np.float32)
        for i in range(0, len(t), chunk):
            idx = t[i:i + chunk, None] + off[None, :]
            out[i:i + chunk] = np.asarray(mm[idx], np.float32)[:, :, ch]
        return out
    return read


def _mean(read, times, chunk=2000):
    """Mean window over `times` without holding them all."""
    acc = None
    for i in range(0, len(times), chunk):
        w = read(times[i:i + chunk]).sum(0, dtype=np.float64)
        acc = w if acc is None else acc + w
    return (acc / max(1, len(times))).astype(np.float32)


def footprint(read, t, shift, rand_times, null_reps=3, k=3.0):
    """The footprint of one unit.  t: its spike times (already inside the file's safe range);
    rand_times(m) -> m random safe times.  Returns a dict of A, C, F, ptp, noise_ptp, sig."""
    A = _mean(read, t)
    C = 0.5 * (_mean(read, t - shift) + _mean(read, t + shift))
    F = A - C
    ptp = np.ptp(F, axis=0)
    m = len(t)
    nulls = []
    for _ in range(max(1, int(null_reps))):
        D = _mean(read, rand_times(m)) - _mean(read, rand_times(m))
        nulls.append(np.ptp(D, axis=0) * np.sqrt(0.75))
    noise = np.median(np.stack(nulls), axis=0)
    return dict(A=A, C=C, F=F, ptp=ptp, noise_ptp=noise, sig=ptp > k * noise)


def summarise(units, res_n, fp, channels, chan_group, own_group):
    rows = []
    for i, u in enumerate(units):
        ptp, sig = fp["ptp"][i], fp["sig"][i]
        pc = int(np.argmax(ptp))
        a_ptp = float(np.ptp(fp["A"][i][:, pc]))
        c_ptp = float(np.ptp(fp["C"][i][:, pc]))
        gs = sorted({int(g) for g in chan_group[sig] if g > 0})
        other = [g for g in gs if g != own_group]
        rows.append(dict(unit=int(u), n=int(res_n[i]), peak_channel=int(channels[pc]),
                         peak_group=int(chan_group[pc]), peak_ptp=float(ptp[pc]),
                         control_frac=(c_ptp / a_ptp) if a_ptp > 0 else float("nan"),
                         groups_with_signal=",".join(map(str, gs)) or "-",
                         n_sig_channels=int(sig.sum()),
                         other_groups=",".join(map(str, other)) or "-",
                         two_shank=int(bool(other))))
    return rows


TSV_COLS = ("unit", "n", "n_min_group", "peak_channel", "peak_group", "peak_ptp", "control_frac",
            "groups_with_signal", "n_sig_channels", "other_groups", "two_shank")


def write_tsv(path, rows):
    with nio.atomic_write(path, "w") as fh:
        fh.write("\t".join(TSV_COLS) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c])
                               for c in TSV_COLS) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="fiber-footprint",
        description="Each unit's average waveform on every channel of the probe, less the part its "
                    "co-firing neighbours put there (an average at shifted times); per channel, "
                    "whether the unit is there.")
    ap.add_argument("base", help="session (its .yaml)"); ap.add_argument("elec", type=int, help="spike group")
    nio.add_clu_args(ap, method_default="stderiv", stage_default="", stage_dest="clu_stage",
                     stage_alias=None)
    ap.add_argument("--res-variant", default="", help="pin the .res variant ('' = the shared .res)")
    ap.add_argument("--signal", default="", help="the filtered recording (default <base>.fil)")
    ap.add_argument("--units", default="", help="comma-separated cluster ids (default every cluster > 1)")
    ap.add_argument("--max-spikes", type=int, default=5000, help="spikes per unit, drawn at random (default 5000)")
    ap.add_argument("--nsamp", type=int, default=None, help="window length (default the group's nSamples)")
    ap.add_argument("--peak", type=int, default=None, help="peak index in the window (default the group's)")
    ap.add_argument("--shift-ms", type=float, default=5.0,
                    help="control shift: the average at t -/+ this is subtracted (default 5 ms)")
    ap.add_argument("--k", type=float, default=3.0,
                    help="a channel carries the unit if ptp(F) > k x the noise ptp (default 3)")
    ap.add_argument("--null-reps", type=int, default=3, help="random-time noise draws per unit (median; default 3)")
    ap.add_argument("--isolate-ms", type=float, default=1.3,
                    help="per group, use only the unit's spikes with no other detection of that group within "
                         "+-this (default 1.3 ms, about one window; 0 = off)")
    ap.add_argument("--same-ms", type=float, default=0.2,
                    help="a detection this close is the same spike, not a neighbour (default 0.2 ms)")
    ap.add_argument("--all-channels", action="store_true", help="read every channel, not only the spike groups'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="output stem (default <base>.footprint.<method>.<group>[.<stage>])")
    a = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731

    cfg = sy.resolve_session_params(a.base, a.elec, verbose=False, require=("channels", "ntotal", "sr"))
    base, sr, ntotal = cfg["base"], float(cfg["sr"]), int(cfg["ntotal"])
    nsamp = int(a.nsamp or cfg.get("nsamp") or 42)
    peak = int(a.peak if a.peak is not None else (cfg.get("peak") if cfg.get("peak") is not None else nsamp // 2))
    res = np.asarray(nio.read_res_at(base, a.elec, variant=a.res_variant) if a.res_variant
                     else nio.read_res(base, a.elec), np.int64)
    _, clu = nio.resolve_clu(a, base, a.elec, n_spikes=res.size, stage_dest="clu_stage")
    clu = np.asarray(clu, np.int64)
    if clu.size != res.size:
        raise SystemExit(f"fiber-footprint: the .clu holds {clu.size:,} spikes, the .res {res.size:,}")
    sig_path = a.signal or f"{base}.fil"
    if not os.path.exists(sig_path):
        raise SystemExit(f"fiber-footprint: needs the filtered recording: {sig_path} not found (--signal)")
    mm = nio.open_signal(sig_path, ntotal)
    channels, chan_group = probe_channels(a.base, ntotal, a.all_channels)
    shift = max(1, int(round(a.shift_ms * sr / 1000.0)))
    lo = peak + shift
    hi = mm.shape[0] - (nsamp - peak) - shift
    if hi <= lo:
        raise SystemExit("fiber-footprint: the recording is shorter than one window plus the shift")
    rng = np.random.default_rng(a.seed)
    rand_times = lambda m: rng.integers(lo, hi, size=int(m))   # noqa: E731
    units = ([int(u) for u in a.units.split(",") if u.strip()] if a.units
             else sorted(int(u) for u in np.unique(clu) if u > 1))
    groups = [int(g) for g in sorted(set(chan_group.tolist()))]
    readers = {g: window_reader(mm, channels[chan_group == g], nsamp, peak) for g in groups}
    iso = int(round(a.isolate_ms * sr / 1000.0)) if a.isolate_ms > 0 else 0
    same = int(round(a.same_ms * sr / 1000.0))
    det = {}
    if iso:
        for g in groups:
            if g <= 0:
                continue
            try:
                det[g] = np.asarray(nio.read_res(base, g), np.int64)
            except Exception as e:                       # a group without a .res: no isolation there
                log(f"[footprint] group {g}: no .res ({e}); its channels use every spike")
    log(f"[footprint] {os.path.basename(base)} group {a.elec}: {len(units)} units, {len(channels)} channels "
        f"in {len([g for g in groups if g > 0])} groups, window {nsamp} (peak {peak}), "
        f"control shift {a.shift_ms:g} ms ({shift} samples), up to {a.max_spikes:,} spikes per unit, "
        + (f"isolation {a.isolate_ms:g} ms (same spike within {a.same_ms:g} ms)" if iso else "no isolation"))
    acc = {k: [] for k in ("A", "C", "F", "ptp", "noise_ptp", "sig")}
    used = []
    for u in units:
        t = res[clu == u]
        t = t[(t >= lo) & (t < hi)]
        if len(t) > a.max_spikes:
            t = np.sort(rng.choice(t, a.max_spikes, replace=False))
        if len(t) == 0:
            log(f"[footprint] unit {u}: no spikes inside the safe range, skipped")
            continue
        parts = {k: np.zeros((nsamp, len(channels)), np.float32) for k in ("A", "C", "F")}
        parts.update(ptp=np.zeros(len(channels), np.float32), noise_ptp=np.full(len(channels), np.inf, np.float32),
                     sig=np.zeros(len(channels), bool))
        ng = []
        for g in groups:
            tg = t[isolated(t, det[g], iso, same)] if (iso and g in det) else t
            ng.append(len(tg))
            if len(tg) == 0:
                continue
            fp = footprint(readers[g], tg, shift, rand_times, a.null_reps, a.k)
            m = chan_group == g
            for k in ("A", "C", "F"):
                parts[k][:, m] = fp[k]
            for k in ("ptp", "noise_ptp", "sig"):
                parts[k][m] = fp[k]
        for k in acc:
            acc[k].append(parts[k])
        used.append((u, ng))
    if not used:
        raise SystemExit("fiber-footprint: no unit had spikes")
    U = np.array([u for u, _ in used]); NG = np.array([ng for _, ng in used], np.int64)
    out = {k: np.stack(v) for k, v in acc.items()}
    own = groups.index(a.elec) if a.elec in groups else 0
    rows = summarise(U, NG[:, own], out, channels, chan_group, a.elec)
    for r, ng in zip(rows, NG):
        r["n_min_group"] = int(ng.min())
    stem = a.out or nio.session_path(base, "footprint", a.elec, variant=a.clu_method, tag=a.clu_stage)
    with nio.atomic_write(stem + ".npz", "wb") as fh:
        np.savez_compressed(fh, units=U, n=NG, groups=np.array(groups), channels=channels, chan_group=chan_group,
                            A=out["A"], C=out["C"], F=out["F"], ptp=out["ptp"], noise_ptp=out["noise_ptp"],
                            sig=out["sig"], peak_channel=np.array([r["peak_channel"] for r in rows]),
                            own_group=a.elec, shift=shift, k=a.k, nsamp=nsamp, peak=peak)
    write_tsv(stem + ".tsv", rows)
    two = sum(r["two_shank"] for r in rows)
    cf = np.array([r["control_frac"] for r in rows], float)
    log(f"[footprint] {len(rows)} units: {two} with signal on another group (two_shank); control fraction on "
        f"the peak channel median {np.nanmedian(cf):.3f}, max {np.nanmax(cf):.3f}")
    log(f"[footprint] wrote {os.path.basename(stem)}.npz, .tsv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
