#!/usr/bin/env python3
"""
fiber_rounds.py -- carry the curated units of one cleaning round over to the spikes the next round
found, and merge the two rounds into one sort.
==================================================================================================

neurosuite-3 cleans a recording in rounds (doc/workflows/two-round-cleaning.md).  Round 1 is
detected, sorted and curated on a signal base, say rat01-e; ndm_stripdat subtracts its units, and
the recording carries on as rat01-es1.  Round 2 detects again on rat01-es1 and finds what round 1
missed: spikes of the same units hidden in collisions or below threshold, and cells round 1 never
separated.  This stage answers, for each round-2 spike, "is this one of the units you curated?",
so the curator does not sort the old units a second time.

--do assign  (on the round-2 base, before round 2 is curated)
  units      every curated unit of round 1 with --min-n spikes in a block: not 0, not 1 and not a reserved
             cluster (fiber_chunks, 16777116-16777215: the spikes round 1 did not sort -- a chunk left out,
             the collided spikes that fit no unit -- a mixture no spike is given to); round 1's
             base (--r1-base) is the round-2 base less its last code (rat01-es1 -> rat01-e) and its
             curated .clu the one recorded in the session's .lineage (below), else the newest one of the
             method and group that labels its .res (--r1-stage)
  examples   round 1's clean spikes: isolated (from both rounds' detections), the better half by misfit
             to the unit's median, denoised by its 8 principal components -- cut from round 1's raw .spk,
             since round 1's .fil is gone once its round is subtracted (ndm_stripdat retireFil)
  noise      detection-free windows of round 2's .fil: the signal the round-2 spikes are judged in
  judge      --assign cnn: fiber-cnn's net, trained per block on these examples, names the units in each
             round-2 spike's 128-sample window, and the answer counts only when subtracting them leaves a
             residual as small as a held-out round-1 spike's own (placed in held-out noise windows).
             --assign template: the nearest round-1 template (lag +-2, gain 0.6-1.6) under the same
             residual bound; no JAX needed.  auto (default): cnn when JAX is installed.
  guards     (as process_shadowcluster's): a spike given to unit k within --refractory-ms of one of k's
             round-1 spikes, or of a better-fitting round-2 spike given to k, is a residue, not k;
             a unit is given at most max(--cap-min, --cap-ratio x its round-1 spikes), the worst-fitting
             beyond that stay new
  .clu       on the round-2 base, stage --out (default r1): a spike given to unit k is in cluster k (the
             same id as in round 1); residues (shadows of a subtracted spike, refractory conflicts) in
             one cluster R = top + 1 (top: round 1's highest id below the reserved block); the rest keep
             their round-2 cluster (--in; 0, 1 and the reserved ids as they are, others renumbered from
             top + 2), or all in top + 2 without one
  manifest   <r2>.rounds.<method>.<g>.<out>.tsv: a row per round-2 spike (kind, unit, dt, p, residual,
             bound), with the round-1 file and the units it could be given to in its header

--do merge  (on the round-2 base, after round 2 is curated)
  round 1's curated .clu (--r1-stage) and round 2's (--in, default as below)
  become one sort on round 1's base, stage --out (default rounds): .res, .clu, the method's .spk (and
  the raw .spk), .rnd (the round of each spike, in .clu format) and the .fet: round 1's rows as they
  are, round 2's projected through round 1's PCA basis (+ the peaks and the time, as round 1's .fet
  has them) -- only when round 1's own waveforms, projected the same way, give round 1's .fet.  A round-2 cluster keeps its id when it is a round-1 unit the assign
  manifest could give spikes to; 0, 1 and the reserved clusters keep theirs; every other round-2 cluster
  gets a new id above round 1's units and below the reserved block, so a
  cluster Klusters made in round 2 never lands on a round-1 unit.  The spikes of round 1's reserved
  clusters are left in the recording by the strip (neurosuite-3 ndm_stripdat), so round 2 detects them
  again (a round-2 spike within 3 samples, and no other round-1 row nearer): such a spike is in the
  merged sort once -- round 1's row takes the cluster round 2 gave it and round 2's row is left out
  (a row round 2 left in a reserved cluster or in the residues stays where it is).  Round 2's own files
  keep the row, so the round-2 strip, which reads them, subtracts the spike.  A round-2 spike on the same sample
  as a round-1 spike of the same cluster is dropped, and so are the spikes still in the residue cluster
  (round 1 holds those spikes already; --keep-residues on merges them as a cluster).  Round 2 as curated
  is --in, else the one recorded in the .lineage, else the assign stage (--assign-tag) when it exists,
  else the newest stage.
  The signal under it: the strip retired round 1's .fil, so the merge makes it again
  (neurosuite-3 ndm_lineage refil: round 1's .dat replayed, filtered with the settings it had, removed
  again), and Klusters can realign, re-featurize and show traces (FK_ROUNDS_REFIL).  Round 1's base and
  not the newest one: the newest base's .fil has round 1's spikes subtracted.
  Round 1's .fil still holds round 1's spikes, so a round-2 spike with a round-1 spike within its window
  +- half a window would be re-cut from it as the collision the strip took it out of.  The merge writes
  those rows' records over the window +- half a window, cut from round 2's .fil (round 1 subtracted;
  still on disk, since the merge runs before the round-2 strip), as the stage's .spkx (neurosuite-3
  formats/spkx.md), per .spk method it merges; Klusters cuts a moved row from there.  Records the rounds'
  own stages had (Klusters' residual rows) are carried over.  Round 1's rows keep their order, round 2's go
  among them by time: round 1's rows are the group's rows, as an added-rows stage needs
  (neurosuite-3's process_compactstage makes one of it).  Per unit, the merge reports the ISIs below
  --refractory-ms it makes across the rounds.

The curated sort recorded in <session>.lineage: neurosuite-3's ndm_gate, when a round's gate is
released, records which .clu of each group is that round's curated sort (an entry `kind: curated`,
ndm_lineage curate).  A stage left to choose (--r1-stage auto, --in empty) takes it first, when it is a
.clu of the method and group beside the base and labels its .res; else the rules above.

Reference: process_shadowcluster and ndm_reextractspikes (neurosuite-3) gave the guards, the
per-parent cap and the merge rules; fiber-cnn the net and the residual check.
"""
import argparse
import bisect
import glob
import os
import re
import sys

import numpy as np

try:
    from . import config as cfgmod
    from . import fiber_chunks as fch
    from . import fiber_cnn as fc
    from . import fiber_deconv as fd
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:
    import config as cfgmod
    import fiber_chunks as fch
    import fiber_cnn as fc
    import fiber_deconv as fd
    import neuro_io as nio
    import session_yaml as sy

WIN = fc.WIN
NONE, ONE, COLLISION, RESIDUE, REFRACTORY, UNEXPLAINED, CAPPED = 0, 1, 2, 3, 4, 5, 6
KIND_NAMES = {NONE: "none", ONE: "one", COLLISION: "collision", RESIDUE: "residue", REFRACTORY: "refractory",
              UNEXPLAINED: "unexplained", CAPPED: "capped"}
GIVEN = (ONE, COLLISION)                  # kinds that put a spike in a round-1 unit
MANIFEST_COLS = ("row", "res", "kind", "unit", "dt", "p", "resid", "bound", "block", "r2_clu", "out_clu")
CODES = re.compile(r"^(?:[ecaw]|s\d+)+$")
SAME_SPIKE = 3                            # samples: a round-2 detection this close to a round-1 row is that spike

_KNOBS = {
    "FK_ROUNDS_DO": ("do", str, "assign", "assign (before round 2 is curated) | merge (after)"),
    "FK_ROUNDS_ASSIGN": ("assign", str, "auto", "who judges a round-2 spike: cnn | template | auto (cnn with JAX)"),
    "FK_ROUNDS_R1_STAGE": ("r1_stage", str, "auto", "round 1's curated clu stage (auto: the one recorded "
                                                   "in the .lineage, else the newest of the method and "
                                                   "group; '' = the base .clu)"),
    "FK_ROUNDS_BLOCK_MIN": ("block_min", float, 30.0, "minutes per block (one net, one set of examples)"),
    "FK_ROUNDS_MIN_N": ("min_n", int, 30, "spikes a round-1 unit needs in a block to be a class"),
    "FK_ROUNDS_STEPS": ("steps", int, 3000, "cnn: training steps per block"),
    "FK_ROUNDS_WIDTH": ("width", int, 64, "cnn: channels of the net's hidden layers"),
    "FK_ROUNDS_THR": ("thr", float, 0.7, "cnn: output probability a unit must reach"),
    "FK_ROUNDS_RESID_Q": ("resid_q", float, 0.95, "quantile of the held-out round-1 spikes' residual that "
                                                 "bounds an answer"),
    "FK_ROUNDS_REFRACTORY_MS": ("refractory_ms", float, 1.0, "a unit's spikes closer than this (ms): the "
                                                            "worse one is a residue"),
    "FK_ROUNDS_CAP_RATIO": ("cap_ratio", float, 0.5, "a unit is given at most this share of its round-1 spikes "
                                                    "(or --cap-min)"),
    "FK_ROUNDS_CAP_MIN": ("cap_min", int, 50, "a unit may always be given this many"),
    "FK_ROUNDS_KEEP_RESIDUES": ("keep_residues", str, "off", "merge: on = the residue cluster is merged as a cluster "
                                                             "of its own; off = its spikes are left out"),
    "FK_ROUNDS_REFIL": ("refil", str, "auto", "merge: make round 1's retired .fil again (neurosuite-3 ndm_lineage "
                                              "refil), so Klusters has the signal under the merged sort: auto = "
                                              "when ndm_lineage is found, else say how; on = it must; off = no"),
    "FK_ROUNDS_SEED": ("seed", int, 0, "random seed"),
}


# ─────────────────────────────── ids ───────────────────────────────

def units_of(clu):
    """The clusters of a sort that stand for a unit: not 0 (artifact), not 1 (MUA) and not a reserved id
    (fiber_chunks: the spikes a sort did not sort -- a chunk left out, the collided spikes that fit no
    unit).  A reserved cluster is a mixture: no round-2 spike is given to it."""
    ids = np.unique(np.asarray(clu, np.int64))
    return [int(c) for c in ids[(ids != 0) & (ids != 1) & ~fch.is_reserved(ids)]]


def top_id(clu):
    """Round 1's highest id below the reserved block, at least 1: the new ids are counted on from it."""
    clu = np.asarray(clu, np.int64)
    ids = clu[~fch.is_reserved(clu)]
    top = max(int(ids.max()) if ids.size else 1, 1)
    _below_block(top, "round 1's highest cluster id")
    return top


def _below_block(last, what):
    """New ids stay below the reserved block (fiber_chunks; Klusters keeps ids exact only up to 2**24)."""
    if last >= fch.RESERVED_LO:
        raise SystemExit(f"fiber-rounds: {what} ({last}) is not below the reserved block "
                         f"{fch.RESERVED_LO}..{fch.RESERVED_HI}: renumber round 1's clusters (Klusters: Renumber "
                         "clusters, R) and run again")


def _nearest(ts, t):
    """For each time of t: (the row of the nearest of ts (sorted, not empty), its distance in samples)."""
    j = np.searchsorted(ts, t)
    a, b = np.clip(j - 1, 0, len(ts) - 1), np.clip(j, 0, len(ts) - 1)
    da, db = np.abs(t - ts[a]), np.abs(ts[b] - t)
    return np.where(da <= db, a, b), np.minimum(da, db)


def found_again(res1, clu1, res2, tol=SAME_SPIKE):
    """Round 1's rows in a reserved cluster that round 2 detected again: (rows of round 1, the round-2 row
    of each), one to one.  The strip leaves a reserved cluster's spikes in the recording (neurosuite-3
    ndm_stripdat), so the next round finds them.  A round-2 spike is such a row's when it lies within tol
    samples of it and no round-1 row of another cluster is nearer (that one may be a residue of the
    nearer spike); of two rows that claim one round-2 spike the nearer has it."""
    res1, res2 = np.asarray(res1, np.int64), np.asarray(res2, np.int64)
    rows = np.flatnonzero(fch.is_reserved(np.asarray(clu1, np.int64)))
    if not len(rows) or not len(res2):
        return rows[:0], rows[:0]
    o2 = np.argsort(res2, kind="stable")
    j, d = _nearest(res2[o2], res1[rows])
    rows, j, d = rows[d <= tol], o2[j[d <= tol]], d[d <= tol]
    if len(rows):
        _, dn = _nearest(np.sort(res1), res2[j])            # the nearest round-1 row of any cluster
        rows, j, d = rows[d <= dn], j[d <= dn], d[d <= dn]
    order = np.lexsort((rows, d))                           # nearest first, then by row
    _, first = np.unique(j[order], return_index=True)
    keep = np.sort(order[first])
    return rows[keep], j[keep]


# ─────────────────────────────── names ───────────────────────────────

def parent_base(base):
    """(round 1's base, round) for a round's base: rat01-es1 -> (rat01-e, 1), rat01-s1 -> (rat01, 1),
    rat01-es1s2 -> (rat01-es1, 2).  (None, None) when the base does not end in a subtraction."""
    d, b = os.path.split(base)
    if "-" not in b:
        return None, None
    stem, codes = b.rsplit("-", 1)
    m = re.match(r"^(.*?)s(\d+)$", codes)
    if not CODES.match(codes) or not m:
        return None, None
    pre = m.group(1)
    return os.path.join(d, stem + ("-" + pre if pre else "")), int(m.group(2))


def clu_stages(base, elec, method):
    """[(mtime, tag, path)] of every .clu of the method and group on `base`, oldest first ('' = the base)."""
    p = nio.session_path(base, "clu", elec, variant=method)
    out = []
    for f in [p] + glob.glob(glob.escape(p) + ".*"):
        if os.path.isfile(f):
            out.append((os.path.getmtime(f), "" if f == p else f[len(p) + 1:], f))
    return sorted(out)


def clu_rows(path):
    """Labels a .clu holds (its header aside), from its size; -1 when it cannot be told."""
    try:
        return len(nio.read_clu_file(path)[1])
    except (ValueError, OSError):
        return -1


def lineage_file(base):
    """<root>.lineage of a signal base: the longest <dir>/<root> with base's name <root> or <root>-<codes>
    whose .lineage exists; None without one."""
    d, b = os.path.split(base)
    cands = [b]
    x = b
    while "-" in x:
        x, codes = x.rsplit("-", 1)
        if not CODES.match(codes):
            break
        cands.append(x)
    for c in cands:
        f = os.path.join(d, c + ".lineage")
        if os.path.isfile(f):
            return f
    return None


def lineage_curated(base, elec):
    """The .clu recorded as `base`'s curated sort of group `elec` in its session's .lineage (the last
    `kind: curated` entry of the base and group; neurosuite-3 ndm_gate writes it), or None."""
    f = lineage_file(base)
    if not f:
        return None
    import yaml
    try:
        with open(f) as fh:
            data = yaml.safe_load(fh) or []
    except (OSError, yaml.YAMLError):
        return None
    name = os.path.basename(base)
    rec = None
    for e in data if isinstance(data, list) else []:
        if isinstance(e, dict) and e.get("kind") == "curated" and e.get("base") == name:
            try:
                if int(e.get("group", -1)) == int(elec):
                    rec = e
            except (TypeError, ValueError):
                pass
    if not rec or not rec.get("clu"):
        return None
    return os.path.join(os.path.dirname(f), str(rec["clu"]))


def curated_stage(base, elec, method, n_spikes=None, log=None):
    """(tag, path) of the curated sort recorded in the .lineage, when it is a .clu of the method and group
    beside `base` (<base>.clu.[m.]g[.<tag>]) that labels n_spikes rows; else None (said in the log)."""
    p = lineage_curated(base, elec)
    if not p:
        return None
    say = log or (lambda m: None)
    stem = nio.session_path(base, "clu", elec, variant=method)
    if not os.path.exists(p):
        say(f"[rounds] {os.path.basename(p)}, recorded as {os.path.basename(base)}'s curated sort, is gone: not used")
        return None
    same_dir = os.path.realpath(os.path.dirname(p)) == os.path.realpath(os.path.dirname(stem))
    b, s = os.path.basename(p), os.path.basename(stem)
    tag = "" if b == s else (b[len(s) + 1:] if b.startswith(s + ".") else None)
    if not same_dir or tag is None or "." in tag:
        say(f"[rounds] {b}, recorded as {os.path.basename(base)}'s curated sort, is not a stage of {s}: not used")
        return None
    if n_spikes is not None and clu_rows(p) != n_spikes:
        say(f"[rounds] {b}, recorded as {os.path.basename(base)}'s curated sort, does not label "
            f"{n_spikes:,} spikes: not used")
        return None
    say(f"[rounds] {b}: {os.path.basename(base)}'s curated sort (recorded in the .lineage)")
    return tag, p


def pick_stage(base, elec, method, stage, exclude=(), n_spikes=None, prefer=(), log=None):
    """(tag, path) of the clu stage asked for.  'auto': the curated sort recorded in the session's .lineage
    (curated_stage), else the first of `prefer` that exists, else the newest stage that is not in
    `exclude` and labels n_spikes rows (a stage of another row count -- the merge's own output on round
    1's base -- is not that base's sort)."""
    if stage != "auto":
        p = nio.session_path(base, "clu", elec, variant=method, tag=stage)
        if not os.path.exists(p):
            raise SystemExit(f"fiber-rounds: {p} not found")
        return stage, p
    got = curated_stage(base, elec, method, n_spikes=n_spikes, log=log)
    if got:
        return got
    for t in prefer:
        p = nio.session_path(base, "clu", elec, variant=method, tag=t)
        if os.path.exists(p):
            return t, p
    got = []
    for _, t, p in clu_stages(base, elec, method):
        if t in exclude:
            continue
        if n_spikes is not None and clu_rows(p) != n_spikes:
            if log:
                log(f"[rounds] {os.path.basename(p)}: not {n_spikes:,} labels -- not a sort of "
                    f"{os.path.basename(base)}'s .res, skipped")
            continue
        got.append((t, p))
    if not got:
        raise SystemExit(f"fiber-rounds: no {os.path.basename(nio.session_path(base, 'clu', elec, variant=method))}"
                         f"[.<stage>] for {os.path.basename(base)}")
    return got[-1]


def refil_signal(base, mode="auto", log=None, which=None):
    """Make `base`.fil again when the strip retired it (neurosuite-3 `ndm_lineage refil`: a replayed .dat,
    filtered with the settings in .fil.params, removed again), so Klusters can realign, re-featurize and
    show traces under a stage on that base.  mode auto: when ndm_lineage is found, else the log says how;
    on: it must work (SystemExit otherwise); off: only says it.  Returns True when the .fil is there."""
    import shutil
    import subprocess
    say = log or (lambda m: None)
    fil, name = base + ".fil", os.path.basename(base)
    cmd_txt = f"ndm_lineage refil {name}"
    if os.path.exists(fil):
        return True
    if mode == "off":
        say(f"[rounds] {name}.fil is not on disk (retired by the strip): Klusters cannot read the signal under "
            f"the merged sort; make it with: {cmd_txt}  (FK_ROUNDS_REFIL off)")
        return False
    tool = (which or shutil.which)("ndm_lineage")
    if not tool:
        msg = f"{name}.fil is not on disk and ndm_lineage (neurosuite-3) is not found: run {cmd_txt}"
        if mode == "on":
            raise SystemExit(f"fiber-rounds: {msg}")
        say(f"[rounds] {msg} -- Klusters needs it to realign or re-featurize the merged sort")
        return False
    say(f"[rounds] {name}.fil is not on disk: {cmd_txt} (replays {name}.dat for the filter, then removes it)")
    r = subprocess.run([tool, "refil", base], stdout=sys.stderr, stderr=sys.stderr)
    if r.returncode != 0 or not os.path.exists(fil):
        msg = f"{cmd_txt} failed (exit {r.returncode}); the merged sort is written, without its signal"
        if mode == "on":
            raise SystemExit(f"fiber-rounds: {msg}")
        say(f"[rounds] {msg}")
        return False
    return True


def extended_records(filmm, cfg, group, variant, times, nsamp, k, margin):
    """Records of `variant` over the window and `margin` samples either side, cut from the .fil the way
    the windows were (the spike time at 0-based sample k of the window; a stderiv record's temporal
    difference reads the sample before the span): (n, nsamp + 2 margin, nChannels) int16, or None when
    the .fil cannot derive the variant.  Sample [margin, margin + nsamp) of a record is the window."""
    try:
        from . import fiber_realign as frl
    except ImportError:
        import fiber_realign as frl
    span = int(nsamp) + 2 * int(margin)
    wide = frl.reextract_from_fil(filmm, cfg["channels"], np.asarray(times, np.int64), span + 1, int(k) + int(margin) + 1)
    der = frl._derive_from_fil(variant or "standard", wide, cfg, group)
    return None if der is None else np.asarray(der, np.int16)


def merged_spkx(r1, base, elec, variant, *, res1, res2, o, n_rows, times, waves, tag, r1_tag, r2_tag, cfg,
                nsamp, log):
    """The merged stage's .spkx of `variant` (neurosuite-3 formats/spkx.md): an extended record for each
    round-2 row with a round-1 spike within its window +- half a window.  Klusters re-cuts a moved row
    from round 1's .fil, which still holds round 1's spikes: for those rows that is the collision the
    strip took round 2 out of, so their record is cut from round 2's .fil instead (the recording with
    round 1 subtracted), before the round-2 strip retires it.  Records the rounds' own stages had (Klusters'
    residual rows) are carried over.  Returns the path written, or None."""
    margin = int(nsamp) // 2
    n1 = len(res1)
    inv = np.full(n1 + len(res2), -1, np.int64)
    inv[np.asarray(o)] = np.arange(len(o))
    nch = waves.shape[2]
    got = {}                                            # merged row -> (time, source, record)
    out = nio.session_path(r1, "spkx", elec, variant=variant, tag=tag)
    for src_base, src_tag, off, n_src in ((r1, r1_tag, 0, n1), (base, r2_tag, n1, len(res2))):
        p = nio.session_path(src_base, "spkx", elec, variant=variant, tag=src_tag)
        if not os.path.exists(p):
            continue
        try:
            x = nio.read_spkx(p)
        except ValueError as e:
            log(f"[rounds] {os.path.basename(p)}: {e} -- not carried over")
            continue
        if (x["n_spikes"], x["n_samples"], x["n_channels"], x["margin"]) != (n_src, nsamp, nch, margin):
            log(f"[rounds] {os.path.basename(p)}: not of these rows or this window -- not carried over")
            continue
        new = inv[off + x["rows"]]
        srcs = np.where(x["sources"] >= 0, inv[off + np.maximum(x["sources"], 0)], -1)
        for j in np.flatnonzero(new >= 0):
            got[int(new[j])] = (int(x["times"][j]), int(srcs[j]), x["records"][j])
        log(f"[rounds] {os.path.basename(p)}: {int((new >= 0).sum()):,} extended records carried over")
    # round-2 rows with a round-1 spike near enough that a re-cut from round 1's .fil holds it
    r1s = np.sort(np.asarray(res1, np.int64))
    t2 = np.asarray(res2, np.int64)
    rows2 = inv[n1 + np.arange(len(t2))]
    near = np.zeros(len(t2), bool)
    if r1s.size and t2.size:
        j = np.searchsorted(r1s, t2)
        d = np.minimum(np.abs(t2 - r1s[np.clip(j, 0, r1s.size - 1)]), np.abs(t2 - r1s[np.clip(j - 1, 0, r1s.size - 1)]))
        near = d <= nsamp + margin + 1
    want = np.flatnonzero(near & (rows2 >= 0))
    want = want[[int(rows2[i]) not in got for i in want]] if want.size else want
    sig = f"{base}.fil"
    n_cut = n_fixed = 0
    if want.size and not os.path.exists(sig):
        log(f"[rounds] {os.path.basename(sig)} is not on disk: no extended records for {want.size:,} round-2 spikes "
            f"near a round-1 spike ({variant}); merge before the round-2 strip, or make it with "
            f"ndm_lineage refil {os.path.basename(base)}")
    elif want.size:
        try:
            from . import fiber_realign as frl
        except ImportError:
            import fiber_realign as frl
        mm = nio.open_signal(sig, int(cfg["ntotal"]))
        wi = frl.window_index(mm, cfg, elec, res2, nsamp, nch, base, tokens=(variant,))
        rec = None if wi is None else extended_records(mm, cfg, elec, variant, t2[want], nsamp, wi.index, margin)
        if rec is None:
            log(f"[rounds] .spk {variant} of {os.path.basename(base)} is not cut from {os.path.basename(sig)} as this "
                f"stage can tell: no extended records for its {want.size:,} round-2 spikes near a round-1 spike "
                f"(a realign of them in Klusters re-cuts the collision)")
        else:
            for i, r in zip(want, rec):
                row = int(rows2[i])
                mid = r[margin:margin + nsamp]
                if not np.array_equal(mid, waves[row]):
                    r = r.copy()
                    r[margin:margin + nsamp] = waves[row]      # the row as it is (as Klusters' rebuild does)
                    n_fixed += 1
                got[row] = (int(times[row]), -1, r)
                n_cut += 1
    if not got:
        if os.path.exists(out):
            os.remove(out)                              # a stale one of an earlier merge
        log(f"[rounds] {variant}: no round-2 spike needs an extended record "
            f"({int(near.sum()):,} near a round-1 spike)" if not want.size else
            f"[rounds] {variant}: no extended records written")
        return None
    keys = np.array(sorted(got), np.int64)
    nio.write_spkx(out, keys, [got[k][0] for k in keys], [got[k][1] for k in keys],
                   np.stack([got[k][2] for k in keys]), n_spikes=n_rows, n_samples=nsamp, group=elec, margin=margin)
    log(f"[rounds] {os.path.basename(out)}: {len(keys):,} extended records -- {n_cut:,} of the {len(t2):,} round-2 "
        f"spikes have a round-1 spike within the window +- {margin} samples and were cut from "
        f"{os.path.basename(sig)}" + (f" ({n_fixed:,} set to the row where the cut differs)" if n_fixed else ""))
    return out


def raw_spk_path(base, elec):
    """The raw (standard) .spk of `base`: the waveforms as they are in the .fil."""
    r = nio.resolve(base, "spk", elec, "standard")
    if r.found and r.variant in ("", "standard"):
        return r.path
    return None


# ─────────────────────────────── assign ───────────────────────────────

def _isolated(t, gap=40):
    """Mask of times (sorted) with no other time within `gap` samples."""
    iso = np.ones(len(t), bool)
    if len(t) > 1:
        d = np.diff(t)
        iso[1:] &= d > gap
        iso[:-1] &= d > gap
    return iso


def examples(spk1, res1, clu1, rows, units, all_times, nsamp, *, min_n=30, n_clean=600, n_hold=200, n_pc=8, rng=None):
    """Per round-1 unit with min_n spikes among `rows`: (training spikes, held-out spikes, median), raw
    units, from the raw .spk -- isolated from every detection of both rounds (all_times, sorted), the
    better half by misfit to the median, denoised by the unit's n_pc principal components.  Also the
    waveforms of units too small to be a class (no class example, the net must not name them)."""
    rng = rng or np.random.default_rng(0)
    j = np.searchsorted(all_times, res1[rows])
    lo = np.abs(res1[rows] - all_times[np.clip(j - 1, 0, len(all_times) - 1)])
    hi = np.abs(all_times[np.clip(j + 1, 0, len(all_times) - 1)] - res1[rows])
    # the spike itself is in all_times: its neighbors are j-1 and j+1 (j = its own position)
    iso = (np.where(j > 0, lo, 10 ** 9) > 40) & (np.where(j + 1 < len(all_times), hi, 10 ** 9) > 40)
    out, small, size = {}, [], {}
    for c in units:
        allc = rows[clu1[rows] == c]
        idx = rows[(clu1[rows] == c) & iso]
        size[c] = len(allc)
        if len(allc) < min_n or len(idx) < max(8, min_n // 3):
            if len(idx) >= 5:
                small.append(np.asarray(spk1[idx[:50]], np.float32))
            continue
        if len(idx) > 3 * (n_clean + n_hold):
            idx = np.sort(rng.choice(idx, 3 * (n_clean + n_hold), replace=False))
        W = np.asarray(spk1[idx], np.float32)
        med = np.median(W, 0)
        sd = 1.4826 * np.median(np.abs(W - med), axis=0).mean() + 1e-6
        mis = (((W - med) / sd) ** 2).mean((1, 2))
        W = W[mis <= np.median(mis)]
        if len(W) >= 2 * n_pc:
            X = W.reshape(len(W), -1)
            mu = X.mean(0)
            _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
            W = (mu + (X - mu) @ Vt[:n_pc].T @ Vt[:n_pc]).reshape(W.shape)
        W = W[rng.permutation(len(W))]
        nh = min(n_hold, len(W) // 3)
        out[int(c)] = (W[nh:nh + n_clean].astype(np.float32), W[:nh].astype(np.float32), med.astype(np.float32))
    return out, small, size


def noise_windows(read2, lo, hi, all_times, nsamp, n, rng):
    """Up to n windows (WIN, C) of round 2's signal in [lo, hi) with no detection of either round near."""
    t = np.sort(rng.integers(lo + WIN, max(lo + WIN + 1, hi - WIN), n * 4))
    j = np.searchsorted(all_times, t)
    near = np.minimum(np.abs(all_times[np.clip(j, 0, len(all_times) - 1)] - t),
                      np.abs(all_times[np.clip(j - 1, 0, len(all_times) - 1)] - t)) if len(all_times) else \
        np.full(len(t), 10 ** 9)
    t = t[near > WIN // 2 + nsamp][:n]
    if not len(t):
        return np.zeros((0, WIN, 0), np.float32)
    return np.stack([read2(int(x) - WIN // 2, int(x) + WIN // 2) for x in t]).astype(np.float32)


def calibration_windows(hold, noise, peak, rng):
    """Held-out spikes placed, trough at the center, in held-out noise windows: what a round-1 unit's spike
    looks like in round 2's signal (raw units).  [(class index, window)]"""
    X, k = [], []
    for ci, W in enumerate(hold):
        for w in W:
            x = noise[rng.integers(len(noise))].copy()
            fc.place(x, w, WIN // 2, peak)
            X.append(x)
            k.append(ci)
    return (np.stack(X) if X else np.zeros((0,) + noise.shape[1:], np.float32)), np.asarray(k, int)


def template_answer(D, X, max_lag=2):
    """--assign template: per window (WIN, C, noise units), the class whose template, at an integer lag of
    +-max_lag and a least-squares gain of 0.6-1.6, leaves the smallest mean square over the detection's
    window.  [(class index, lag, residual)]"""
    nsamp, peak = D["nsamp"], D["peak"]
    c0 = WIN // 2 - peak
    T = np.stack(D["tmpl"]).astype(np.float32)                       # (K, nsamp, C)
    S = np.stack([X[:, c0 + L:c0 + L + nsamp] for L in range(-max_lag, max_lag + 1)], 1)   # (n, lags, nsamp, C)
    out = []
    best = None
    for k in range(len(T)):
        num = np.einsum("nlsc,sc->nl", S, T[k])
        den = float((T[k] * T[k]).sum())
        g = np.clip(num / den, 0.6, 1.6) if den > 0 else np.zeros_like(num)
        # residual over the detection's own window: the template sits at lag L, the window at 0
        r = np.empty(num.shape, np.float32)
        for li, L in enumerate(range(-max_lag, max_lag + 1)):
            M = np.zeros((nsamp + 2 * max_lag,) + T.shape[2:], np.float32)
            M[max_lag + L:max_lag + L + nsamp] = T[k]
            M = M[max_lag:max_lag + nsamp]
            R = X[:, c0:c0 + nsamp] - g[:, li, None, None] * M[None]
            r[:, li] = (R ** 2).mean((1, 2))
        li = np.argmin(r, 1)
        rk = r[np.arange(len(r)), li]
        if best is None:
            best = (np.zeros(len(X), int), li - max_lag, rk)
        else:
            m = rk < best[2]
            best = (np.where(m, k, best[0]), np.where(m, li - max_lag, best[1]), np.where(m, rk, best[2]))
    if best is None:
        return out
    return list(zip(best[0].tolist(), best[1].tolist(), best[2].tolist()))


def _read_windows(read2, times, sd):
    return np.stack([read2(int(t) - WIN // 2, int(t) + WIN // 2) for t in times]).astype(np.float32) / sd


def assign(read2, res1, clu1, spk1, res2, nsamp, peak, sr, *, units, n_samples, block_min=30.0, how="cnn",
           min_n=30, equiv_cos=0.97, steps=3000, batch=64, width=64, thr=0.7, resid_q=0.95, on_dt=3.0,
           refractory_ms=1.0, cap_ratio=0.5, cap_min=50, seed=0, log=None, chunk=2048):
    """Judge each round-2 spike (res2, sorted) against round 1's units.  Returns per-row arrays kind, unit,
    dt, p, resid, bound, block and `blocks` (one dict per block)."""
    log = log or (lambda s: None)
    res1 = np.asarray(res1, np.int64)
    clu1 = np.asarray(clu1, np.int64)
    res2 = np.asarray(res2, np.int64)
    n2 = len(res2)
    out = dict(kind=np.full(n2, UNEXPLAINED, np.int8), unit=np.full(n2, -1, np.int64), dt=np.full(n2, np.nan),
               p=np.full(n2, np.nan), resid=np.full(n2, np.nan), bound=np.full(n2, np.nan),
               block=np.full(n2, -1, np.int32))
    all_times = np.sort(np.r_[res1, res2])
    rng = np.random.default_rng(seed)
    L = max(1, int(round(block_min * 60 * sr)))
    info = []
    in_units = np.isin(clu1, list(units))
    for b, (c0, c1, lo, hi) in enumerate(fc.block_windows(int(n_samples), L)):
        rt = np.flatnonzero((res2 >= c0) & (res2 < c1))
        if not len(rt):
            continue
        rows = np.flatnonzero((res1 >= lo) & (res1 < hi) & in_units)
        ex, small, size = examples(spk1, res1, clu1, rows, units, all_times, nsamp, min_n=min_n, rng=rng)
        noise = noise_windows(read2, lo, hi, all_times, nsamp, 4000, rng)
        out["block"][rt] = b
        if not ex or len(noise) < 60:
            log(f"[rounds] block {b}: {'no round-1 unit with ' + str(min_n) + ' spikes' if not ex else 'too little noise'}"
                f" -- {len(rt):,} round-2 spikes stay new")
            info.append(dict(block=b, classes=0, rows=len(rt)))
            continue
        nh = max(20, len(noise) // 5)
        cal_noise, noise = noise[:nh], noise[nh:]
        sd = 1.4826 * np.median(np.abs(noise - np.median(noise)), axis=(0, 1))
        sd = np.where(sd > 0, sd, 1.0).astype(np.float32)
        us = sorted(ex)
        D = fc.classes_from(us, {c: ex[c][0] for c in us}, {c: ex[c][2] for c in us}, size_of=size, sd=sd,
                            noise=noise, small=small, nsamp=nsamp, peak=peak, equiv_cos=equiv_cos)
        hold = [np.concatenate([ex[c][1] for c in m]) for m in D["members"]]
        Xcal, _ = calibration_windows(hold, cal_noise, peak, rng)
        Xcal = Xcal / sd
        log(f"[rounds] block {b}: {len(D['classes'])} classes from {sum(len(m) for m in D['members'])} round-1 units, "
            f"{len(rt):,} round-2 spikes to judge ({how})")
        if how == "cnn":
            p = fc.train(D, steps=steps, batch=batch, width=width, seed=seed + b, log=log)
            bound, ncal = fc.residual_bound(p, D, Xcal, thr=thr, resid_q=resid_q, on_dt=on_dt)
            for i in range(0, len(rt), chunk):
                r = rt[i:i + chunk]
                got = fc.explain_windows(p, D, _read_windows(read2, res2[r], sd), bound, ncal, thr=thr, on_dt=on_dt)
                for row, (kind, named, rr, _, _, _) in zip(r, got):
                    out["resid"][row] = rr
                    out["bound"][row] = bound
                    k = {fc.ONE: ONE, fc.COLLISION: COLLISION, fc.SHADOW: RESIDUE}.get(kind, UNEXPLAINED)
                    out["kind"][row] = k
                    if named and k != UNEXPLAINED:
                        out["unit"][row], out["dt"][row], out["p"][row] = named[0]
        else:
            cal = template_answer(D, Xcal)
            ncal = len(cal)
            bound = float(np.quantile([z[2] for z in cal], resid_q)) if ncal >= 20 else float("inf")
            for i in range(0, len(rt), chunk):
                r = rt[i:i + chunk]
                for row, (k, lag, rr) in zip(r, template_answer(D, _read_windows(read2, res2[r], sd))):
                    out["resid"][row] = rr
                    out["bound"][row] = bound
                    if rr <= bound:
                        out["kind"][row] = ONE
                        out["unit"][row], out["dt"][row], out["p"][row] = D["classes"][k], float(lag), 1.0
        ks = out["kind"][rt]
        info.append(dict(block=b, classes=len(D["classes"]), rows=len(rt), calib=ncal, bound=bound,
                         **{KIND_NAMES[k]: int((ks == k).sum()) for k in (ONE, COLLISION, RESIDUE, UNEXPLAINED)}))
        log(f"[rounds]   residual bound {bound:.3g} (q {resid_q} of {ncal} held-out round-1 spikes) | "
            + "  ".join(f"{KIND_NAMES[k]} {int((ks == k).sum()):,}" for k in (ONE, COLLISION, RESIDUE, UNEXPLAINED)))
    guard(out, res1, clu1, res2, sr, refractory_ms=refractory_ms, cap_ratio=cap_ratio, cap_min=cap_min, log=log)
    out["blocks"] = info
    return out


def guard(u, res1, clu1, res2, sr, *, refractory_ms=1.0, cap_ratio=0.5, cap_min=50, log=None):
    """The guards, in place on u: (1) a spike given to unit k within refractory_ms of one of k's round-1
    spikes, or of a better-fitting round-2 spike given to k, is REFRACTORY; (2) a unit given more than
    max(cap_min, cap_ratio x its round-1 spikes) keeps the best-fitting ones, the rest are CAPPED."""
    log = log or (lambda s: None)
    ref = max(1, int(round(refractory_ms * 1e-3 * sr)))
    given = np.isin(u["kind"], GIVEN)
    n_ref = n_cap = 0
    for k in np.unique(u["unit"][given]):
        rows = np.flatnonzero(given & (u["unit"] == k))
        t1 = np.sort(res1[clu1 == k])
        if len(t1):
            j = np.searchsorted(t1, res2[rows])
            d = np.minimum(np.abs(t1[np.clip(j, 0, len(t1) - 1)] - res2[rows]),
                           np.abs(t1[np.clip(j - 1, 0, len(t1) - 1)] - res2[rows]))
            bad = rows[d < ref]
            u["kind"][bad] = REFRACTORY
            n_ref += len(bad)
            rows = rows[d >= ref]
        # among round 2's own: of two closer than the refractory period, the worse fit goes
        order = rows[np.argsort(u["resid"][rows], kind="stable")]
        kept, kept_t = [], []                              # kept_t: the kept spikes' times, sorted
        for r in order:
            t = int(res2[r])
            i = bisect.bisect_left(kept_t, t)
            if (i < len(kept_t) and kept_t[i] - t < ref) or (i > 0 and t - kept_t[i - 1] < ref):
                u["kind"][r] = REFRACTORY
                n_ref += 1
            else:
                kept_t.insert(i, t)
                kept.append(r)
        cap = max(int(cap_min), int(np.ceil(cap_ratio * len(t1))))
        if len(kept) > cap:
            worst = sorted(kept, key=lambda r: u["resid"][r])[cap:]
            u["kind"][worst] = CAPPED
            n_cap += len(worst)
            log(f"[rounds] unit {k}: {len(kept):,} given, more than its cap {cap:,} -- the {len(worst):,} worst "
                f"fitting stay new")
    if n_ref:
        log(f"[rounds] {n_ref:,} spikes given to a unit within {refractory_ms:g} ms of another of its spikes: residues")
    return u


def relabel(u, clu2, top):
    """The round-2 .clu: given spikes -> their unit, residues -> top + 1, the rest keep their round-2
    cluster (0, 1 and the reserved ids as they are, others from top + 2 on) or, without one, top + 2.
    Returns (labels, residue id, {round-2 cluster: new id})."""
    n = len(u["kind"])
    R = top + 1
    if clu2 is None:
        _below_block(top + 2, "the id of round 2's spikes")
        out = np.full(n, top + 2, np.int64)
        mp = {}
    else:
        clu2 = np.asarray(clu2, np.int64)
        ids = np.unique(clu2)
        asis = (ids == 0) | (ids == 1) | fch.is_reserved(ids)      # not units: as they are
        mp = {int(c): top + 2 + i for i, c in enumerate(ids[~asis])}
        _below_block(top + 1 + len(mp), "the highest new cluster id")
        mp.update({int(c): int(c) for c in ids[asis]})
        out = np.array([mp[int(c)] for c in clu2], np.int64)
    g = np.isin(u["kind"], GIVEN)
    out[g] = u["unit"][g]
    out[np.isin(u["kind"], (RESIDUE, REFRACTORY))] = R
    return out, R, mp


def write_manifest(path, res2, u, clu2, out_clu, header):
    with nio.atomic_write(path, "w") as f:
        for k, v in header.items():
            f.write(f"# {k}: {v}\n")
        f.write("\t".join(MANIFEST_COLS) + "\n")
        for r in range(len(res2)):
            f.write(f"{r}\t{int(res2[r])}\t{KIND_NAMES[int(u['kind'][r])]}\t"
                    f"{'' if u['unit'][r] < 0 else int(u['unit'][r])}\t"
                    + "\t".join("" if not np.isfinite(u[c][r]) else f"{u[c][r]:.4g}" for c in ("dt", "p", "resid", "bound"))
                    + f"\t{int(u['block'][r])}\t{'' if clu2 is None else int(clu2[r])}\t{int(out_clu[r])}\n")
    return path


def read_manifest_header(path):
    h = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("# "):
                break
            k, _, v = line[2:].rstrip("\n").partition(": ")
            h[k] = v
    return h


# ─────────────────────────────── merge ───────────────────────────────

def merge(res1, clu1, res2, clu2, units, *, top, drop=(), same_spike=SAME_SPIKE, stats=None):
    """One sort of both rounds.  A round-2 cluster in `units` (the round-1 units the assign stage could give
    spikes to) that is a round-1 cluster keeps its id, 0, 1 and the reserved ids (fiber_chunks: spikes not
    sorted) keep theirs, every other round-2 cluster gets a new id from top + 1 on, below the reserved
    block.  A round-2 spike on the same sample as a round-1 spike of the same
    cluster is dropped, and so is every round-2 spike of a cluster in `drop` (the residue cluster: what
    the subtraction left of spikes round 1 already holds).

    A row of a reserved cluster of round 1 that round 2 detected again (found_again, within same_spike
    samples; None: not looked for) is one spike with a row in each round.  Round 1's row takes the cluster
    round 2 gave the spike -- unless that is a reserved one or in `drop`: then it stays where it is -- and
    round 2's row is left out, so the spike is in the sort once, in round 1's row (the group's rows are
    round 1's).  `stats`, a dict, gets `again` (such rows), `moved` (those that took a cluster) and
    `in_unit` (those whose new cluster is neither 0 nor 1).

    Round 1's rows keep their order; round 2's go among them by time.  Returns
    (order: rows into concat(round 1, round 2), labels, round (1/2) per output row, {round-2 cluster:
    id}, dropped: the round-2 spikes on a round-1 spike of the same cluster and those of `drop`)."""
    clu1 = np.asarray(clu1, np.int64)
    clu2 = np.asarray(clu2, np.int64)
    if stats is not None:
        stats.update(again=0, moved=0, in_unit=0)
    have1 = set(np.unique(clu1).tolist())
    mp, nxt = {}, top + 1
    for c in np.unique(clu2).tolist():
        if c in (0, 1) or fch.is_reserved(c) or (c in units and c in have1):
            mp[c] = c
        else:
            mp[c] = nxt
            nxt += 1
    _below_block(nxt - 1, "the highest new cluster id")
    res1 = np.asarray(res1, np.int64)
    res2 = np.asarray(res2, np.int64)
    n1 = len(res1)
    lab = np.r_[clu1, np.array([mp[int(c)] for c in clu2], np.int64)]
    rnd = np.r_[np.ones(n1, np.int8), np.full(len(res2), 2, np.int8)]
    # a round-2 spike on the same sample as a round-1 spike of the same cluster: dropped
    key = lambda tt, ll: tt * (int(max(lab.max(initial=0), 0)) + 1) + ll   # noqa: E731  (time, cluster) as one number
    dup2 = np.isin(key(res2, lab[n1:]), key(res1, clu1)) | np.isin(clu2, list(drop))
    n_dup = int(dup2.sum())
    if same_spike is not None:                          # round 1's reserved rows that round 2 found again
        r1rows, r2rows = found_again(res1, clu1, res2, tol=same_spike)
        take = ~np.isin(clu2[r2rows], list(drop)) & ~fch.is_reserved(lab[n1 + r2rows])
        lab[r1rows[take]] = lab[n1 + r2rows[take]]
        dup2[r2rows] = True
        if stats is not None:
            new = lab[r1rows[take]]
            stats.update(again=len(r1rows), moved=int(take.sum()), in_unit=int(((new != 0) & (new != 1)).sum()))
    # round 1's rows keep their order (a realign leaves a few out of time order, and an added-rows
    # stage needs the group's rows as they are); round 2's go among them by time
    o2 = np.flatnonzero(~dup2)
    o2 = o2[np.argsort(res2[o2], kind="stable")]
    env = np.maximum.accumulate(res1) if n1 else res1
    slot = np.r_[np.arange(n1, dtype=np.float64), np.searchsorted(env, res2[o2], side="right") - 0.5]
    rows = np.r_[np.arange(n1), n1 + o2]
    o = rows[np.argsort(slot, kind="stable")]
    return o, lab[o], rnd[o], mp, n_dup


def merged_fet(fet1, spk1, spk2, basis, res2, n_check=300):
    """Round 2's .fet rows in round 1's feature space, or (None, why).  Round 1's own rows are its .fet
    as it is; a round-2 row is its waveform projected through round 1's PCA basis, then -- when round 1's
    .fet has them -- the per-channel peak |amplitude| columns, then the time.  Checked first on round 1:
    its waveforms projected the same way must give its own .fet (to the integer), else nothing is made."""
    try:
        from . import fiber_pca as fp
    except ImportError:
        import fiber_pca as fp
    fet1 = np.asarray(fet1, np.int64)
    k = min(n_check, len(spk1))
    if not k or not len(fet1):
        return None, "round 1 has no spikes to check the basis on"
    C = spk1.shape[2]
    for realign in (False, True):
        P1 = fp.cluster_features(np.asarray(spk1[:k], np.float32), basis, realign=realign)
        if P1 is None:
            return None, "the basis does not fit the waveforms' channels"
        P = P1.shape[1]
        extra = fet1.shape[1] - 1 - P
        if extra not in (0, C):
            return None, f"round 1's .fet has {fet1.shape[1]} columns, the basis gives {P} (+ time)"
        if np.max(np.abs(np.round(P1) - fet1[:k, :P])) <= 1:
            break
    else:
        return None, "round 1's waveforms projected through its basis do not give its .fet"
    peak = lambda w: np.abs(np.asarray(w, np.float64)).max(1).round()   # noqa: E731
    if extra and np.max(np.abs(peak(spk1[:k]) - fet1[:k, P:P + C])) > 1:
        return None, "round 1's .fet has extra columns that are not the per-channel peaks"
    P2 = fp.cluster_features(np.asarray(spk2, np.float32), basis, realign=realign)
    cols = [np.round(P2)] + ([peak(spk2)] if extra else []) + [np.asarray(res2, np.float64)[:, None]]
    return np.hstack(cols).astype(np.int64), ""


def cross_round_isi(t, lab, rnd, sr, refractory_ms, units):
    """{unit: ISIs below refractory_ms between a round-1 and a round-2 spike}."""
    ref = refractory_ms * 1e-3 * sr
    out = {}
    for c in units:
        m = np.flatnonzero(lab == c)
        if len(m) < 2:
            continue
        d = np.diff(t[m])
        cross = rnd[m][1:] != rnd[m][:-1]
        k = int(((d < ref) & cross).sum())
        if k:
            out[int(c)] = k
    return out


# ─────────────────────────────── the stage ───────────────────────────────

def _have_jax():
    try:
        import jax  # noqa: F401
        import optax  # noqa: F401
        return True
    except ImportError:
        return False


def main(argv=None):
    gcfg = cfgmod.load_global_config()
    ap = argparse.ArgumentParser(
        description="Carry round 1's curated units over to the spikes round 2 found (--do assign), and merge "
                    "the two curated rounds into one sort (--do merge).  Run on round 2's signal base.")
    ap.add_argument("base", help="round 2's base, e.g. <dir>/rat01-es1")
    ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="the method token of the .clu (default stderiv)")
    ap.add_argument("--in", dest="clu_stage", default=None,
                    help="assign: round 2's clu stage whose clusters the new spikes keep (default or '': FK_ROUNDS_IN, "
                         "else the base .clu if there is one, else none); merge: round 2's curated stage (default or "
                         "'': FK_ROUNDS_IN, else the one recorded in the .lineage, else the assign stage, else the "
                         "newest)")
    ap.add_argument("--out", dest="out_tag", default=None, help="output stage (assign: r1, merge: rounds)")
    ap.add_argument("--r1-base", default="", help="round 1's base (default: this base less its last code)")
    ap.add_argument("--assign-tag", default="r1", help="merge: the assign stage whose manifest names the units")
    for name, (dest, typ, fb, hlp) in _KNOBS.items():
        d = cfgmod.knob_value(name, typ, fb, gcfg)
        kw = {"choices": {"FK_ROUNDS_DO": ("assign", "merge"),
                          "FK_ROUNDS_ASSIGN": ("auto", "cnn", "template"),
                          "FK_ROUNDS_KEEP_RESIDUES": ("off", "on"),
                          "FK_ROUNDS_REFIL": ("auto", "on", "off")}.get(name)}
        ap.add_argument("--" + dest.replace("_", "-"), dest=dest, type=typ, default=d,
                        help=f"{hlp} [{name}; default {d}]", **{k: v for k, v in kw.items() if v})
    try:                                                 # --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:
        import stages as _stages
    _stages.add_io_aliases(ap, "fiber-rounds")
    cfgmod.check_choice_defaults(ap)
    a = ap.parse_args(argv)
    a.keep_residues = a.keep_residues == "on"
    if not a.clu_stage:                                  # a plan step without `in:` passes --in ''
        a.clu_stage = cfgmod.knob_value("FK_ROUNDS_IN", str, "", gcfg) or None
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731

    cfg = sy.resolve_session_params(a.base, a.elec, verbose=False, require=("channels", "ntotal", "nsamp", "sr"))
    base = cfg["base"]
    NS = int(cfg["nsamp"]); sr = float(cfg["sr"]); nch = len(cfg["channels"])
    peak = int(cfg["peak"]) if cfg.get("peak") is not None else NS // 2
    r1 = a.r1_base
    rnd = None
    if not r1:
        r1, rnd = parent_base(base)
        if r1 is None:
            raise SystemExit(f"fiber-rounds: {os.path.basename(base)} does not end in a subtraction (s<r>): "
                             "name round 1's base with --r1-base")
    elif not os.path.isabs(r1):
        r1 = os.path.join(os.path.dirname(base), r1)
    m = a.clu_method
    res2 = np.asarray(nio.read_res(base, a.elec), np.int64)
    res1 = np.asarray(nio.read_res(r1, a.elec), np.int64)
    out_default = {"assign": "r1", "merge": "rounds"}[a.do]
    tag = a.out_tag or out_default
    r1_tag, r1_path = pick_stage(r1, a.elec, m, a.r1_stage, n_spikes=len(res1), log=log)
    _, clu1 = nio.read_clu_file(r1_path, n_spikes=len(res1))
    clu1 = np.asarray(clu1, np.int64)
    top = top_id(clu1)                                  # below the reserved block
    rsv1 = fch.is_reserved(clu1)
    log(f"[rounds] {os.path.basename(base)} group {a.elec} ({a.do}): round {rnd or '?'}, {len(res2):,} spikes | "
        f"round 1: {os.path.basename(r1_path)}, {len(res1):,} spikes")

    if a.do == "assign":
        clu2 = None
        if a.clu_stage:
            _, clu2 = nio.read_clu_file(nio.session_path(base, "clu", a.elec, variant=m, tag=a.clu_stage),
                                        n_spikes=len(res2))
        elif os.path.exists(nio.session_path(base, "clu", a.elec, variant=m)):
            _, clu2 = nio.read_clu_file(nio.session_path(base, "clu", a.elec, variant=m), n_spikes=len(res2))
        if np.any(np.diff(res2) < 0):
            raise SystemExit("fiber-rounds: round 2's .res is not in time order")
        sp = raw_spk_path(r1, a.elec)
        if not sp:
            raise SystemExit(f"fiber-rounds: round 1's raw .spk ({os.path.basename(r1)}.spk.{a.elec}) not found: "
                             "the examples are cut from it")
        spk1 = nio.open_spk_file(sp, NS, nch)
        nio.check_spk_count(len(res1), spk1, sp, NS, nch)
        sig = f"{base}.fil"
        if not os.path.exists(sig):
            raise SystemExit(f"fiber-rounds: round 2's filtered recording {sig} not found")
        mm = nio.open_signal(sig, int(cfg["ntotal"]))
        read2 = fd.memmap_reader(mm, cfg["channels"])
        how = a.assign
        if how == "auto":
            how = "cnn" if _have_jax() else "template"
            log(f"[rounds] --assign auto: {how}" + ("" if how == "cnn" else " (no JAX; pip install 'fiber-kit[cnn]')"))
        elif how == "cnn" and not _have_jax():
            fc._jax("fiber-rounds")                     # the install line
        units = units_of(clu1)
        if rsv1.any():
            log("[rounds] round 1's reserved clusters ("
                + ", ".join(f"{int(c)}: {int((clu1 == c).sum()):,}" for c in np.unique(clu1[rsv1]))
                + " spikes) are not units: no round-2 spike is given to them")
        u = assign(read2, res1, clu1, spk1, res2, NS, peak, sr, units=units, n_samples=mm.shape[0],
                   block_min=a.block_min, how=how, min_n=a.min_n, steps=a.steps, width=a.width, thr=a.thr,
                   resid_q=a.resid_q, refractory_ms=a.refractory_ms, cap_ratio=a.cap_ratio, cap_min=a.cap_min,
                   seed=a.seed, log=log)
        lab, R, mp = relabel(u, clu2, top)
        path = nio.write_clu(base, a.elec, lab, variant=m, tag=tag)
        man = write_manifest(nio.session_path(base, "rounds", a.elec, variant=m, tag=tag) + ".tsv", res2, u, clu2, lab,
                             {"stage": "fiber-rounds assign", "r1": os.path.basename(r1_path), "r1_stage": r1_tag,
                              "units": ",".join(map(str, units)), "residue_cluster": R, "judge": how})
        n = max(1, len(res2))
        log("[rounds] " + "  ".join(f"{KIND_NAMES[k]} {int((u['kind'] == k).sum()):,} ({(u['kind'] == k).sum() / n:.1%})"
                                    for k in (ONE, COLLISION, RESIDUE, REFRACTORY, CAPPED, UNEXPLAINED)))
        log(f"[rounds] wrote {os.path.basename(path)}: {int(np.isin(u['kind'], GIVEN).sum()):,} spikes in "
            f"{len(np.unique(u['unit'][np.isin(u['kind'], GIVEN)]))} round-1 units (same ids), residues in {R}, the "
            f"rest " + (f"in {top + 2}" if clu2 is None else f"in their round-2 clusters (from {top + 2} on)"))
        log(f"[rounds] wrote {os.path.basename(man)}")
        return 0

    # merge
    # round 2 as curated: the stage asked for, else the assign stage (what ndm_stripdat's cluStage reads
    # in the two-round template), else the newest
    r2_tag, r2_path = pick_stage(base, a.elec, m, a.clu_stage or "auto", n_spikes=len(res2),
                                 prefer=(a.assign_tag,), log=log)
    _, clu2 = nio.read_clu_file(r2_path, n_spikes=len(res2))
    clu2 = np.asarray(clu2, np.int64)
    man = nio.session_path(base, "rounds", a.elec, variant=m, tag=a.assign_tag) + ".tsv"
    if os.path.exists(man):
        h = read_manifest_header(man)
        units = {int(x) for x in h.get("units", "").split(",") if x}
        R = int(h.get("residue_cluster", "-1"))
    else:
        log(f"[rounds] no {os.path.basename(man)}: every round-2 cluster gets a new id")
        units, R = set(), -1
    n_res = int((clu2 == R).sum()) if R >= 0 else 0
    drop = () if a.keep_residues or not n_res else (R,)
    st = {}
    o, lab, rd, mp, ndup = merge(res1, clu1, res2, clu2, units, top=top, drop=drop, stats=st)
    t = np.r_[res1, res2][o]
    if n_res:
        log(f"[rounds] the residue cluster {R} holds {n_res:,} round-2 spikes (what the subtraction left of spikes "
            f"round 1 holds): " + (f"merged as cluster {mp[R]} (--keep-residues)" if a.keep_residues
                                   else "not merged (--keep-residues merges them)"))
        ndup -= 0 if a.keep_residues else n_res
    res_v = nio.resolve_any(r1, "res", a.elec).variant
    paths = [nio.write_res(r1, a.elec, t, variant=res_v, tag=tag),
             nio.write_clu(r1, a.elec, lab, variant=m, tag=tag),
             nio.write_clu_file(nio.session_path(r1, "rnd", a.elec, variant=m, tag=tag), rd.astype(np.int64))]
    try:
        from .fiber_pca import read_pcad as fp_read
    except ImportError:
        from fiber_pca import read_pcad as fp_read
    spk_done = []
    for v in dict.fromkeys([m, "standard"]):
        p1 = raw_spk_path(r1, a.elec) if v == "standard" else nio.method_spk_path(r1, a.elec, v)[0]
        p2 = raw_spk_path(base, a.elec) if v == "standard" else nio.method_spk_path(base, a.elec, v)[0]
        if not (p1 and p2):
            continue
        s1, s2 = nio.open_spk_file(p1, NS, nch), nio.open_spk_file(p2, NS, nch)
        if len(s1) != len(res1) or len(s2) != len(res2):
            log(f"[rounds] .spk {v}: {len(s1):,}/{len(s2):,} waveforms for {len(res1):,}/{len(res2):,} spikes -- not merged")
            continue
        waves = np.concatenate([np.asarray(s1), np.asarray(s2)])[o]
        paths.append(nio.write_spk(r1, a.elec, waves, variant=v, tag=tag))
        spk_done.append(v)
        px = merged_spkx(r1, base, a.elec, v, res1=res1, res2=res2, o=o, n_rows=len(t), times=t, waves=waves,
                         tag=tag, r1_tag=r1_tag, r2_tag=r2_tag, cfg=cfg, nsamp=NS, log=log)
        if px:
            paths.append(px)
        if v != m:
            continue
        fet_p = nio.session_path(r1, "fet", a.elec, variant=m)
        pca_p = nio.session_path(r1, "pca", a.elec, variant=m)
        if not (os.path.exists(fet_p) and os.path.exists(pca_p)):
            continue
        try:
            f1 = nio.read_fet_file(fet_p)
            rows2, why = (None, f"{os.path.basename(fet_p)} holds {f1.n_spikes:,} rows for {len(res1):,} spikes") \
                if f1.n_spikes != len(res1) else merged_fet(f1.values, s1, s2, fp_read(pca_p), res2)
        except (ValueError, OSError) as e:
            rows2, why = None, str(e)
        if rows2 is None:
            log(f"[rounds] {m}: no .fet ({why})")
            continue
        paths.append(nio.write_fet(r1, a.elec, np.vstack([f1.values, rows2])[o], variant=m, tag=tag))
    if m not in spk_done:
        log(f"[rounds] no .spk.{m} for both rounds: the stage has no waveforms of its method")
    elif not any(p.endswith(nio.session_path(r1, "fet", a.elec, variant=m, tag=tag)) for p in paths):
        log(f"[rounds] no .fet.{m} written: run the features on stage '{tag}' before Klusters")
    isi = cross_round_isi(t, lab, rd, sr, a.refractory_ms, units_of(lab))
    kept_ids = sorted(c for c in units_of(list(mp)) if c in units and mp[c] == c)
    new_ids = sorted(c for c in units_of(list(mp)) if c not in kept_ids)
    log(f"[rounds] merged {len(res1):,} round-1 + {int((rd == 2).sum()):,} round-2 spikes ({ndup:,} on a round-1 spike of "
        f"the same cluster dropped) | round 2: {os.path.basename(r2_path)}; {len(kept_ids)} clusters joined their "
        f"round-1 unit, {len(new_ids)} new from {top + 1} on")
    if rsv1.any():
        log(f"[rounds] round 1's reserved clusters held {int(rsv1.sum()):,} spikes of no unit ("
            + ", ".join(f"{int(c)}: {int((clu1 == c).sum()):,}" for c in np.unique(clu1[rsv1]))
            + f"): round 2 detected {st['again']:,} of them again (a round-2 spike within {SAME_SPIKE} samples).  "
              f"{st['moved']:,} of those rows take the cluster round 2 gave the spike ({st['in_unit']:,} a unit's) "
              f"and round 2's {st['again']:,} rows are left out; {int(fch.is_reserved(lab[rd == 1]).sum()):,} of "
              "round 1's rows stay in a reserved cluster")
    if isi:
        log(f"[rounds] ISIs below {a.refractory_ms:g} ms across the rounds: "
            + ", ".join(f"{c} ({k})" for c, k in sorted(isi.items(), key=lambda kv: -kv[1])[:12]))
    log(f"[rounds] wrote {', '.join(os.path.basename(p) for p in paths)}")
    refil_signal(r1, a.refil, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
