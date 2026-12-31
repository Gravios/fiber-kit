#!/usr/bin/env python3
"""fiber-partner-rows -- the second spikes of the collision rows become rows of their own (0.200.0).

A collision row holds two spikes: its own unit's and a partner's.  The detector does not fire twice within its
dead time, so the partner is no row: the stage's .eap only names it, by a unit and an offset from its row
(fiber-place-collided, fiber-collide).  That name comes from a fit inside one row's window and nothing else
backs it.  This stage makes rows of the partners that stand apart from their row, so the stages after it sort
them by their own waveforms:

    fiber-partner-rows <session> <group> --clu-stage <tag> [--eap-stage <tag>] [--out-tag <tag>_rows]

Unit by unit (the rows of one cluster, then the next), for every partner the .eap names at --gap samples or more
from its row's peak:

  1. THE WINDOW.  The recording is cut at the partner's time (the .fil the spikes were cut from), and the row's
     own unit is taken off it: the median of the unit's --local-n clean spikes nearest in time, at the size it
     has in the row.
  2. ITS PEAK.  The deepest trough left within --align samples of that time, on any channel, in noise SD; the
     partner's time moves to it.
  3. IS A SPIKE THERE?  The same measure on the unit's clean spikes -- rows that name no partner -- at offsets
     drawn from the unit's own partners says what a row without a second spike leaves there.  A partner must be
     deeper than the --null-q quantile of that, and than --min-depth.  A unit with fewer than --min-null clean
     spikes passes none.
  4. IS IT A ROW ALREADY?  One within --near samples of a row of the stage, or of another new spike (the deeper
     stays), is left out.
  5. WHOSE?  If what is left correlates at --min-corr or more with the named unit's median there, at --min-scale
     to --max-scale of its size, the spike goes to that unit, as ONE NEW CHILD of it (as fiber-pursue's do), so
     fiber-cells, fiber-divide and fiber-sift judge it and a curator can take it out again.  If not, it is tested
     against every other unit but its row's own (--any-unit, 0.200.1): the unit whose median fits best, by the same
     limits and --any-margin ahead of the next, gets it, as a SECOND new child of that unit.  What fits no unit goes
     to one new cluster of second spikes no unit explains: the place to look for cells the sort does not hold.

A partner nearer than --gap stays what it was, a name in the .eap.  What the test finds goes into the record: a
partner that was tested and is not there is no longer named (--drop-empty 0 keeps the name), so its row is a clean
spike of its unit again; one that became a row is named by the cluster and the offset of that row.

THE OUTPUT is an added-rows stage (stage_rows; neurosuite-3 formats/addedrows.md): the .clu/.clc/.clp of all
rows, <base>.addrows.<g>.<out> and the deltas of the group's .res, .spk and .fet, cut from the .fil like any row.
The rows the input stage added (fiber-pursue's) are among them.  A new row is cut as recorded, so it holds its
row's spike as well; the stage's .eap says so -- the new row names its unit at 0 and the row's unit as its
partner -- and the old rows keep what the .eap said of them.  --spkc 1 writes the stage's .spkc from it.  Report:
<base>.partner_rows.<method>.<g>.<out>.tsv, a line per unit.

Not covered: a partner of a two-partner row is
tested like any other; the unnamed cluster is not clustered here.
"""
import argparse
import os
import sys

import numpy as np

try:
    from . import config as cfgmod
    from . import fiber_chunks as fch
    from . import fiber_collide as fco
    from . import fiber_decollide as fdc
    from . import fiber_pursue as fp
    from . import fiber_realign as fr
    from . import neuro_io as nio
    from . import session_yaml as sy
    from . import stage_rows as srw
except ImportError:                                       # pragma: no cover - script use
    import config as cfgmod
    import fiber_chunks as fch
    import fiber_collide as fco
    import fiber_decollide as fdc
    import fiber_pursue as fp
    import fiber_realign as fr
    import neuro_io as nio
    import session_yaml as sy
    import stage_rows as srw

PROG = "fiber-partner-rows"
_KNOBS = {
    "FK_PARTNER_ROWS_SIGNAL": ("signal", str), "FK_PARTNER_ROWS_SIGNAL_MISSING": ("signal_missing", str),
    "FK_PARTNER_ROWS_GAP": ("gap", int), "FK_PARTNER_ROWS_ALIGN": ("align", int), "FK_PARTNER_ROWS_NEAR": ("near", int),
    "FK_PARTNER_ROWS_NULL_Q": ("null_q", float), "FK_PARTNER_ROWS_MIN_DEPTH": ("min_depth", float),
    "FK_PARTNER_ROWS_MIN_NULL": ("min_null", int), "FK_PARTNER_ROWS_MIN_CORR": ("min_corr", float),
    "FK_PARTNER_ROWS_MIN_SCALE": ("min_scale", float), "FK_PARTNER_ROWS_MAX_SCALE": ("max_scale", float),
    "FK_PARTNER_ROWS_ANY_UNIT": ("any_unit", int), "FK_PARTNER_ROWS_ANY_MARGIN": ("any_margin", float),
    "FK_PARTNER_ROWS_LOCAL_N": ("local_n", int), "FK_PARTNER_ROWS_BUCKET_S": ("bucket_s", float),
    "FK_PARTNER_ROWS_DROP_EMPTY": ("drop_empty", int), "FK_PARTNER_ROWS_SPKC": ("spkc", int),
}
NULL_CAP = 600                                            # clean spikes of a unit the null is measured on
BATCH = 20000


def partners(pairs, clu, gap):
    """(row, unit, offset from the row's own spike, lag as the .eap has it) of every partner the .eap names at `gap`
    samples or more from its row's peak, and how many it names in all.  pairs {row: [(unit, lag), ...]} (fiber_collide.known_cells), rows of the stage."""
    R, V, D, L, named = [], [], [], [], 0
    for r, cells in pairs.items():
        me = [c for c in cells if c[0] == int(clu[r])][:1] or cells[:1]
        for v, d in cells:
            if (v, d) == me[0]:
                continue
            named += 1
            if abs(d - me[0][1]) >= gap:
                R.append(r); V.append(v); D.append(d - me[0][1]); L.append(d)
    return np.array(R, np.int64), np.array(V, np.int64), np.array(D, np.int64), np.array(L, np.int64), named


def own_part(T, d, a):
    """What the row's unit leaves in a window `d` samples later than its row's: a * T moved, 0 where T ends.
    T (n, ns, nc), d (n,), a (n,)."""
    n, ns, _ = T.shape
    j = np.arange(ns)[None, :] + d[:, None]
    ok = (j >= 0) & (j < ns)
    out = T[np.arange(n)[:, None], np.clip(j, 0, ns - 1)] * ok[:, :, None]
    return out * a[:, None, None]


def gain(X, T):
    """Size of T in each window X, between 0.5 and 1.5."""
    return np.clip((X * T).sum((1, 2)) / np.maximum((T * T).sum((1, 2)), 1e-9), 0.5, 1.5)


def trough(R, sd, at, align):
    """The deepest trough of R (n, ns, nc) within `align` samples of sample `at`, any channel: (depth in noise SD,
    its sample less `at`)."""
    lo, hi = max(0, at - align), min(R.shape[1], at + align + 1)
    z = -R[:, lo:hi] / sd[None, None, :]
    flat = z.reshape(len(z), -1)
    k = flat.argmax(1)
    return flat[np.arange(len(z)), k], k // R.shape[2] + lo - at


def cut(sig, cfg, elec, times, index):
    """The standard records of the recording at `times`, as the group's are cut (fiber_pursue.write_deltas)."""
    raw = fr.reextract_from_fil(sig, cfg["channels"], times, int(cfg["nsamp"]) + 1, index + 1)
    return np.asarray(fr._derive_from_fil("standard", raw, cfg, elec), np.float32)


def find(res, clu, spk, sig, cfg, elec, index, taken, R, V, D, *, sr, gap=8, align=2, near=6, null_q=0.99, min_depth=3.0,
         min_null=50, min_corr=0.6, min_scale=0.5, max_scale=1.6, any_unit=True, any_margin=0.05, local_n=300, bucket_s=300.0,
         skip=(0, 1), seed=0, log=None):
    """The partners that become rows.  res, clu, spk: the stage's rows; taken (N,) bool: its collision rows, in no
    median; R, V, D: partners().  Returns (times, unit or -1 for no unit, source row, offset from it, depth, index into
    R of each, how the unit was found: 0 = the one named, 1 = another unit's shape fits, -1 = none), by time; the indices
    into R of the partners that were tested and are not there; the report's lines."""
    log = log or (lambda m: None)
    ns, nc = spk.shape[1:]
    rng = np.random.default_rng(seed)
    sd = fco.noise_sd(spk, rng)
    get = lambda r: np.asarray(spk[r], np.float32)                     # noqa: E731
    times = res / float(sr)
    t0, span = float(times.min()), float(times.max() - times.min()) + 1e-6
    nbk = max(int(np.ceil(span / bucket_s)), 1)
    centers = t0 + (np.arange(nbk) + 0.5) * (span / nbk)
    blk_of = lambda r: np.minimum(((times[r] - t0) / (span / nbk)).astype(int), nbk - 1)      # noqa: E731
    units = [int(u) for u in np.unique(clu) if int(u) not in set(skip) and not fch.is_reserved(u)]
    clean = {u: np.flatnonzero((clu == u) & ~taken) for u in units}
    shapes = {}

    def shape(u, b):                                                   # the unit's median there, made when asked for
        if (u, b) not in shapes:
            r = clean.get(u, np.zeros(0, np.int64))
            shapes[(u, b)] = fco.unit_shapes(r, times, None, get, centers[b], local_n=local_n)[0] if len(r) >= 10 else None
        return shapes[(u, b)]

    inside = lambda t: (t - index - 1 >= 0) & (t - index + ns <= len(sig))     # noqa: E731
    out_t, out_v, out_r, out_d, out_z, out_k, out_h, empty, lines = [], [], [], [], [], [], [], [], []
    src_unit = clu[R]
    for u in units:
        m = np.flatnonzero(src_unit == u)
        line = dict(unit=u, spikes=int((clu == u).sum()), far=len(m), limit=float("nan"), passed=0, named=0, other=0, unnamed=0, empty=0)
        lines.append(line)
        if not len(m):
            continue
        cl = clean[u]
        if len(cl) < min_null:
            line["why"] = f"fewer than {min_null} clean spikes"
            continue
        # the null: the unit's clean spikes, at offsets its own partners have
        q = np.sort(rng.choice(cl, min(NULL_CAP, len(cl)), replace=False))
        dq = rng.choice(D[m], len(q))
        ok = inside(res[q] + dq)
        q, dq = q[ok], dq[ok]
        bq = blk_of(q)
        Tq = np.stack([shape(u, b) for b in bq]) if len(q) else np.zeros((0, ns, nc), np.float32)
        z0 = trough(cut(sig, cfg, elec, res[q] + dq, index) - own_part(Tq, dq, gain(get(q), Tq)), sd, index, align)[0] \
            if len(q) else np.zeros(0)
        if len(z0) < min_null:
            line["why"] = f"fewer than {min_null} clean spikes in the signal"
            continue
        lim = max(float(np.quantile(z0, null_q)), float(min_depth))
        line["limit"] = lim
        for c0 in range(0, len(m), BATCH):
            i = m[c0:c0 + BATCH]
            i = i[inside(res[R[i]] + D[i])]
            if not len(i):
                continue
            r, d = R[i], D[i]
            o = np.argsort(r)
            i, r, d = i[o], r[o], d[o]
            b = blk_of(r)
            T = np.stack([shape(u, x) for x in b])
            own = own_part(T, d, gain(get(r), T))
            z, at = trough(cut(sig, cfg, elec, res[r] + d, index) - own, sd, index, align)
            keep = z > lim
            empty.append(i[~keep])
            line["empty"] += int((~keep).sum())
            if not keep.any():
                continue
            i, r, d, b, T, at, z = i[keep], r[keep], d[keep], b[keep], T[keep], at[keep], z[keep]
            d2 = d + at                                                # at its own peak
            fine = inside(res[r] + d2)
            i, r, d2, b, T, z = i[fine], r[fine], d2[fine], b[fine], T[fine], z[fine]
            Rw = cut(sig, cfg, elec, res[r] + d2, index) - own_part(T, d2, gain(get(r), T))
            who = np.full(len(i), -1, np.int64)
            for v in np.unique(V[i]):
                for x in np.unique(b[V[i] == v]):
                    Tv = shape(int(v), int(x))
                    if Tv is None:
                        continue
                    s = np.flatnonzero((V[i] == v) & (b == x))
                    w, tv = Rw[s].reshape(len(s), -1), Tv.ravel()
                    scale = (w @ tv) / max(float(tv @ tv), 1e-9)
                    corr = (w @ tv) / np.maximum(np.linalg.norm(w, axis=1) * np.linalg.norm(tv), 1e-9)
                    who[s[(corr >= min_corr) & (scale >= min_scale) & (scale <= max_scale)]] = v
            how = np.where(who >= 0, 0, -1)
            if any_unit:                                               # not the unit named: does another unit's shape fit?
                for x in np.unique(b[who < 0]):
                    s = np.flatnonzero((who < 0) & (b == x))
                    cand = [c for c in units if c != u and shape(c, int(x)) is not None]     # not the row's own unit: it
                    if not len(cand):                                                         #   cannot fire again so soon
                        continue
                    M = np.stack([shapes[(c, int(x))].ravel() for c in cand])
                    w = Rw[s].reshape(len(s), -1)
                    dots = w @ M.T
                    scale = dots / np.maximum((M * M).sum(1), 1e-9)[None]
                    corr = dots / np.maximum(np.linalg.norm(w, axis=1)[:, None] * np.linalg.norm(M, axis=1)[None], 1e-9)
                    corr = np.where((scale >= min_scale) & (scale <= max_scale), corr, -1.0)
                    o = np.argsort(-corr, axis=1)
                    z1 = corr[np.arange(len(s)), o[:, 0]]
                    z2 = corr[np.arange(len(s)), o[:, 1]] if len(cand) > 1 else np.full(len(s), -1.0)
                    good = (z1 >= min_corr) & (z1 - np.maximum(z2, 0.0) >= any_margin)
                    who[s[good]] = np.array(cand)[o[good, 0]]
                    how[s[good]] = 1
            line["passed"] += len(i)
            out_t.append(res[r] + d2); out_v.append(who); out_r.append(r); out_d.append(d2); out_z.append(z); out_k.append(i)
            out_h.append(how)
    empty = np.concatenate(empty) if empty else np.zeros(0, np.int64)
    if not out_t:
        e = np.zeros(0, np.int64)
        return e, e, e, e, np.zeros(0), e, e, empty, lines
    t, v, r, d, z, k, h = (np.concatenate(x) for x in (out_t, out_v, out_r, out_d, out_z, out_k, out_h))
    # no row twice: not beside a row of the stage, and of new ones beside each other the deepest
    idx = np.flatnonzero(fp.distance_to(t, np.sort(res)) >= near)
    final = []
    for j in idx[np.argsort(t[idx], kind="stable")]:
        if final and t[j] - t[final[-1]] < near:
            if z[j] > z[final[-1]]:
                final[-1] = j
            continue
        final.append(j)
    final = np.array(final, np.int64)
    t, v, r, d, z, k, h = t[final], v[final], r[final], d[final], z[final], k[final], h[final]
    by = {ln["unit"]: ln for ln in lines}
    for uu, hh in zip(clu[r], h):
        by[int(uu)][("named", "other", "unnamed")[int(hh) if hh >= 0 else 2]] += 1
    return t, v, r, d, z, k, h, empty, lines


def add_children(clu, clc, clusters, kinds):
    """As fiber_pursue.add_children, with a child per (cluster, kind) of the added rows: the spikes named for a unit
    and those another test found for it are two children."""
    clc, clp = fp.fas.hierarchy(clu, clu, clc)
    nxt = max(int(clc.max()), len(clp)) + 1
    keys = sorted({(int(c), int(k)) for c, k in zip(clusters, kinds)})
    atom = {key: nxt + i for i, key in enumerate(keys)}
    clp = np.concatenate([clp, np.zeros(nxt - 1 - len(clp), np.int64), np.array([c for c, _ in keys], np.int64)])
    return clc, np.array([atom[(int(c), int(k))] for c, k in zip(clusters, kinds)], np.int64), clp


def write_report(path, lines, a, named, n_rows):
    with nio.atomic_write(path, "w") as fh:
        fh.write(f"# fiber-partner-rows: of {named:,} partners the .eap names, those {a.gap} samples or more from their row; a partner "
                 f"passes above the unit's limit (the {a.null_q:g} quantile of its clean spikes, at least {a.min_depth:g} noise SD); "
                 f"{n_rows:,} became rows\n")
        fh.write("unit\tspikes\tpartners_far\tlimit_sd\tnot_there\tpassed\trows_named_unit\trows_other_unit\trows_no_unit\tnote\n")
        for ln in lines:
            lim = "" if not np.isfinite(ln["limit"]) else f"{ln['limit']:.2f}"
            fh.write(f"{ln['unit']}\t{ln['spikes']}\t{ln['far']}\t{lim}\t{ln['empty']}\t{ln['passed']}\t{ln['named']}\t{ln['other']}\t{ln['unnamed']}\t{ln.get('why', '')}\n")
    return path


def membership(clu, pairs, single, new_rows, new_unit, src_unit, back):
    """(own, manifest) for fiber_decollide.write_eap_membership: the old rows as the input .eap has them (pairs,
    single: rows of the output stage), each new row its unit at 0 and its row's unit at `back` samples."""
    manifest, alone = [], []
    for r, cells in pairs.items():
        me = [c for c in cells if c[0] == int(clu[r])][:1] or cells[:1]
        rest = [c for c in cells if c[0] != me[0][0]]
        manifest += [dict(source_idx=int(r), k1=int(me[0][0]), tau1=int(me[0][1]), k2=int(p), tau2=int(d)) for p, d in rest]
        if not rest:
            alone.append((int(r), int(me[0][0])))
    for r, v, u, d in zip(new_rows, new_unit, src_unit, back):
        if -128 < int(d) < 128:
            manifest.append(dict(source_idx=int(r), k1=int(v), tau1=0, k2=int(u), tau2=int(d)))
    rows = np.r_[single[0], [r for r, _ in alone]].astype(np.int64)
    units = np.r_[single[1], [u for _, u in alone]].astype(np.int64)
    return (rows, units), manifest


def pass_eap(base, elec, tag, out, new_clu, pos, units):
    """The .eap of an added-rows stage <out> made from <tag>, whose rows are all among <out>'s: each row of <tag> keeps
    what its .eap says, each added row (`pos` among <out>'s, of `units`) names its unit at 0.  None when <tag> has no
    .eap of that many rows."""
    n_in = len(new_clu) - len(pos)
    taken, pairs, single = fco.known_cells(base, elec, tag, n_in)
    if not pairs and not len(single[0]):
        return None
    is_add = np.zeros(len(new_clu), bool)
    is_add[pos] = True
    place = np.flatnonzero(~is_add)
    pairs = {int(place[r]): c for r, c in pairs.items()}
    own, manifest = membership(new_clu, pairs, (np.r_[place[single[0]], pos], np.r_[single[1], units], None), [], [], [], [])
    return fdc.write_eap_membership(base, elec, parent_tag=out, n_spikes=len(new_clu), manifest=manifest, own=own, fresh=True)


def build_parser(gcfg=None):
    ap = argparse.ArgumentParser(
        prog=PROG, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Make rows of the collision rows' second spikes that stand apart from their row: each cut from the "
                    "recording at its own peak, tested against the unit's clean spikes, and given to the unit the .eap "
                    "names when it looks like it, else to one cluster of spikes no unit explains.  Writes an added-rows "
                    "stage the stages after it read.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", required=True, help="the sort: <base>.clu.<method>.<g>.<stage> (may itself hold added rows)")
    ap.add_argument("--eap-stage", default="", dest="eap_stage",
                    help="the stage whose .eap names the partners ('' = --clu-stage; a stage of the group's own rows otherwise)")
    ap.add_argument("--out-tag", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_rows)")
    ap.add_argument("--signal", default="", help="continuous filtered int16 file the spikes were cut from ('' = <base>.fil)")
    ap.add_argument("--signal-missing", default="error", choices=("error", "skip"),
                    help="without the signal: stop, or pass the input stage on unchanged")
    ap.add_argument("--gap", type=int, default=8, help="least samples between a partner and its row's peak for it to become a row")
    ap.add_argument("--align", type=int, default=2, help="samples either side of the named offset the partner's peak is looked for")
    ap.add_argument("--near", type=int, default=6, help="a new spike within this many samples of a row, or of another, is left out")
    ap.add_argument("--null-q", type=float, default=0.99, dest="null_q",
                    help="a partner must be deeper than this quantile of the same measure on the unit's clean spikes")
    ap.add_argument("--min-depth", type=float, default=3.0, dest="min_depth", help="... and than this many noise SD")
    ap.add_argument("--min-null", type=int, default=50, dest="min_null", help="fewest clean spikes of a unit for its limit")
    ap.add_argument("--min-corr", type=float, default=0.6, dest="min_corr", help="least correlation with the named unit to go to it")
    ap.add_argument("--min-scale", type=float, default=0.5, dest="min_scale", help="... at this share of its size or more")
    ap.add_argument("--max-scale", type=float, default=1.6, dest="max_scale", help="... and at most this")
    ap.add_argument("--any-unit", type=int, default=1, dest="any_unit",
                    help="1 = a spike that is not the named unit's is tested against every other unit and goes to the one that fits")
    ap.add_argument("--any-margin", type=float, default=0.05, dest="any_margin",
                    help="... when its correlation beats the next unit's by this much")
    ap.add_argument("--local-n", type=int, default=300, dest="local_n", help="spikes per local median of a unit")
    ap.add_argument("--bucket-s", type=float, default=300.0, dest="bucket_s", help="time block of the medians, s")
    ap.add_argument("--skip", default="0,1", help="clusters that are no units (noise)")
    ap.add_argument("--drop-empty", type=int, default=1, dest="drop_empty",
                    help="1 = a partner that was tested and is not there is no longer named in the stage's .eap")
    ap.add_argument("--spkc", type=int, default=1, help="1 = write the stage's .spkc (fiber-spkc)")
    ap.add_argument("--seed", type=int, default=0)
    gcfg = cfgmod.load_global_config() if gcfg is None else gcfg
    for name, (dest, typ) in _KNOBS.items():
        act = next(x for x in ap._actions if x.dest == dest)
        act.default = cfgmod.knob_value(name, typ, act.default, gcfg, choices=act.choices) \
            if act.choices and typ is str else cfgmod.knob_value(name, typ, act.default, gcfg)
    cfgmod.check_choice_defaults(ap)
    return ap


def _copy_stage(base, elec, m, tag, out, log):
    """The input stage under the output's name: nothing was added."""
    import shutil
    for typ in ("clu", "clc", "clp"):
        p = nio.session_path(base, typ, elec, variant=m, tag=tag)
        if os.path.exists(p):
            shutil.copyfile(p, nio.session_path(base, typ, elec, variant=m, tag=out))
    srw.carry(base, elec, tag, out)
    for typ in ("eap",):
        p = nio.session_path(base, typ, elec, variant="", tag=tag)
        if os.path.exists(p):
            shutil.copyfile(p, nio.session_path(base, typ, elec, variant="", tag=out))
    log(f"[partner-rows] .{out} is .{tag} as it was")


def main(argv=None):
    ap = build_parser()
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:                                  # pragma: no cover
        import stages as _stages
    _stages.add_io_aliases(ap, PROG)
    a = ap.parse_args(argv)
    log = lambda s: print(s, file=sys.stderr, flush=True)       # noqa: E731
    bad = [s for ok, s in ((a.gap >= 1 and a.align >= 0 and a.near >= 1, "--gap and --near 1 or more, --align 0 or more"),
                           (a.align < a.gap, "--align below --gap"), (0.5 < a.null_q < 1, "--null-q between 0.5 and 1"),
                           (a.min_depth >= 0 and a.min_null >= 10, "--min-depth 0 or more, --min-null 10 or more"),
                           (0 < a.min_corr < 1 and 0 < a.min_scale < a.max_scale, "--min-corr between 0 and 1, --min-scale below --max-scale"),
                           (a.local_n >= 10 and a.bucket_s > 0, "--local-n 10 or more, --bucket-s above 0"),
                           (a.spkc in (0, 1) and a.drop_empty in (0, 1) and a.any_unit in (0, 1), "--spkc, --drop-empty and --any-unit 0 or 1"),
                           (0 <= a.any_margin < 1, "--any-margin between 0 and 1")) if not ok]
    if bad:
        raise SystemExit(f"{PROG}: " + "; ".join(bad))
    m, tag = a.clu_method, a.clu_stage
    out = a.out_tag or f"{tag}_rows"
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    cfg = sy.resolve_session_params(a.base, a.elec, require=("channels", "ntotal", "nsamp", "peak", "sr"), verbose=False)
    base, nsamp, nchan, sr = cfg["base"], int(cfg["nsamp"]), int(cfg["nchan"]), float(cfg["sr"])
    cp = nio.session_path(base, "clu", a.elec, variant=m, tag=tag)
    if not os.path.exists(cp):
        raise SystemExit(f"{PROG}: no {cp}")
    path = a.signal or f"{base}.fil"
    if not os.path.exists(path):
        msg = f"no {path}: the new rows are cut from the continuous signal the spikes were cut from"
        if a.signal_missing == "skip":
            log(f"[partner-rows] {msg} (--signal-missing skip)")
            _copy_stage(base, a.elec, m, tag, out, log)
            return 0
        raise SystemExit(f"{PROG}: {msg}")
    clu = np.asarray(nio.read_clu_file(cp)[1], np.int64)
    rr = nio.resolve_any(base, "res", a.elec, preferred=m)
    if rr is None or not getattr(rr, "found", False):
        raise SystemExit(f"{PROG}: no .res for group {a.elec}")
    res_g = np.asarray(nio.read_res_file(rr.path), np.int64)
    rs = nio.resolve_input(base, "spk", a.elec, nio.prefer_standard())
    if not rs.found:
        raise SystemExit(f"{PROG}: no raw .spk for group {a.elec}")
    res = srw.times(res_g, rr.path, base, a.elec, tag)
    spk = srw.waves(nio.open_spk_file(rs.path, nsamp, nchan), rs.path, tag)
    if not len(spk) == len(clu) == len(res):
        raise SystemExit(f"{PROG}: .res {len(res):,}, .clu {len(clu):,}, .spk {len(spk):,} rows: not one sort")
    ix = srw.index(base, a.elec, tag)
    of_group = srw.group_rows(len(res_g), ix[1]) if ix else np.arange(len(res_g))      # the group's row of each stage row
    # the partners: from --eap-stage (the group's rows) or the stage itself
    etag = a.eap_stage or tag
    n_eap = len(clu) if etag == tag else len(res_g)
    if etag != tag and srw.index(base, a.elec, etag):
        raise SystemExit(f"{PROG}: --eap-stage .{etag} holds added rows: name a stage of the group's own rows, or leave it out")
    _, pairs, single = fco.known_cells(base, a.elec, etag, n_eap)
    if etag != tag:                                                    # the group's rows -> the stage's
        to_stage = np.flatnonzero(of_group >= 0)
        pairs = {int(to_stage[r]): c for r, c in pairs.items()}
        single = (to_stage[single[0]], single[1], single[2])
    taken = np.zeros(len(clu), bool)
    taken[list(pairs)] = True
    R, V, D, Lg, named = partners(pairs, clu, a.gap)
    log(f"[partner-rows] {os.path.basename(cp)}: {len(clu):,} spikes; .{etag}'s .eap names {named:,} partners in {len(pairs):,} rows, "
        f"{len(R):,} of them {a.gap} samples or more from their row")
    sig = nio.open_signal(path, cfg["ntotal"])
    index = fr.timestamp_index(cfg["peak"])
    wi = fr.window_index(sig, cfg, a.elec, res_g, nsamp, nchan, base, tokens=("standard",))
    if wi is None:
        log(f"[partner-rows] WARNING: the group's .spk.standard was not cut from {os.path.basename(path)} (or not located in it): "
            "the new rows' waveforms come from another signal than the others'")
    else:
        index = wi.index
    skip = tuple(int(x) for x in str(a.skip).replace(",", " ").split())
    t, v, r, d, z, kx, how, empty, lines = find(res, clu, spk, sig, cfg, a.elec, index, taken, R, V, D, sr=sr, gap=a.gap, align=a.align,
                                near=a.near, null_q=a.null_q, min_depth=a.min_depth, min_null=a.min_null, min_corr=a.min_corr,
                                min_scale=a.min_scale, max_scale=a.max_scale, any_unit=bool(a.any_unit), any_margin=a.any_margin,
                                local_n=a.local_n, bucket_s=a.bucket_s, skip=skip,
                                seed=a.seed, log=log)
    real = clu[(clu > 1) & ~np.asarray(fch.is_reserved(clu), bool)]
    no_unit = (int(real.max()) if len(real) else 1) + 1                 # the cluster of second spikes no unit explains
    c_new = np.where(v >= 0, v, no_unit)
    # what the test says goes into the record: a partner that is not there is no longer named (--drop-empty), and one
    # that became a row is named by the cluster and the offset of that row
    gone = set()
    if a.drop_empty:
        for j in empty:
            gone.add((int(R[j]), int(V[j]), int(Lg[j])))
    renamed = {(int(R[j]), int(V[j]), int(Lg[j])): (int(c), int(Lg[j] - D[j] + dd)) for j, c, dd in zip(kx, c_new, d)}
    alone_r, alone_u, alone_l = [], [], []
    for row in {x[0] for x in gone} | {x[0] for x in renamed}:
        cells = [renamed.get((row, c[0], c[1]), c) for c in pairs[row] if (row, c[0], c[1]) not in gone]
        if len(cells) >= 2:
            pairs[row] = cells
        else:                                                          # its unit alone: a clean row again
            del pairs[row]
            if cells:
                alone_r.append(row); alone_u.append(cells[0][0]); alone_l.append(cells[0][1])
    single = (np.r_[single[0], np.array(alone_r, np.int64)], np.r_[single[1], np.array(alone_u, np.int64)],
              np.r_[single[2], np.array(alone_l, np.int64)])
    # the stage: the group's rows, what the input stage added, and the new rows -- all the added ones by time
    old_added = np.flatnonzero(of_group < 0)
    add_t = np.r_[res[old_added], t]
    order = np.argsort(add_t, kind="stable")
    pc, pp = (nio.session_path(base, x, a.elec, variant=m, tag=tag) for x in ("clc", "clp"))
    old_clc = np.asarray(nio.read_clu_file(pc)[1], np.int64) if os.path.exists(pc) and os.path.exists(pp) else None
    if old_clc is not None and len(old_clc) != len(clu):
        old_clc = None
    clc, atoms, clp = add_children(clu, old_clc, c_new, how)
    srw.clear_stage(base, a.elec, out)
    grp = of_group >= 0
    add_clu, add_clc = np.r_[clu[old_added], c_new][order], np.r_[clc[old_added], atoms][order]
    new_clu, new_clc = clu[grp], clc[grp]
    pos = np.zeros(0, np.int64)
    if len(add_t):
        ts = add_t[order]
        pos = srw.places_among(res_g, ts)
        done, left = fp.write_deltas(base, a.elec, out, ts, sig, cfg, index, log)
        srw.write_addrows(srw.addrows_path(base, a.elec, out), len(res_g), pos)
        new_clu, new_clc = srw.interleave(clu[grp], add_clu, pos), srw.interleave(clc[grp], add_clc, pos)
        log(f"[partner-rows] added rows for {', '.join(done)}")
        if left:
            log(f"[partner-rows] no added rows for {', '.join(left)} (the .fil or the space's basis cannot give them): Klusters "
                "cannot show those spaces in this stage")
    nio.write_clu_file(nio.session_path(base, "clc", a.elec, variant=m, tag=out), new_clc)
    nio.write_clu_file(nio.session_path(base, "clp", a.elec, variant=m, tag=out), clp)
    wrote = nio.write_clu(base, a.elec, new_clu, variant=m, tag=out)
    # the .eap of the stage: every row of the input at its new place, the new rows with their row's unit as partner
    n_out = len(new_clu)
    is_add = np.zeros(n_out, bool)
    is_add[pos] = True
    place = np.empty(len(clu) + len(t), np.int64)                      # input row / new spike -> output row
    place[np.flatnonzero(grp)] = np.flatnonzero(~is_add)
    place[np.r_[old_added, len(clu) + np.arange(len(t))][order]] = pos
    pairs_o = {int(place[k]): c for k, c in pairs.items()}
    single_o = (place[single[0]], single[1], single[2])
    own, manifest = membership(new_clu, pairs_o, single_o, place[len(clu) + np.arange(len(t))], c_new, clu[r], -d)
    em = fdc.write_eap_membership(base, a.elec, parent_tag=out, n_spikes=n_out, manifest=manifest, own=own, fresh=True)
    if em:
        log(f"[partner-rows] wrote {os.path.basename(em['eap'])} ({em['cells']:,} cells)")
        if a.spkc:
            try:
                from . import fiber_unmix as fum
            except ImportError:                           # pragma: no cover
                import fiber_unmix as fum
            fum._write_spkc(base, a.elec, new_clu, out, m, nsamp, nchan, lambda s: log(s.replace("[unmix]", "[partner-rows]", 1)))
    rep = write_report(nio.session_path(base, "partner_rows", a.elec, variant=m, tag=out) + ".tsv", lines, a, named, len(t))
    log(f"[partner-rows] {len(empty):,} partners are not there" + (" and are no longer named" if a.drop_empty else " (still named: --drop-empty 0)"))
    log(f"[partner-rows] {len(t):,} second spikes became rows (+{len(t) / max(1, len(clu)):.1%}): {int((how == 0).sum()):,} to the unit "
        f"named, {int((how == 1).sum()):,} to another unit whose shape fits, {int((how < 0).sum()):,} to cluster {no_unit} (no unit "
        f"explains them); wrote {os.path.basename(wrote)} "
        f"(+ .clc/.clp, per unit a child of the spikes named for it and one of those found for it) and {os.path.basename(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
