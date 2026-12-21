#!/usr/bin/env python3
"""fiber-overlap-merge -- merge the clusters of a sort that fiber-cluster's band and chunk overlaps kept together (0.158.0).

fiber-cluster sorts overlapping energy bands from the top down.  A spike in the overlap of two bands is
sorted twice: the band above gives it its label, the band below sorts it again with the band's other
spikes -- and that label is thrown away, the higher band's standing.  When a cluster of the band below
holds spikes that are now in two clusters A and B of the final sort, the band below saw A and B as one
cell.  With --overlap-record 1, fiber-cluster keeps each such cluster of a band below (its spikes, and
which of them the band above had labeled) in <base>.cluster_overlap.<method>.<g>.<stage>.npz; the stages
after it (fiber-autoclean, fiber-sparse, fiber-lowmix) relabel spikes but keep the rows, so the record
still applies to their output.

TIME CHUNKS (0.160.0).  With --chunk-min, fiber-cluster sorts each chunk alone and leaves every chunk its
own clusters; the spikes two neighbouring chunks share are sorted in both, and each takes the label of the
chunk whose half of the overlap holds it.  The record then also holds each chunk's cluster with spikes in
such an overlap: its spikes there lie in its own final cluster on its half, and in the neighbour's on the
other half, so the same votes link a cell's pieces from one chunk to the next.  This stage is where
the chunks are joined.

VOTES.  For each recorded cluster, its spikes are counted per cluster of the sort read here (noise 0 and
1 and the reserved chunk clusters left out).  Two clusters A and B it holds at least --min-pair spikes
each, the smaller at least --min-share of the two, get min(count A, count B) votes from it.  A pair is
a candidate when its votes reach --min-votes and --min-frac of the smaller cluster's spikes.

GATES.  Candidates are merged best supported first, each into the group the earlier merges made, while
  * PLACE (fiber-morpho-localize's positions of the sort read here, <base>.fk-cpos.<method>.<g>.<in>):
    the two clusters of the candidate lie within --max-um (depth, lateral and in-plane offset; a fit above
    --max-rmse is not a place).  The pair, not the groups: a cell joined over many chunks drifts.  A cluster
    with no place passes (--unplaced allow) or stops the merge (--unplaced veto).  With no positions file
    the gate is off (--positions-missing skip).
  * SHAPE: the windowed cosine (Klusters' Hamming window, +- --window-ms, best shift within --shift) of
    the two clusters' median waveforms on the raw .spk is at least --cos;
  * REFRACTORY: the cross-correlogram of the two groups is not a powered one without a dip
    (fiber_ccg.refractory_gate at --refrac-ms, --refrac-thr, --refrac-min-exp): two cells that fire at the
    same time are not joined however the chain of pairs runs.
Each group takes the smallest id of its members; the .clc is kept (whole clusters merge, so the atoms stay
nested) and the .clp rebuilt.  Report: <base>.overlap_merge.<method>.<g>.<out>.tsv, a row per candidate
with its votes, distance, cosine, refractory verdict and what was done.

--remove-overlap 1 deletes the record once the output is written: the cluster-morpho profile keeps it as
a temporary file from fiber-cluster to here.  Without the record (--overlap-missing skip) the stage
copies its input to its output, so a plan goes on.  Not FK_CHUNKS-aware (those are reserved-cluster chunk
runs, another thing): fiber-pipeline refuses it while FK_CHUNKS is set.
"""
import argparse
import os
import shutil
import sys

import numpy as np

try:
    from . import config as cfgmod
    from . import fiber_autosort as fas
    from . import fiber_ccg as fcg
    from . import fiber_chunks as fch
    from . import fiber_cluster as fcl
    from . import fiber_lib as fl
    from . import morpho_clu as mcl
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:                                       # pragma: no cover
    import config as cfgmod
    import fiber_autosort as fas
    import fiber_ccg as fcg
    import fiber_chunks as fch
    import fiber_cluster as fcl
    import fiber_lib as fl
    import morpho_clu as mcl
    import neuro_io as nio
    import session_yaml as sy

PROG = "fiber-overlap-merge"
# FK_* knobs (CLI > env > $FK_CONFIG > default).
_KNOBS = {
    "FK_OVERLAP_FROM": ("overlap_from", str), "FK_OVERLAP_MIN_PAIR": ("min_pair", int),
    "FK_OVERLAP_MIN_SHARE": ("min_share", float), "FK_OVERLAP_MIN_VOTES": ("min_votes", int),
    "FK_OVERLAP_MIN_FRAC": ("min_frac", float), "FK_OVERLAP_MAX_UM": ("max_um", float),
    "FK_OVERLAP_MAX_RMSE": ("max_rmse", float), "FK_OVERLAP_UNPLACED": ("unplaced", str),
    "FK_OVERLAP_POSITIONS": ("positions", str), "FK_OVERLAP_POSITIONS_MISSING": ("positions_missing", str),
    "FK_OVERLAP_COS": ("cos", float), "FK_OVERLAP_REFRAC_MS": ("refrac_ms", float),
    "FK_OVERLAP_REFRAC_THR": ("refrac_thr", float), "FK_OVERLAP_REFRAC_MIN_EXP": ("refrac_min_exp", float),
    "FK_OVERLAP_REMOVE": ("remove_overlap", int), "FK_OVERLAP_MISSING": ("overlap_missing", str),
}


def _skip_labels(labels):
    labels = np.asarray(labels, np.int64)
    return (labels <= 1) | fch.is_reserved(labels)


def votes(clu, groups, min_pair=5, min_share=0.1, kinds=None):
    """{(a, b): [votes, clusters that voted, votes of chunk overlaps]} for a < b from the recorded clusters
    (`groups`, arrays of rows of the .res; `kinds` 1 for a chunk overlap's).  See the module docstring."""
    clu = np.asarray(clu, np.int64)
    kinds = np.zeros(len(groups), np.int64) if kinds is None else np.asarray(kinds, np.int64)
    out = {}
    for rows, kind in zip(groups, kinds):
        lab = clu[np.asarray(rows, np.int64)]
        lab = lab[~_skip_labels(lab)]
        if lab.size == 0:
            continue
        ids, cnt = np.unique(lab, return_counts=True)
        keep = cnt >= min_pair
        ids, cnt = ids[keep], cnt[keep]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                lo, hi = sorted((int(cnt[i]), int(cnt[j])))
                if lo < min_share * (lo + hi):
                    continue
                v = out.setdefault((int(ids[i]), int(ids[j])), [0, 0, 0])
                v[0] += lo
                v[1] += 1
                if kind == 1:
                    v[2] += lo
    return out


def candidates(clu, vote, min_votes=20, min_frac=0.05):
    """The voted pairs that pass --min-votes and --min-frac, best supported first: (a, b, votes, voters,
    frac of the smaller cluster)."""
    ids, cnt = np.unique(np.asarray(clu, np.int64), return_counts=True)
    size = dict(zip(ids.tolist(), cnt.tolist()))
    out = []
    for (a, b), vv in vote.items():
        v, k = vv[0], vv[1]
        frac = v / max(1, min(size.get(a, 0), size.get(b, 0)))
        if v >= min_votes and frac >= min_frac:
            out.append((a, b, int(v), int(k), float(frac)))
    out.sort(key=lambda r: (-r[2], -r[4], r[0], r[1]))
    return out


def places(cpos_rows, max_rmse=0.06):
    """{cluster: (depth, lateral, x)} from fiber-morpho-localize's whole-cluster rows (atom -1) whose fit
    is at most max_rmse."""
    out = {}
    for r in cpos_rows:
        if r["atom"] == -1 and r["rmse"] <= max_rmse:
            out[int(r["cluster"])] = np.array([r["depth"], r["lateral"], r["x"]], float)
    return out


def place_gate(a, b, pos, max_um, unplaced="allow"):
    """(ok, distance in um or nan) of the two clusters of a candidate: within max_um; a cluster with no place
    passes (unplaced allow) or fails (unplaced veto).  pos None = gate off.  The pair, not the groups the
    earlier merges made: a cell linked across time chunks drifts, and its first and last pieces may sit
    further apart than max_um."""
    if pos is None:
        return True, float("nan")
    if a not in pos or b not in pos:
        return unplaced != "veto", float("nan")
    d = float(np.linalg.norm(pos[a] - pos[b]))
    return d <= max_um, d


def merge(clu, cands, W, res, sr, peak, *, pos=None, max_um=15.0, unplaced="allow", cos=0.95, window_ms=0.3,
          shift=6, refrac_ms=2.0, refrac_thr=0.3, refrac_min_exp=5.0, seed=0, cap=800, log=None):
    """Merge the candidates, best first, through the gates (module docstring).  Returns (groups [sorted member
    lists, every cluster of the sort], rows [one dict per candidate: what the gates said and what was done])."""
    log = log or (lambda m: None)
    clu = np.asarray(clu, np.int64)
    res = np.asarray(res, np.int64)
    rng = np.random.default_rng(seed)
    wx = (int(peak), max(1, int(round(float(window_ms) * float(sr) / 1000.0))), int(shift))
    refrac = fcg.refrac_samples(refrac_ms, sr)
    dur = float(res.max() - res.min()) if len(res) > 1 else 1.0
    ids = [int(c) for c in np.unique(clu)]
    rows_of = {c: np.flatnonzero(clu == c) for c in ids}
    root = {c: c for c in ids}
    members = {c: [c] for c in ids}
    tmpl = {}

    def find(c):
        while root[c] != c:
            root[c] = root[root[c]]
            c = root[c]
        return c

    def group_rows(r):
        return np.sort(np.concatenate([rows_of[m] for m in members[r]]))

    def ctemplate(c):
        if c not in tmpl:
            tmpl[c] = fcl.template(W, rows_of[c], rng, cap)
        return tmpl[c]

    out = []
    for a, b, v, k, frac in cands:
        row = dict(a=a, b=b, votes=v, voters=k, frac=round(frac, 4), dist_um=float("nan"), cos=float("nan"),
                   refrac="", refrac_ratio=float("nan"), result="")
        ra, rb = find(a), find(b)
        if ra == rb:
            row["result"] = "same group"
            out.append(row)
            continue
        ok, d = place_gate(a, b, pos, max_um, unplaced)
        row["dist_um"] = round(d, 1) if d == d else d
        if not ok:
            row["result"] = "place"
            out.append(row)
            continue
        c = float(fl.wcos_row(ctemplate(a), ctemplate(b)[None], *wx)[0])
        row["cos"] = round(c, 4)
        if c < cos:
            row["result"] = "shape"
            out.append(row)
            continue
        g = fcg.refractory_gate(res[group_rows(ra)], res[group_rows(rb)], dur, refrac, thr=refrac_thr,
                                min_exp=refrac_min_exp)
        row["refrac"], row["refrac_ratio"] = g["verdict"], round(float(g["ratio"]), 3) if g["ratio"] == g["ratio"] else g["ratio"]
        if g["verdict"] == "veto":
            row["result"] = "refractory"
            out.append(row)
            continue
        keep, gone = (ra, rb) if ra < rb else (rb, ra)
        root[gone] = keep
        members[keep] = sorted(members[keep] + members.pop(gone))
        row["result"] = f"merged into {keep}"
        out.append(row)
    groups = sorted(members[r] for r in members if find(r) == r)
    return groups, out


def write_report(path, rows, clu, stage_from):
    ids, cnt = np.unique(np.asarray(clu, np.int64), return_counts=True)
    n = dict(zip(ids.tolist(), cnt.tolist()))
    with nio.atomic_write(path, "w") as fh:
        fh.write(f"# fiber-overlap-merge: the pairs fiber-cluster's lower bands kept together (record of .{stage_from}), "
                 "best supported first, and what the gates said\n")
        fh.write("a\tb\tspikes_a\tspikes_b\tvotes\tchunk_votes\tvoters\tfrac\tdist_um\tcos\trefrac\trefrac_ratio\tresult\n")
        for r in rows:
            fh.write(f"{r['a']}\t{r['b']}\t{n.get(r['a'], 0)}\t{n.get(r['b'], 0)}\t{r['votes']}\t{r.get('chunk_votes', 0)}\t{r['voters']}\t"
                     f"{r['frac']:g}\t{r['dist_um']:g}\t{r['cos']:g}\t{r['refrac']}\t{r['refrac_ratio']:g}\t{r['result']}\n")
    return path


def build_parser(gcfg=None):
    ap = argparse.ArgumentParser(
        prog=PROG,
        description="Merge the clusters of a sort that fiber-cluster's lower bands kept together (its band-overlap "
                    "record, fiber-cluster --overlap-record 1), where they sit at one place, have one shape and no "
                    "refractory conflict.  Writes <clu-stage>_overlap (+ .clc/.clp) and a report.")
    ap.add_argument("base"); ap.add_argument("elec", type=int)
    ap.add_argument("--clu-method", default="stderiv", help="method the clu stems from")
    ap.add_argument("--clu-stage", default="fc_cluster_lowmix", help="the sort: <base>.clu.<method>.<g>.<stage>")
    ap.add_argument("--out-tag", default=None, dest="out_tag", help="output stage tag (default <clu-stage>_overlap)")
    ap.add_argument("--overlap-from", default="fc_cluster",
                    help="the fiber-cluster stage whose band-overlap record is read "
                         "(<base>.cluster_overlap.<method>.<g>.<stage>.npz), or a path")
    ap.add_argument("--overlap-missing", default="error", choices=("error", "skip"),
                    help="no record: stop, or copy the input to the output")
    ap.add_argument("--remove-overlap", type=int, default=0,
                    help="1 = delete the record once the output is written (a temporary file)")
    ap.add_argument("--min-pair", type=int, default=5, help="votes: spikes a recorded cluster holds in each of the two")
    ap.add_argument("--min-share", type=float, default=0.1, help="votes: smallest share of the smaller of the two")
    ap.add_argument("--min-votes", type=int, default=20, help="candidate: fewest votes over the recorded clusters")
    ap.add_argument("--min-frac", type=float, default=0.05, help="candidate: votes over the smaller cluster's spikes")
    ap.add_argument("--positions", default="",
                    help="fiber-morpho-localize's positions: a path, or the tag of the sort they were fitted on "
                         "(<base>.fk-cpos.<method>.<g>.<tag>); '' = the sort read here")
    ap.add_argument("--positions-missing", default="skip", choices=("error", "skip"),
                    help="no positions file: stop, or merge without the place gate")
    ap.add_argument("--max-um", type=float, default=15.0, help="place: largest distance of two members, um")
    ap.add_argument("--max-rmse", type=float, default=0.06, help="place: a fit above this rmse is not a place")
    ap.add_argument("--unplaced", default="allow", choices=("allow", "veto"), help="place: a member with no place")
    ap.add_argument("--cos", type=float, default=0.95, help="shape: smallest windowed cosine of the two medians")
    ap.add_argument("--window-ms", type=float, default=0.3, help="shape: half-width of the Hamming window, ms")
    ap.add_argument("--shift", type=int, default=6, help="shape: largest shift of the cosine, samples")
    ap.add_argument("--refrac-ms", type=float, default=2.0, help="refractory: period, ms")
    ap.add_argument("--refrac-thr", type=float, default=0.3, help="refractory: largest observed/expected ratio")
    ap.add_argument("--refrac-min-exp", type=float, default=5.0, help="refractory: fewest expected coincidences to judge")
    ap.add_argument("--seed", type=int, default=0)
    gcfg = cfgmod.load_global_config() if gcfg is None else gcfg
    for name, (dest, typ) in _KNOBS.items():
        act = next(x for x in ap._actions if x.dest == dest)
        act.default = cfgmod.knob_value(name, typ, act.default, gcfg, choices=act.choices) \
            if act.choices and typ is str else cfgmod.knob_value(name, typ, act.default, gcfg)
        act.help = f"{act.help} [{name}; default {act.default!r}]"
    cfgmod.check_choice_defaults(ap)
    return ap


def main(argv=None):
    ap = build_parser()
    try:                                                 # --in / --out / --method: one spelling on every stage
        from . import stages as _stages
    except ImportError:                                  # pragma: no cover
        import stages as _stages
    _stages.add_io_aliases(ap, PROG)
    a = ap.parse_args(argv)
    log = lambda m: print(m, file=sys.stderr, flush=True)       # noqa: E731
    bad = [m for ok, m in ((a.remove_overlap in (0, 1), "--remove-overlap 0 or 1"), (a.min_pair >= 1, "--min-pair >= 1"), (0 <= a.min_share <= 0.5, "0 <= --min-share <= 0.5"),
                           (a.min_votes >= 1, "--min-votes >= 1"), (a.min_frac >= 0, "--min-frac >= 0"),
                           (a.max_um > 0 and a.max_rmse > 0, "--max-um and --max-rmse above 0"),
                           (-1 <= a.cos <= 1, "-1 <= --cos <= 1"), (a.window_ms > 0 and a.shift >= 0,
                                                                     "--window-ms above 0, --shift >= 0"))
           if not ok]
    if bad:
        raise SystemExit(f"{PROG}: " + "; ".join(bad))
    m, tag = a.clu_method, a.clu_stage
    out = a.out_tag or (f"{tag}_overlap" if tag else "overlap")
    if out == tag:
        ap.error("--out-tag must differ from --clu-stage")
    cp = nio.session_path(a.base, "clu", a.elec, variant=m, tag=tag)
    if not os.path.exists(cp):
        raise SystemExit(f"{PROG}: no {cp}")
    clu = np.asarray(nio.read_clu_file(cp)[1], np.int64)
    trio = [nio.session_path(a.base, k, a.elec, variant=m, tag=t) for t in (tag, out) for k in ("clu", "clc", "clp")]
    op = a.overlap_from if (os.sep in a.overlap_from or a.overlap_from.endswith(".npz")) else \
        fcl.overlap_path(a.base, a.elec, m, a.overlap_from)
    if not os.path.exists(op):
        msg = f"no band-overlap record {os.path.basename(op)} (fiber-cluster --overlap-record 1 writes it)"
        if a.overlap_missing != "skip":
            raise SystemExit(f"{PROG}: {msg}; --overlap-missing skip copies the input")
        for src, dst in zip(trio[:3], trio[3:]):
            if os.path.exists(src):
                with open(src, "rb") as fi, nio.atomic_write(dst) as fo:
                    shutil.copyfileobj(fi, fo)
        log(f"[overlap] {msg}: .{tag} copied to .{out} (--overlap-missing skip)")
        return 0
    try:
        groups, _above, _band, _target, meta = fcl.read_overlap(op, n=len(clu))
        kinds = fcl.read_overlap_kinds(op)
    except ValueError as e:
        raise SystemExit(f"{PROG}: {e}") from None
    info = sy.load_session(a.base, a.elec)
    nsamp, nchan, sr, peak = int(info["nsamp"]), len(info["channels"]), info.get("sr"), info.get("peak")
    if not sr or peak is None:
        raise SystemExit(f"{PROG}: the session's yaml gives no sampling rate or peak sample")
    rs = nio.resolve_input(a.base, "spk", a.elec, nio.prefer_standard())
    if not rs.found:
        raise SystemExit(f"{PROG}: no raw .spk for group {a.elec} (the medians are taken on the raw waveforms)")
    W = nio.open_spk_file(rs.path, nsamp, nchan)
    rr = nio.resolve_any(a.base, "res", a.elec, preferred=m)
    if rr is None or not rr.found:
        raise SystemExit(f"{PROG}: no .res for group {a.elec}")
    res = np.fromfile(rr.path, dtype=np.int64)
    if not (len(W) == len(res) == len(clu)):
        raise SystemExit(f"{PROG}: .clu {len(clu):,}, {os.path.basename(rs.path)} {len(W):,} and .res {len(res):,} "
                         "rows: not one sort")
    pos = None
    pp = a.positions if (os.sep in a.positions) else \
        nio.session_path(a.base, "fk-cpos", a.elec, variant=m, tag=a.positions or tag)
    if os.path.exists(pp):
        try:
            pos = places(mcl.read_cpos(pp), a.max_rmse)
        except mcl.MorphoCluError as e:
            raise SystemExit(f"{PROG}: {e}") from None
        log(f"[overlap] places: {len(pos)} clusters of {os.path.basename(pp)} (rmse <= {a.max_rmse:g})")
    elif a.positions_missing == "skip":
        log(f"[overlap] no positions {os.path.basename(pp)}: merging without the place gate (--positions-missing skip)")
    else:
        raise SystemExit(f"{PROG}: no positions {pp} (fiber-morpho-localize writes it; --positions-missing skip "
                         "merges without)")
    vote = votes(clu, groups, a.min_pair, a.min_share, kinds)
    cands = candidates(clu, vote, a.min_votes, a.min_frac)
    nch = int((kinds == 1).sum())
    log(f"[overlap] {os.path.basename(cp)}: {len(clu):,} spikes; {len(groups) - nch:,} recorded clusters of the bands below"
        + (f" and {nch:,} of the time chunks ({len(meta.get('chunks', []))} chunks)" if nch else "")
        + f" (.{meta.get('stage', '?')}) vote for {len(vote):,} pairs, {len(cands)} candidates "
        f"(>= {a.min_votes} votes, >= {a.min_frac:g} of the smaller)")
    grp, rows = merge(clu, cands, W, res, float(sr), int(peak), pos=pos, max_um=a.max_um, unplaced=a.unplaced,
                      cos=a.cos, window_ms=a.window_ms, shift=a.shift, refrac_ms=a.refrac_ms,
                      refrac_thr=a.refrac_thr, refrac_min_exp=a.refrac_min_exp, seed=a.seed, log=log)
    why = {}
    for r in rows:
        k = "merged" if r["result"].startswith("merged") else r["result"]
        why[k] = why.get(k, 0) + 1
    multi = [g for g in grp if len(g) > 1]
    log(f"[overlap] {why.get('merged', 0)} merges: {len(multi)} groups of {sum(len(g) for g in multi)} clusters | "
        f"stopped by place {why.get('place', 0)}, shape {why.get('shape', 0)}, refractory {why.get('refractory', 0)}")
    new = fas.relabel(clu, grp)
    pc, ppth = trio[1], trio[2]
    old_clc = np.asarray(nio.read_clu_file(pc)[1], np.int64) if os.path.exists(pc) and os.path.exists(ppth) else None
    if old_clc is not None and len(old_clc) != len(clu):
        old_clc = None
    clc, clp = fas.hierarchy(clu, new, old_clc)
    path = nio.write_clu(a.base, a.elec, new, variant=m, tag=out)
    nio.write_clu_file(trio[4], clc)
    nio.write_clu_file(trio[5], clp)
    for r_ in rows:
        r_["chunk_votes"] = vote[(r_["a"], r_["b"])][2]
    rep = write_report(nio.session_path(a.base, "overlap_merge", a.elec, variant=m, tag=out) + ".tsv", rows, clu,
                       meta.get("stage", "?"))
    log(f"[overlap] wrote {os.path.basename(path)} (+ .clc/.clp: "
        f"{'the sort children kept' if old_clc is not None else 'a child per original cluster'}) and {os.path.basename(rep)}")
    if a.remove_overlap:
        os.remove(op)
        log(f"[overlap] removed the record {os.path.basename(op)} (--remove-overlap 1)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
