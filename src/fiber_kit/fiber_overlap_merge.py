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

TIME CHUNKS (0.160.0; joined as below since 0.165.0).  With --chunk-min, fiber-cluster sorts each chunk alone
and leaves every chunk its own clusters; the spikes two neighbouring chunks share are sorted in both, and each
takes the label of the chunk whose half of the overlap holds it.  The record then also holds each chunk's
cluster with spikes in such an overlap, so every cluster can be given back the spikes its chunk put in it,
and a cell's clusters in two neighbouring chunks hold the same ones.  This stage is where the chunks are joined.
With a record of several chunks (--chunks join) it does so in two steps, and asks neither the votes nor the
gates further down:
  1. INSIDE each chunk, the clusters of one cell: the most alike pair first (windowed cosine >= --join-cos), its
     median taken again after each join, unless the refractory gate refuses the two trains.
  2. FROM ONE CHUNK TO THE NEXT, one piece to one: mutual best by the spikes both hold (>= --link-shared of them,
     cosine >= --link-cos; the refractory gate is asked only of a pair sharing under --link-sure of the smaller), then
     what is left, mutual best by cosine >= --alone-cos where the refractory gate allows it, then a cell with nothing
     in one chunk, across it at >= --gap-cos.
One to one is what keeps two cells' chains apart: with every supported pair joined (--chunks votes, as before) one
wrong link joined two cells over the whole recording.  It asks for step 1 first, or the pieces a cell has in one
chunk would each start a chain.  The medians are the method's (stderiv) windows where the session has them
(--wave method): on the raw ones two neighbours look more alike.  No place gate: a position fitted to one chunk's
spikes scatters as far as the next cell (g6 0312: 15 um would refuse 196 right pairs of 636, and 25 wrong of 81).
With --join-band (0.189.0) every such join is asked for the band too (fiber_bands): a cosine is blind to size, and one piece
that holds two cells chains them over the recording.  A cell's burst spikes are smaller and leave its band; --bursts gives
them back by their timing, after step 1.
Measured on g6 0312 (18 chunks, 1,245 clusters, against the curator's sort): ARI 0.66 -> 0.76 without the three
interneurons that hold 94 % of the spikes, 0.90 -> 0.89 with them.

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
import heapq
import os
import shutil
import sys

import numpy as np

try:
    from . import config as cfgmod
    from . import fiber_autosort as fas
    from . import fiber_bands as fbn
    from . import fiber_ccg as fcg
    from . import fiber_chunks as fch
    from . import fiber_cluster as fcl
    from . import fiber_lib as fl
    from . import fiber_spread as fsp
    from . import morpho_clu as mcl
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:                                       # pragma: no cover
    import config as cfgmod
    import fiber_autosort as fas
    import fiber_bands as fbn
    import fiber_ccg as fcg
    import fiber_chunks as fch
    import fiber_cluster as fcl
    import fiber_lib as fl
    import fiber_spread as fsp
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
    "FK_OVERLAP_AMP_SPAN": ("amp_span", float), "FK_OVERLAP_SPREAD": ("spread", float),
    "FK_OVERLAP_SPREAD_RAW": ("spread_raw", float), "FK_OVERLAP_SPREAD_ALIGNED": ("spread_aligned", int),
    "FK_OVERLAP_BASELINE": ("baseline", int), "FK_OVERLAP_JOIN_BAND": ("join_band", float),
    "FK_OVERLAP_JOIN_GROW": ("join_grow", float),
    "FK_OVERLAP_BURSTS": ("bursts", float),
    "FK_OVERLAP_SPREAD_BEFORE": ("spread_before", int), "FK_OVERLAP_SPREAD_AFTER": ("spread_after", int),
    "FK_OVERLAP_CHUNKS": ("chunks", str), "FK_OVERLAP_WAVE": ("wave", str),
    "FK_OVERLAP_JOIN_COS": ("join_cos", float), "FK_OVERLAP_LINK_COS": ("link_cos", float),
    "FK_OVERLAP_LINK_SHARED": ("link_shared", int), "FK_OVERLAP_LINK_SURE": ("link_sure", float),
    "FK_OVERLAP_ALONE_COS": ("alone_cos", float), "FK_OVERLAP_GAP_COS": ("gap_cos", float),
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
          shift=6, refrac_ms=2.0, refrac_thr=0.3, refrac_min_exp=5.0, amp_span=0.0,
          seed=0, cap=800, log=None):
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
        if amp_span > 0 and not fl.span_ok(amp_span, *(fl.size_of(ctemplate(m)) for m in members[ra] + members[rb])):
            row["result"] = "size"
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


# ── the time chunks: join inside each, then link ─────────────────────────────────────────────────────
def chunk_views(clu, res, spans, groups, above, kinds):
    """({cluster: chunk}, {cluster: rows}) of a sort whose clusters are each a time chunk's own.  A cluster's
    rows are those it holds, and -- from the record -- the spikes of the overlaps that its chunk gave it and
    the neighbour's label stands for: the chunk's own view, in which two neighbouring clusters of one cell
    hold the SAME spikes.  A recorded cluster belongs to the cluster of the sort that holds most of its spikes on
    its chunk's side (the stages between may have cut it); one with none left there is dropped."""
    clu = np.asarray(clu, np.int64)
    res = np.asarray(res, np.int64)
    ends = np.array([s[3] for s in spans], np.int64)
    core = np.minimum(np.searchsorted(ends, res, side="right"), len(spans) - 1)
    skip = _skip_labels(clu)
    o = np.flatnonzero(~skip)
    o = o[np.argsort(clu[o], kind="stable")]
    ids, st = np.unique(clu[o], return_index=True)
    rows = {int(c): np.sort(r) for c, r in zip(ids, np.split(o, st[1:]))} if len(ids) else {}
    chunk = {c: int(np.bincount(core[r]).argmax()) for c, r in rows.items()}
    add = {}
    for g, there, kind in zip(groups, above, kinds):
        if kind != 1:
            continue
        g, there = np.asarray(g, np.int64), np.asarray(there, bool)
        mine = g[~there & ~skip[g]]                       # `above`: labeled by the neighbour
        if len(mine) and there.any():
            k = int(np.bincount(core[mine]).argmax())
            c, n = np.unique(clu[mine], return_counts=True)
            ok = np.array([chunk[int(x)] == k for x in c])
            if ok.any():
                add.setdefault(int(c[np.argmax(np.where(ok, n, 0))]), []).append(g[there])
    for c, extra in add.items():
        rows[c] = np.unique(np.concatenate([rows[c], *extra]))
    return chunk, rows


def _median(W, rows, seed, cap):
    return fcl.template(W, rows, np.random.default_rng([seed, len(rows), int(rows[0])]), cap)


def join_chunk(ids, rows, tmpl, W, res, dur, refrac, *, cos=0.97, wx=(14, 10, 6), thr=0.3, min_exp=5.0,
               amp_span=0.0, spread=0.0, spread_win=(fsp.BEFORE, fsp.AFTER), spread_raw=0.0, raw=None,
               spread_aligned=False, seed=0, cap=800, chunk=0, baseline=None, join_band=0.0, join_grow=0.0):
    """The clusters of ONE chunk that are one cell: the most alike pair first, at a windowed cosine of at least
    `cos`, unless the sizes of the joined cluster's members would differ by more than the factor `amp_span` (0 = any), their
    spikes together are wider than `spread` times either side's own (fiber_spread; 0 = any) -- or than `spread_raw` times in
    the windows `raw`, every spike realigned first with `spread_aligned` --, or the refractory gate
    refuses the two trains, or their medians lie further apart than `join_band` bands in the windows `raw` (fiber_bands;
    the mean over the clusters of each side; 0 = any); the joined cluster's median is taken again before it is
    compared again.  Returns ([{chunk, members, rows, T}], report rows)."""
    G = {i: dict(chunk=chunk, members=[c], rows=rows[c], T=tmpl[c], span=fl.size_of(tmpl[c]),
                 shapes=[fbn.shape_of(raw, rows[c], wx[0], seed=seed, grow=join_grow)] if join_band > 0 else []) for i, c in enumerate(ids)}
    ver = dict.fromkeys(G, 0)
    heap, out = [], []

    def offer(i, others):
        others = [j for j in others if j != i]
        if not others:
            return
        c = fl.wcos_row(G[i]["T"], np.array([G[j]["T"] for j in others]), *wx)
        for j, s in zip(others, c):
            if s >= cos:
                a, b = min(i, j), max(i, j)
                heapq.heappush(heap, (-float(s), a, b, ver[a], ver[b]))

    for i in list(G):
        offer(i, range(i + 1, len(ids)))
    while heap:
        s, i, j, vi, vj = heapq.heappop(heap)
        if i not in G or j not in G or ver[i] != vi or ver[j] != vj:
            continue
        if not fl.span_ok(amp_span, G[i]["span"], G[j]["span"]):
            out.append(dict(step="chunk", chunk=chunk, a=min(G[i]["members"]), b=min(G[j]["members"]), shared=0, share=0.0,
                            cos=-s, refrac="", refrac_ratio=float("nan"), result="size"))
            continue
        if fsp.too_wide(((W, spread), (raw, spread_raw)), G[i]["rows"], G[j]["rows"], wx[0], before=spread_win[0],
                        after=spread_win[1], aligned=spread_aligned, baseline=baseline):
            out.append(dict(step="chunk", chunk=chunk, a=min(G[i]["members"]), b=min(G[j]["members"]), shared=0, share=0.0,
                            cos=-s, refrac="", refrac_ratio=float("nan"), result="spread"))
            continue
        if fbn.out_of_band(join_band, G[i]["shapes"], G[j]["shapes"]):
            out.append(dict(step="chunk", chunk=chunk, a=min(G[i]["members"]), b=min(G[j]["members"]), shared=0, share=0.0,
                            cos=-s, refrac="", refrac_ratio=float("nan"), result="band"))
            continue
        g = fcg.refractory_gate(res[G[i]["rows"]], res[G[j]["rows"]], dur, refrac, thr=thr, min_exp=min_exp)
        out.append(dict(step="chunk", chunk=chunk, a=min(G[i]["members"]), b=min(G[j]["members"]), shared=0, share=0.0,
                        cos=-s, refrac=g["verdict"], refrac_ratio=g["ratio"],
                        result="refractory" if g["verdict"] == "veto" else "joined"))
        if g["verdict"] == "veto":
            continue
        gone = G.pop(j)
        G[i]["members"] = sorted(G[i]["members"] + gone["members"])
        G[i]["rows"] = np.sort(np.concatenate([G[i]["rows"], gone["rows"]]))
        G[i]["span"] = fl.size_span(G[i]["span"], gone["span"])
        G[i]["shapes"] = G[i]["shapes"] + gone["shapes"]
        G[i]["T"] = _median(W, G[i]["rows"], seed, cap)
        ver[i] += 1
        offer(i, list(G))
    return list(G.values()), out


def join_bursts(pieces, res, sr, *, share=0.35, band=1.5, refrac_ms=2.0, chunk=0):
    """The pieces of ONE chunk that are another's burst spikes go to it: smaller, out of its band by their size, and told by the
    timing -- at least `share` of them come 3-30 ms after one of its spikes, less what chance gives, twice as many after as
    before, hardly any inside the refractory period (fiber_bands.follows) -- where the two medians, the size free, lie within
    `band` bands.  The smallest piece first, each to the one it follows most; a piece that others went to stays where it is.
    The owner keeps its median, shapes and `core` (its rows without the bursts): the links between chunks are asked of
    those.  Returns (pieces, report rows)."""
    P = {i: dict(p, core=p["rows"]) for i, p in enumerate(pieces)}
    height = {i: float(np.linalg.norm(p["T"])) for i, p in P.items()}
    out, owns = [], set()
    for j in sorted(P, key=lambda i: height[i]):
        b, best = P[j], None
        if j in owns or not any(x is not None for x in b["shapes"]):
            continue
        for i, a in P.items():
            if i == j or a is None or height[i] < height[j]:
                continue
            ok, got = fbn.follows(res[a["core"]], res[b["rows"]], sr, share=share, refrac_ms=refrac_ms)
            if ok and (best is None or got > best[1]) and fbn.distance(a["shapes"], b["shapes"], free=True) <= band:
                best = i, got
        if best is None:
            continue
        i = best[0]
        out.append(dict(step="burst", chunk=chunk, a=min(P[i]["members"]), b=min(b["members"]), shared=0, share=best[1],
                        cos=float("nan"), refrac="", refrac_ratio=float("nan"), result="joined"))
        P[i].update(members=sorted(P[i]["members"] + b["members"]), rows=np.sort(np.concatenate([P[i]["rows"], b["rows"]])))
        owns.add(i)
        P[j] = None
    return [p for p in P.values() if p is not None], out


def _mutual(M):
    """[(i, j)] where M[i, j] > 0 is the largest of its row and of its column."""
    if not M.size:
        return []
    bi, bj = M.argmax(1), M.argmax(0)
    return [(i, int(bi[i])) for i in range(len(M)) if M[i, bi[i]] > 0 and bj[bi[i]] == i]


def link_chunks(pieces, spans, res, refrac, *, cos=0.85, min_shared=20, sure=0.1, cos_alone=0.97, gap_cos=0.97,
                wx=(14, 10, 6), thr=0.3, min_exp=5.0, amp_span=0.0, W=None, spread=0.0,
                spread_win=(fsp.BEFORE, fsp.AFTER), spread_raw=0.0, raw=None, spread_aligned=False,
                baseline=None, join_band=0.0, join_grow=0.0):
    """Link the pieces of neighbouring chunks (join_chunk's, every chunk's in one list), each to at most ONE before and
    one after it, so a chain never holds two pieces of a chunk:
      shared  mutual best by the spikes both hold (>= min_shared, cosine >= cos).  The refractory gate, on the
              overlap's spikes that they do not share, may refuse a pair that shares under `sure` of the smaller; above
              that it is not asked: a bursting cell, or a piece with a few foreign spikes, fails it (g6 0312: it refused
              45 right pairs and 8 wrong ones);
      alone   what is left, mutual best by cosine >= cos_alone, the gate asked (0 = off);
      gap     a piece that ends in chunk k and one that begins in k + 2, both with nothing in k + 1 -- or, after a
              silence of whole chunks, in the first chunk that has spikes again: mutual best at >= gap_cos (0 = off).
    No link joins two pieces whose medians differ in size by more than the factor `amp_span` (0 = any); it is asked of
    neighbours, not of the chain, whose cell may drift away from the shank over hours.
    Nor does one whose spikes in the shared minutes (windows W) are together wider than `spread` times either side's own
    (0 = any; pieces with too few spikes there pass), nor `spread_raw` times in the windows `raw` (join_chunk).
    Nor does one whose medians lie further apart than `join_band` bands in the windows `raw` (fiber_bands; 0 = any), each side's
    taken from its spikes in the shared minutes -- or, with under 25 there, the 300 nearest the other piece --, without the
    burst spikes joined to it (`core`).
    The checks come before the best is picked, so a refused best leaves the next one its chance.  Returns (chains
    [lists of piece numbers, in time], report rows)."""
    by = {}
    for i, p in enumerate(pieces):
        by.setdefault(p["chunk"], []).append(i)
    after, before, out = {}, {}, []

    def report(step, i, j, n, share, c, g):
        out.append(dict(step=step, chunk=pieces[i]["chunk"], a=min(pieces[i]["members"]), b=min(pieces[j]["members"]),
                        shared=n, share=share, cos=c, refrac=g["verdict"], refrac_ratio=g["ratio"], result=""))
        return out[-1]

    def take(step, i, j, row):
        after[i], before[j] = j, i
        row["result"] = "linked"

    def cosines(A, B):
        """The cosines, -1 where the sizes are too far apart."""
        C = fl.wcos_cross(np.array([pieces[i]["T"] for i in A]), np.array([pieces[j]["T"] for j in B]), *wx)
        if amp_span > 0:
            ok = [[fl.span_ok(amp_span, fl.size_of(pieces[i]["T"]), fl.size_of(pieces[j]["T"])) for j in B] for i in A]
            C = np.where(ok, C, -1.0)
        return C

    none = dict(verdict="", ratio=float("nan"))
    near = {}

    def shape(i, lo, hi, last):
        """Piece i's shape at its border with the other piece: the minutes lo..hi, or its last / first spikes."""
        if (i, last) not in near:
            r = pieces[i].get("core", pieces[i]["rows"])
            s = r[(res[r] >= lo) & (res[r] < hi)]
            if len(s) < fbn.MIN_N:
                r = r[np.argsort(res[r], kind="stable")]
                s = np.sort(r[-fbn.CAP:] if last else r[:fbn.CAP])
            near[i, last] = fbn.shape_of(raw, s, wx[0], grow=join_grow)
        return near[i, last]

    def apart(i, j, lo, hi):
        return join_band > 0 and fbn.out_of_band(join_band, [shape(i, lo, hi, True)], [shape(j, lo, hi, False)])

    for k in range(len(spans) - 1):
        A, B = by.get(k, []), by.get(k + 1, [])
        if not A or not B:
            continue
        lo, hi = spans[k + 1][0], spans[k][1]
        both = {i: (lambda r: r[(res[r] >= lo) & (res[r] < hi)])(pieces[i]["rows"]) for i in A + B}
        C = cosines(A, B)
        S, L, rep = np.zeros(C.shape), np.zeros(C.shape), {}
        floor = min(cos, cos_alone) if cos_alone > 0 else cos
        for x, y in zip(*np.nonzero(floor <= C)):
            ra, rb = both[A[x]], both[B[y]]
            n = len(np.intersect1d(ra, rb, assume_unique=True))
            share = n / max(1, min(len(ra), len(rb)))
            g = none
            if len(ra) and len(rb):                       # a shared spike is one spike, not a coincidence
                exp = fcg.expected_coincidences(len(ra), len(rb), hi - lo, refrac)
                obs = fcg.cross_coincidences(res[ra], res[rb], refrac) - n
                g = dict(ratio=obs / exp if exp > 0 else float("nan"),
                         verdict="abstain" if exp < min_exp else "veto" if obs > thr * exp else "allow")
            by_shared = n >= min_shared and C[x, y] >= cos
            alone = cos_alone > 0 and C[x, y] >= cos_alone
            if not (by_shared or alone):
                continue
            row = rep[x, y] = report("shared" if by_shared else "alone", A[x], B[y], n, share, float(C[x, y]), g)
            if g["verdict"] == "veto" and not (by_shared and share >= sure):
                row["result"] = "refractory"
                continue
            if fsp.too_wide(((W, spread), (raw, spread_raw)), ra, rb, wx[0], before=spread_win[0], after=spread_win[1],
                            aligned=spread_aligned, baseline=baseline):
                row["result"] = "spread"
                continue
            if apart(A[x], B[y], lo, hi):
                row["result"] = "band"
                continue
            if by_shared:
                S[x, y] = n
            if alone:
                L[x, y] = C[x, y]
        for x, y in _mutual(S):
            take("shared", A[x], B[y], rep[x, y])
        for x, i in enumerate(A):
            if i in after:
                L[x] = 0
        for y, j in enumerate(B):
            if j in before:
                L[:, y] = 0
        for x, y in _mutual(L):
            rep[x, y]["step"] = "alone"
            take("alone", A[x], B[y], rep[x, y])
    if gap_cos > 0:
        live = sorted(by)
        for k, then in zip(live, live[1:]):              # the next chunk with any cluster
            A = [i for i in by[k] if i not in after]
            B = [j for j in by.get(then if then > k + 1 else k + 2, []) if j not in before]
            if not A or not B:
                continue
            C = cosines(A, B)
            for x, y in zip(*np.nonzero(gap_cos <= C)) if join_band > 0 else ():
                if apart(A[x], B[y], 0, 0):              # no minutes are shared: the spikes nearest the gap
                    report("gap", A[x], B[y], 0, 0.0, float(C[x, y]), none)["result"] = "band"
                    C[x, y] = -1.0
            for x, y in _mutual(np.where(gap_cos <= C, C, 0)):
                take("gap", A[x], B[y], report("gap", A[x], B[y], 0, 0.0, float(C[x, y]), none))
    for r in out:
        r["result"] = r["result"] or "not the best"
    chains = []
    for i in range(len(pieces)):
        if i not in before:
            c = [i]
            while c[-1] in after:
                c.append(after[c[-1]])
            chains.append(c)
    return chains, out


def merge_chunks(clu, W, res, sr, peak, spans, groups, above, kinds, *, join_cos=0.97, link_cos=0.85, link_shared=20,
                 link_sure=0.1, alone_cos=0.97, gap_cos=0.97, window_ms=0.3, shift=6, refrac_ms=2.0, refrac_thr=0.3,
                 refrac_min_exp=5.0, amp_span=0.0, spread=0.0, spread_win=(fsp.BEFORE, fsp.AFTER), spread_raw=0.0, raw=None,
                 spread_aligned=False, seed=0, cap=800, baseline=None, join_band=0.0, join_grow=0.0, bursts=0.0):
    """The chunks of a sort joined: join_chunk in every chunk, with `bursts` above 0 join_bursts at that share, then link_chunks
    (module docstring).  W: the windows the medians are taken on; raw: the raw ones, for spread_raw and join_band.  Returns (groups [sorted member lists, every cluster], report rows)."""
    clu = np.asarray(clu, np.int64)
    res = np.asarray(res, np.int64)
    wx = (int(peak), max(1, int(round(float(window_ms) * float(sr) / 1000.0))), int(shift))
    refrac = fcg.refrac_samples(refrac_ms, sr)
    chunk, rows = chunk_views(clu, res, spans, groups, above, kinds)
    tmpl = {c: _median(W, r, seed, cap) for c, r in rows.items()}
    pieces, rep = [], []
    for k in range(len(spans)):
        ids = sorted(c for c in rows if chunk[c] == k)
        if ids:
            p, r = join_chunk(ids, rows, tmpl, W, res, float(spans[k][1] - spans[k][0]), refrac, cos=join_cos, wx=wx,
                              thr=refrac_thr, min_exp=refrac_min_exp, amp_span=amp_span, spread=spread, spread_win=spread_win,
                              spread_raw=spread_raw, raw=raw, spread_aligned=spread_aligned, seed=seed, cap=cap,
                              chunk=k, baseline=baseline, join_band=join_band, join_grow=join_grow)
            rep += r
            if bursts > 0:
                p, r = join_bursts(p, res, sr, share=bursts, band=join_band, refrac_ms=refrac_ms, chunk=k)
                rep += r
            pieces += p
    chains, r = link_chunks(pieces, spans, res, refrac, cos=link_cos, min_shared=link_shared, sure=link_sure,
                            cos_alone=alone_cos, gap_cos=gap_cos, wx=wx, thr=refrac_thr, min_exp=refrac_min_exp,
                            amp_span=amp_span, W=W, spread=spread, spread_win=spread_win, spread_raw=spread_raw, raw=raw,
                            spread_aligned=spread_aligned, baseline=baseline, join_band=join_band, join_grow=join_grow)
    out = [sorted(c for i in ch for c in pieces[i]["members"]) for ch in chains]
    out += [[int(c)] for c in np.unique(clu[_skip_labels(clu)])]
    return sorted(out), rep + r


def write_link_report(path, rows, clu, stage_from):
    """The report of merge_chunks: a row per pair judged, by step, with what it had and what was done."""
    ids, cnt = np.unique(np.asarray(clu, np.int64), return_counts=True)
    n = dict(zip(ids.tolist(), cnt.tolist()))
    with nio.atomic_write(path, "w") as fh:
        fh.write(f"# fiber-overlap-merge: the time chunks of .{stage_from} joined.  step chunk = two clusters of one chunk; "
                 "burst = the burst spikes of a piece (share: of them, after its spikes), shared, alone, gap = a chunk's piece and the "
                 "next one's (a, b: a piece's smallest cluster)\n")
        fh.write("step\tchunk\ta\tb\tspikes_a\tspikes_b\tshared\tshare\tcos\trefrac\trefrac_ratio\tresult\n")
        for r in rows:
            fh.write(f"{r['step']}\t{r['chunk']}\t{r['a']}\t{r['b']}\t{n.get(r['a'], 0)}\t{n.get(r['b'], 0)}\t{r['shared']}\t"
                     f"{r['share']:.3f}\t{r['cos']:.4f}\t{r['refrac']}\t{r['refrac_ratio']:.3g}\t{r['result']}\n")
    return path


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
    ap.add_argument("--amp-span", type=float, default=0.0,
                    help="size: largest over smallest median peak-to-peak among the clusters joined, inside a chunk over the "
                         "whole group, across chunks for the two pieces linked (0 = no limit)")
    ap.add_argument("--spread", type=float, default=0.0,
                    help="chunks: largest interquartile range of the two sides' spikes together over the larger of their "
                         "own, inside the chunk or the shared minutes (0 = no limit)")
    ap.add_argument("--spread-raw", type=float, default=0.0, dest="spread_raw",
                    help="chunks: the same limit as --spread in the raw (standard) windows; a merge must pass both (0 = off)")
    ap.add_argument("--spread-aligned", type=int, default=0, dest="spread_aligned",
                    help="--spread, --spread-raw: 1 = every spike realigned to its own side's median first (sub-sample)")
    ap.add_argument("--baseline", type=int, default=3,
                    help="--spread-aligned: samples at a window's start whose mean is subtracted before the spikes are "
                         "realigned (0 = none: for windows cut from the filtered signal)")
    ap.add_argument("--join-grow", type=float, default=0.0, dest="join_grow",
                    help="--join-band: the band grows with the amplitude, by this share of it (fiber_bands; 0 = in noise alone)")
    ap.add_argument("--join-band", type=float, default=0.0, dest="join_band",
                    help="chunks: farthest two pieces may lie apart, in widths of their spikes' band about the median, on the worst "
                         "channel of the raw windows at the real size, within the chunk or at the border of two (0 = no limit)")
    ap.add_argument("--bursts", type=float, default=0.0,
                    help="chunks: with --join-band, a smaller piece goes to the piece it follows as burst spikes do: at least this "
                         "share of it 3-30 ms after a spike of the other, less what chance gives (0 = off)")
    ap.add_argument("--spread-before", type=int, default=fsp.BEFORE, help="--spread: samples compared before the peak")
    ap.add_argument("--spread-after", type=int, default=fsp.AFTER, help="--spread: samples compared after the peak")
    ap.add_argument("--chunks", default="join", choices=("join", "votes"),
                    help="a record of several time chunks: join = inside each chunk, then link one to one; "
                         "votes = every candidate pair, as without chunks")
    ap.add_argument("--wave", default="method", choices=("method", "raw"),
                    help="chunks: the windows compared, the method's .spk (raw when there is none) or the raw ones")
    ap.add_argument("--join-cos", type=float, default=0.97, help="chunks: cosine to join two clusters of one chunk")
    ap.add_argument("--link-cos", type=float, default=0.85, help="chunks: cosine to link two pieces that share spikes")
    ap.add_argument("--link-shared", type=int, default=20, help="chunks: fewest shared spikes of such a link")
    ap.add_argument("--link-sure", type=float, default=0.1,
                    help="chunks: share of the smaller piece's overlap spikes above which the refractory gate is not asked")
    ap.add_argument("--alone-cos", type=float, default=0.97, help="chunks: cosine to link without shared spikes (0 = off)")
    ap.add_argument("--gap-cos", type=float, default=0.97, help="chunks: cosine to link across one empty chunk (0 = off)")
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
    bad = [m for ok, m in ((a.remove_overlap in (0, 1), "--remove-overlap 0 or 1"), (0 <= a.baseline <= 8, "--baseline 0 (none) to 8 samples"), (a.min_pair >= 1, "--min-pair >= 1"), (0 <= a.min_share <= 0.5, "0 <= --min-share <= 0.5"),
                           (a.min_votes >= 1, "--min-votes >= 1"), (a.min_frac >= 0, "--min-frac >= 0"),
                           (a.max_um > 0 and a.max_rmse > 0, "--max-um and --max-rmse above 0"),
                           (-1 <= a.cos <= 1, "-1 <= --cos <= 1"), (a.window_ms > 0 and a.shift >= 0,
                                                                     "--window-ms above 0, --shift >= 0"),
                           (all(-1 <= c <= 1 for c in (a.join_cos, a.link_cos, a.alone_cos, a.gap_cos)),
                            "--join-cos, --link-cos, --alone-cos and --gap-cos from -1 to 1"),
                           (a.link_shared >= 1 and a.link_sure >= 0, "--link-shared >= 1, --link-sure >= 0"),
                           (a.spread >= 0 and a.spread_raw >= 0 and a.amp_span >= 0, "--spread, --spread-raw and --amp-span >= 0"),
                           (a.join_band >= 0 and 0 <= a.bursts <= 1, "--join-band >= 0, --bursts from 0 to 1"),
                           (a.join_grow >= 0, "--join-grow 0 or more"),
                           (a.bursts == 0 or a.join_band > 0, "--bursts needs --join-band"),
                           (a.spread_before >= 1 and a.spread_after >= 1, "--spread-before and --spread-after >= 1"))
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
        groups, above, _band, _target, meta = fcl.read_overlap(op, n=len(clu))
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
    spans = [tuple(int(v) for v in c) for c in meta.get("chunks", [])]
    chunked = a.chunks == "join" and len(spans) > 1
    if chunked:
        mp = nio.method_spk_path(a.base, a.elec, m)[0] if a.wave == "method" else None
        Wc = W if mp is None else nio.open_spk_file(mp, nsamp, nchan)
        if len(Wc) != len(clu):
            raise SystemExit(f"{PROG}: {os.path.basename(mp)} holds {len(Wc):,} spikes, the sort {len(clu):,}")
        grp, rows = merge_chunks(clu, Wc, res, float(sr), int(peak), spans, groups, above, kinds,
                                 join_cos=a.join_cos,
                                 link_cos=a.link_cos, link_shared=a.link_shared, link_sure=a.link_sure,
                                 alone_cos=a.alone_cos, gap_cos=a.gap_cos, window_ms=a.window_ms, shift=a.shift,
                                 refrac_ms=a.refrac_ms, refrac_thr=a.refrac_thr, refrac_min_exp=a.refrac_min_exp,
                                 amp_span=a.amp_span, spread=a.spread, spread_win=(a.spread_before, a.spread_after),
                                 spread_raw=a.spread_raw, raw=W, spread_aligned=bool(a.spread_aligned),
                                 seed=a.seed, baseline=a.baseline, join_band=a.join_band, join_grow=a.join_grow, bursts=a.bursts)
        done = {s: sum(r["step"] == s and r["result"] in ("joined", "linked") for r in rows)
                for s in ("chunk", "burst", "shared", "alone", "gap")}
        log(f"[overlap] {os.path.basename(cp)}: {len(clu):,} spikes in {len(spans)} time chunks (.{meta.get('stage', '?')}), "
            f"compared on the {'raw' if mp is None else m} windows | joined inside a chunk {done['chunk']}"
            f"{', burst spikes to their cell ' + str(done['burst']) if a.bursts > 0 else ''}, linked to the "
            f"next chunk by shared spikes {done['shared']}, by shape alone {done['alone']}, across an empty chunk "
            f"{done['gap']} | refused by the refractory gate {sum(r['result'] == 'refractory' for r in rows)}, by size inside a chunk "
            f"{sum(r['result'] == 'size' for r in rows)}, by spread {sum(r['result'] == 'spread' for r in rows)}, by the band {sum(r['result'] == 'band' for r in rows)} | "
            f"{int((np.unique(clu) > 1).sum())} clusters -> {sum(g[0] > 1 for g in grp)}")
    else:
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
                          refrac_thr=a.refrac_thr, refrac_min_exp=a.refrac_min_exp,
                          amp_span=a.amp_span, seed=a.seed, log=log)
        why = {}
        for r in rows:
            k = "merged" if r["result"].startswith("merged") else r["result"]
            why[k] = why.get(k, 0) + 1
        multi = [g for g in grp if len(g) > 1]
        log(f"[overlap] {why.get('merged', 0)} merges: {len(multi)} groups of {sum(len(g) for g in multi)} clusters | "
            f"stopped by place {why.get('place', 0)}, shape {why.get('shape', 0)}, size {why.get('size', 0)}, refractory {why.get('refractory', 0)}")
    new = fas.relabel(clu, grp)
    pc, ppth = trio[1], trio[2]
    old_clc = np.asarray(nio.read_clu_file(pc)[1], np.int64) if os.path.exists(pc) and os.path.exists(ppth) else None
    if old_clc is not None and len(old_clc) != len(clu):
        old_clc = None
    clc, clp = fas.hierarchy(clu, new, old_clc)
    path = nio.write_clu(a.base, a.elec, new, variant=m, tag=out)
    nio.write_clu_file(trio[4], clc)
    nio.write_clu_file(trio[5], clp)
    if not chunked:
        for r_ in rows:
            r_["chunk_votes"] = vote[(r_["a"], r_["b"])][2]
    rep = (write_link_report if chunked else write_report)(
        nio.session_path(a.base, "overlap_merge", a.elec, variant=m, tag=out) + ".tsv", rows, clu, meta.get("stage", "?"))
    log(f"[overlap] wrote {os.path.basename(path)} (+ .clc/.clp: "
        f"{'the sort children kept' if old_clc is not None else 'a child per original cluster'}) and {os.path.basename(rep)}")
    if a.remove_overlap:
        os.remove(op)
        log(f"[overlap] removed the record {os.path.basename(op)} (--remove-overlap 1)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
