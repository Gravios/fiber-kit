"""A sort by where the cells are: the .clu of fiber-morpho localize's positions.

fiber-morpho localize fits a soma position to every cluster and to every atom (.clc child) of a
sort.  Two atoms fitted to the same place are, as far as the probe can tell, the same cell --
whatever clusters the sorter put them in; two atoms of one cluster fitted to different places
are two cells.  This module turns the sidecar into the two sorts that say so:

    <base>.clu.<method>.<g>.morpho           one cluster per PLACE: atoms grouped by their fitted
                                             position (and size), across the clusters of the sort
    <base>.clu.<method>.<g>.morpho-<stage>   the intersection with the sort: one cluster per
                                             (place, cluster of <stage>) that holds spikes

each with its .clc (the atoms, unchanged) and .clp, and one table of both,
<base>.morpho-clu.<method>.<g>.<stage>.tsv.

Rules
  * The unit is the atom.  An atom too small to have a row of its own takes its cluster's row.
  * An atom (or cluster) whose fit is worse than --max-rmse has no position to speak of: the
    unfitted atoms of one cluster of the sort stay together as a cluster of their own, numbered
    after the places (so nothing is mixed into the noise cluster 1, and nothing unfitted is merged
    across clusters).  In the intersection they are that cluster's unlocalized cell.
  * Places are grouped greedily, largest atom first: an atom joins the nearest group whose
    spike-weighted center is within --tol um and whose size (amp_ratio) is within the factor
    --amp-tol, else it starts a group.  One pass then moves each atom to its nearest group.
  * Clusters 0 and 1 of the sort stay 0 and 1, and the reserved clusters (fiber_chunks: chunks not run,
    collided spikes that fit no unit) keep their ids: none is a unit.  Places are numbered from 2 along the shank.

The intersection splits a cluster whose atoms sit in two places and merges nothing; .morpho
merges what sits in one place.  Neither is a ground truth: a place is as sharp as the fits
(--tol against the audit's floor), and two cells can share a place.
"""
import argparse
import math
import os
import sys

import numpy as np

try:
    from . import neuro_io as nio, fiber_chunks as fch
except ImportError:                                   # pragma: no cover - script use
    import neuro_io as nio
    import fiber_chunks as fch

UNFIT = "unfit"


class MorphoCluError(ValueError):
    pass


def read_cpos(path):
    """The rows of a fiber-morpho localize sidecar: dicts with cluster, atom, n (int) and depth,
    lateral, x, rmse, amp_ratio (float; x 0 and amp_ratio 1 when the sidecar has no such column)."""
    rows, head = [], None
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("#") or not ln.strip():
                continue
            f = ln.rstrip("\n").split("\t")
            if head is None:
                head = f
                miss = [k for k in ("cluster", "atom", "n", "depth", "lateral", "rmse") if k not in head]
                if miss:
                    raise MorphoCluError(f"{path}: no column {', '.join(miss)} -- not a fiber-morpho localize sidecar")
                continue
            d = dict(zip(head, f))
            rows.append(dict(cluster=int(d["cluster"]), atom=int(d["atom"]), n=int(d["n"]),
                             depth=float(d["depth"]), lateral=float(d["lateral"]), x=float(d.get("x", 0) or 0),
                             rmse=float(d["rmse"]), amp_ratio=float(d.get("amp_ratio", 1) or 1)))
    return rows


def group_places(units, tol=15.0, amp_tol=1.5):
    """Group units (dicts with depth, lateral, x, n, amp_ratio) by place.  Returns a list of group
    indices, one per unit, and the groups: dicts(depth, lateral, x, n, amp_ratio, members)."""
    if tol <= 0 or amp_tol < 1:
        raise MorphoCluError("--tol is a distance above 0 and --amp-tol a factor of at least 1")
    pos = np.array([[u["depth"], u["lateral"], u["x"]] for u in units], float).reshape(-1, 3)
    la = np.log(np.maximum([u["amp_ratio"] for u in units], 1e-6)) if units else np.zeros(0)
    w = np.array([max(1, u["n"]) for u in units], float)
    lt = math.log(amp_tol) + 1e-9
    order = sorted(range(len(units)), key=lambda i: (-units[i]["n"], units[i]["cluster"], units[i]["atom"]))
    gid = np.full(len(units), -1)
    cen, lam, wt = [], [], []

    def nearest(i, skip_own=False):
        best, bd = -1, None
        for g in range(len(cen)):
            if wt[g] <= 0:
                continue
            d = float(np.linalg.norm(pos[i] - cen[g]))
            if d <= tol + 1e-9 and abs(la[i] - lam[g]) <= lt and (bd is None or d < bd):
                best, bd = g, d
        return best

    for i in order:
        g = nearest(i)
        if g < 0:
            cen.append(pos[i].copy()); lam.append(float(la[i])); wt.append(float(w[i])); g = len(cen) - 1
        else:
            tot = wt[g] + w[i]
            cen[g] = (cen[g] * wt[g] + pos[i] * w[i]) / tot
            lam[g] = (lam[g] * wt[g] + la[i] * w[i]) / tot
            wt[g] = tot
        gid[i] = g
    for i in order:                                   # one pass: each unit to its nearest center
        g = nearest(i)
        if g >= 0 and g != gid[i]:
            gid[i] = g
    groups = []
    remap = {}
    for g in sorted(set(gid.tolist())):
        m = np.flatnonzero(gid == g)
        ww = w[m] / w[m].sum()
        c = (pos[m] * ww[:, None]).sum(0)
        remap[g] = len(groups)
        groups.append(dict(depth=float(c[0]), lateral=float(c[1]), x=float(c[2]), n=int(sum(units[i]["n"] for i in m)),
                           amp_ratio=float(math.exp((la[m] * ww).sum())), members=[int(i) for i in m]))
    return [remap[g] for g in gid.tolist()], groups


def build(clu, clc, rows, tol=15.0, amp_tol=1.5, max_rmse=0.06):
    """The two sorts.  clu, clc: per-spike cluster and atom ids (clc None = no atoms: every cluster
    is one unit).  rows: read_cpos().  Returns dict(morpho, inter, places, cells, n_unfit, n_norow):
    morpho / inter are per-spike ids; places the table of .morpho's clusters; cells the table of
    the intersection's."""
    clu = np.asarray(clu, np.int64)
    if clc is None:
        clc = clu.copy()
    clc = np.asarray(clc, np.int64)
    if clc.shape != clu.shape:
        raise MorphoCluError(f"the .clc has {clc.size} entries for {clu.size} spikes")
    by_atom = {r["atom"]: r for r in rows if r["atom"] >= 0}
    by_clu = {r["cluster"]: r for r in rows if r["atom"] < 0}
    if not by_clu and not by_atom:
        raise MorphoCluError("the sidecar has no rows")
    # every (cluster, atom) that holds spikes of a real cluster is a unit with one row to speak for it
    key = clu * (int(clc.max()) + 2) + (clc + 1)
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    units, fit, unit_of_key = [], [], np.full(len(uk), -1)
    n_norow = 0
    for j, k in enumerate(uk):
        c, a = int(k // (int(clc.max()) + 2)), int(k % (int(clc.max()) + 2)) - 1
        if c < 2 or fch.is_reserved(c):
            continue
        r = by_atom.get(a) if (a in by_atom and by_atom[a]["cluster"] == c) else by_clu.get(c)
        if r is None:
            n_norow += int(cnt[j])
        unit_of_key[j] = len(units)
        units.append(dict(cluster=c, atom=a, n=int(cnt[j]), row=r,
                          **({k2: r[k2] for k2 in ("depth", "lateral", "x", "amp_ratio", "rmse")} if r else {})))
        fit.append(r is not None and r["rmse"] <= max_rmse)
    good = [i for i, ok in enumerate(fit) if ok]
    gi, groups = group_places([units[i] for i in good], tol, amp_tol) if good else ([], [])
    order = sorted(range(len(groups)), key=lambda g: (groups[g]["depth"], groups[g]["x"], groups[g]["lateral"]))
    gnum = {g: 2 + k for k, g in enumerate(order)}
    place = np.zeros(len(units), np.int64)
    for i, g in zip(good, gi):
        place[i] = gnum[g]
    unfit_id = {}                                     # the unfitted atoms of one cluster: one cluster
    for i in sorted((i for i in range(len(units)) if not fit[i]), key=lambda i: units[i]["cluster"]):
        place[i] = unfit_id.setdefault(units[i]["cluster"], 2 + len(groups) + len(unfit_id))
    # per spike
    asis = (clu < 2) | fch.is_reserved(clu)
    upk = unit_of_key[inv]
    morpho = np.where(upk >= 0, place[np.maximum(upk, 0)] if len(units) else 0, clu).astype(np.int64)
    morpho[asis] = clu[asis]
    pair = {}
    cell = np.zeros(len(units), np.int64)
    for i in sorted(range(len(units)), key=lambda i: (units[i]["cluster"], not fit[i], place[i])):
        cell[i] = pair.setdefault((units[i]["cluster"], int(place[i])), 2 + len(pair))
    inter = np.where(upk >= 0, cell[np.maximum(upk, 0)] if len(units) else 0, clu).astype(np.int64)
    inter[asis] = clu[asis]
    places = []
    for g in order:
        m = [good[i] for i in groups[g]["members"]]
        src = {}
        for i in m:
            src[units[i]["cluster"]] = src.get(units[i]["cluster"], 0) + units[i]["n"]
        places.append(dict(id=gnum[g], n=groups[g]["n"], n_atoms=len(m), depth=groups[g]["depth"],
                           lateral=groups[g]["lateral"], x=groups[g]["x"], amp_ratio=groups[g]["amp_ratio"],
                           rmse=float(np.average([units[i]["rmse"] for i in m], weights=[units[i]["n"] for i in m])),
                           clusters=sorted(src.items(), key=lambda kv: -kv[1]), kind="place"))
    for c, pid in unfit_id.items():
        m = [i for i in range(len(units)) if not fit[i] and units[i]["cluster"] == c]
        n = int(sum(units[i]["n"] for i in m))
        places.append(dict(id=pid, n=n, n_atoms=len(m), depth=math.nan, lateral=math.nan, x=math.nan,
                           amp_ratio=math.nan, rmse=math.nan, clusters=[(c, n)], kind=UNFIT))
    cells = []
    for (c, p), cid in sorted(pair.items(), key=lambda kv: kv[1]):
        m = [i for i in range(len(units)) if units[i]["cluster"] == c and place[i] == p]
        cells.append(dict(id=cid, cluster=c, place=p, n=int(sum(units[i]["n"] for i in m)), n_atoms=len(m),
                          fit=p not in unfit_id.values()))
    return dict(morpho=morpho, inter=inter, places=places, cells=cells, n_norow=n_norow,
                n_unfit=int(sum(units[i]["n"] for i in range(len(units)) if not fit[i])),
                atom_place={(units[i]["cluster"], units[i]["atom"]): int(place[i]) for i in range(len(units))})


def merged_places(res, max_n=None):
    """The clusters of .morpho that joined two or more clusters of the sort: the ones a realign has to
    align, since their parts were aligned apart.  max_n (None = no limit) leaves larger ones out.
    Returns (ids, ids left out above max_n)."""
    joined = [p for p in res["places"] if p["kind"] == "place" and len(p["clusters"]) > 1]
    if max_n is None:
        return [p["id"] for p in joined], []
    return ([p["id"] for p in joined if p["n"] <= max_n], [p["id"] for p in joined if p["n"] > max_n])


def clp_for(clc, ids):
    """The .clp of a sort whose every atom lies in one cluster: clp[c - 1] = cluster of atom c
    (0 for an id no spike has).  MorphoCluError when an atom is spread over two clusters."""
    clc = np.asarray(clc, np.int64); ids = np.asarray(ids, np.int64)
    out = np.zeros(int(clc.max()) if clc.size else 0, np.int64)
    m = clc >= 1
    u, first = np.unique(clc[m], return_index=True)
    par = ids[m][first]
    if not np.array_equal(par[np.searchsorted(u, clc[m])], ids[m]):
        raise MorphoCluError("an atom is spread over two clusters; no .clp can describe that")
    out[u - 1] = par
    return out


def summary(res, stage, tol, amp_tol, max_rmse):
    """The lines a run prints."""
    ce = res["cells"]
    pl = [p for p in res["places"] if p["kind"] == "place"]
    uf = [p for p in res["places"] if p["kind"] == UNFIT]
    n = int(((res["morpho"] >= 2) & ~fch.is_reserved(res["morpho"])).sum())
    out = [f"places: {len(pl)} from {len({c['cluster'] for c in ce})} clusters of {stage} "
           f"(atoms within {tol:g} um and a factor {amp_tol:g} in size are one place)"]
    if uf:
        out.append(f"  not localized (fit above {max_rmse:g}, or too small to have a fit): {res['n_unfit']} spikes of {len(uf)} clusters "
                   f"({', '.join(str(p['clusters'][0][0]) for p in uf)}) -> clusters "
                   f"{uf[0]['id']}..{uf[-1]['id']}, one per cluster of the sort")
    shared = [p for p in pl if len(p["clusters"]) > 1]
    for p in shared:
        out.append("  one place, several clusters: place %d (depth %.0f, lateral %.0f, x %.0f um): %s"
                   % (p["id"], p["depth"], p["lateral"], p["x"],
                      ", ".join(f"{c} ({k})" for c, k in p["clusters"])))
    multi = {}
    for c in ce:
        if c["fit"]:
            multi.setdefault(c["cluster"], []).append(c)
    for c, v in sorted(multi.items()):
        if len(v) > 1:
            out.append("  one cluster, several places: cluster %d: %s"
                       % (c, ", ".join(f"place {x['place']} ({x['n']})" for x in sorted(v, key=lambda x: -x["n"]))))
    out.append(f"intersection: {len(ce)} cells from {n} spikes")
    return out


def write_table(path, res, header):
    with nio.atomic_write(path, "w") as fh:
        fh.write("# places of fiber-morpho localize's fits (.morpho) and their intersection with the sort\n")
        fh.write(f"# {header}\n")
        fh.write("# kind=place: id is the cluster of .morpho; clusters = the sort's clusters there, with spikes\n")
        fh.write("# kind=unfit: a cluster of .morpho holding one cluster's atoms whose fit is too poor to place\n")
        fh.write("# kind=cell: id is the cluster of the intersection; place = its cluster of .morpho\n")
        fh.write("kind\tid\tn\tn_atoms\tdepth\tlateral\tx\tamp_ratio\trmse\tcluster\tplace\tclusters\n")
        for p in res["places"]:
            geo = ("%.1f\t%.1f\t%.1f\t%.4g\t%.4g" % (p["depth"], p["lateral"], p["x"], p["amp_ratio"], p["rmse"])
                   if p["kind"] == "place" else "\t\t\t\t")
            fh.write("%s\t%d\t%d\t%d\t%s\t\t\t%s\n" % (p["kind"], p["id"], p["n"], p["n_atoms"], geo,
                                                       ",".join(f"{c}:{k}" for c, k in p["clusters"])))
        pl = {p["id"]: p for p in res["places"] if p["kind"] == "place"}
        for c in res["cells"]:
            p = pl.get(c["place"])
            fh.write("cell\t%d\t%d\t%d\t%s\t%d\t%d\t\n"
                     % (c["id"], c["n"], c["n_atoms"],
                        "%.1f\t%.1f\t%.1f\t%.4g\t%.4g" % (p["depth"], p["lateral"], p["x"], p["amp_ratio"], p["rmse"])
                        if p else "\t\t\t\t", c["cluster"], c["place"]))
    return path


def names(base, elec, method, stage, out="morpho"):
    return dict(morpho=out, inter=f"{out}-{stage}",
                table=nio.session_path(base, "morpho-clu", elec, variant=method, tag=stage) + ".tsv")


def run(base, elec, method, stage, cpos, tol=15.0, amp_tol=1.5, max_rmse=0.06, out="morpho", log=print):
    """Read the sort and the sidecar, write the two triplets and the table.  Returns build()'s dict."""
    pc = nio.session_path(base, "clu", elec, variant=method, tag=stage)
    if not os.path.exists(pc):
        raise MorphoCluError(f"no sort at {pc}")
    if not os.path.exists(cpos):
        raise MorphoCluError(f"no positions at {cpos} (fiber-morpho-localize writes them)")
    _, clu = nio.read_clu_file(pc)
    clu = np.asarray(clu, np.int64)
    pcc = nio.session_path(base, "clc", elec, variant=method, tag=stage)
    clc = None
    if os.path.exists(pcc):
        _, clc = nio.read_clu_file(pcc)
        clc = np.asarray(clc, np.int64)
        if clc.size != clu.size:
            log(f"  [warn] {os.path.basename(pcc)} has {clc.size} entries for {clu.size} spikes; clusters only")
            clc = None
    rows = read_cpos(cpos)
    res = build(clu, clc, rows, tol, amp_tol, max_rmse)
    nm = names(base, elec, method, stage, out)
    atoms = clc if clc is not None else clu
    for key in ("morpho", "inter"):
        nio.write_clu(base, elec, res[key], variant=method, tag=nm[key])
        nio.write_clu_file(nio.session_path(base, "clc", elec, variant=method, tag=nm[key]), atoms)
        nio.write_clu_file(nio.session_path(base, "clp", elec, variant=method, tag=nm[key]),
                           clp_for(atoms, res[key]))
    write_table(nm["table"], res, f"sort={os.path.basename(pc)} positions={os.path.basename(cpos)} "
                f"tol={tol:g} amp_tol={amp_tol:g} max_rmse={max_rmse:g}")
    for ln in summary(res, stage, tol, amp_tol, max_rmse):
        log(ln)
    b = os.path.basename
    log("wrote %s (%d clusters), %s (%d clusters), each with .clc/.clp, and %s"
        % (b(nio.session_path(base, "clu", elec, variant=method, tag=nm["morpho"])), len(res["places"]),
           b(nio.session_path(base, "clu", elec, variant=method, tag=nm["inter"])), len(res["cells"]),
           b(nm["table"])))
    return res


def add_args(ap):
    ap.add_argument("--tol", type=float, default=15.0, help="atoms fitted within this distance are one place (um)")
    ap.add_argument("--place-amp-tol", type=float, default=1.5, dest="place_amp_tol",
                    help="... when their size (amp_ratio) agrees within this factor")
    ap.add_argument("--place-max-rmse", type=float, default=0.06, dest="place_max_rmse",
                    help="a fit worse than this has no place: cluster 1 of .morpho")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fiber-morpho clu", description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True); ap.add_argument("--group", type=int, required=True)
    ap.add_argument("--variant", default="stderiv"); ap.add_argument("--tag", default="fc_cluster")
    ap.add_argument("--cpos", default=None, help="the sidecar (default: <base>.fk-cpos.<variant>.<group>.<tag>)")
    ap.add_argument("--out", default="morpho", help="tag of the .clu written; the intersection is <out>-<tag>")
    add_args(ap)
    a = ap.parse_args(argv)
    cpos = a.cpos or nio.session_path(a.base, "fk-cpos", a.group, variant=a.variant, tag=a.tag)
    try:
        run(a.base, a.group, a.variant, a.tag, cpos, a.tol, a.place_amp_tol, a.place_max_rmse, a.out)
    except MorphoCluError as e:
        print(f"[fiber-morpho clu] {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
