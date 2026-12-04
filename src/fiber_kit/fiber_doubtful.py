#!/usr/bin/env python3
"""fiber_doubtful -- the clusters a stage keeps but does not trust, handed from stage to stage.

fiber-clean used to send what it did not trust to the noise cluster: the spikes its core cut took
off a cluster, whole clusters whose quality value was poor, clusters left too small, the polish
residue.  fiber-unmix then explained what it could against the kept units and left the rest in
the noise.  On sirotaA-jg-000005-20120312 group 8 that rest was 170,063 spikes, and the curator
found nearly all of them to be spikes of real units -- in a pool, cut off from the clusters they
came from.

So nothing goes to the noise any more (cluster 1 is for what the artefact tests reject).  A
distrusted set stays a cluster of its own and is listed here:

    kind    what it is                                         source
    cut     the spikes the core cut took off cluster `source`  the cluster they were cut from
    dirty   a whole cluster whose quality value is poor        itself
    small   a cluster left with too few spikes after the cut   itself
    junk    a cluster named for removal (the polish residue)   itself
    collision  spikes ranked as collisions (fiber-recluster)  itself

The downstream stages read the list for their input stage and write it for their output:
  fiber-xcorr-merge  does not merge a doubtful cluster (it would spoil a clean unit's template)
                     and carries `source` through its merges;
  fiber-unmix        explains a doubtful cluster's spikes against the clean units, like the
                     noise's; what it cannot explain stays in the doubtful cluster;
  fiber-unmix-children  puts a cut cluster under its source as a child, beside the unit's own
                     spikes, so the curator sees it in the unit's own feature subspace.

File: <base>.doubtful.<method>.<group>.<stage>.tsv, columns cluster, kind, source, n, level.
level is `parent` (the id is a .clu cluster) or `child` (a .clc child, in a hierarchical stage
written by fiber-unmix-children, under parent `source`).

A list is written for the stage's ids as the stage wrote them.  Curation in Klusters (merges, splits,
a renumber) saves the .clu under the same name and leaves the list as it was, so an id in it may now
name another cluster -- a curated unit the list still calls dirty.  fresh() keeps the entries whose
cluster still holds the `n` spikes the list says, and names the rest.
"""
import os

try:
    from . import neuro_io as nio
except ImportError:
    import neuro_io as nio

KINDS = ("cut", "dirty", "small", "junk", "collision")
COLS = ("cluster", "kind", "source", "n", "level")


def path(base, elec, method, stage):
    return nio.session_path(base, "doubtful", elec, variant=method, tag=stage) + ".tsv"


def write(base, elec, method, stage, entries):
    """entries: iterable of dicts (cluster, kind, source, n).  Writes the file even when empty, so
    a stage that has none says so (a missing file means "written before 0.78.0")."""
    p = path(base, elec, method, stage)
    with nio.atomic_write(p, "w") as f:
        f.write("\t".join(COLS) + "\n")
        for e in sorted(entries, key=lambda e: int(e["cluster"])):
            f.write(f"{int(e['cluster'])}\t{e['kind']}\t{int(e['source'])}\t{int(e['n'])}\t"
                    f"{e.get('level', 'parent')}\n")
    return p


def read(base, elec, method, stage):
    """{cluster: dict(kind, source, n)} of `stage`, or None when the stage has no list."""
    p = path(base, elec, method, stage)
    if not stage or not os.path.exists(p):
        return None
    out = {}
    with open(p) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            if not line.strip():
                continue
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            out[int(r["cluster"])] = dict(kind=r["kind"], source=int(r["source"]), n=int(r["n"]),
                                          level=r.get("level") or "parent")
    return out


def fresh(entries, labels):
    """(entries still true of `labels`, [stale cluster ids]): a parent entry is kept when its cluster
    holds exactly the `n` spikes the list was written with; a child entry is kept as it is (it names a
    .clc id, which these labels do not hold)."""
    import numpy as np
    if not entries:
        return entries, []
    ids, cnt = np.unique(np.asarray(labels), return_counts=True)
    n_of = dict(zip(ids.tolist(), cnt.tolist()))
    keep, stale = {}, []
    for c, e in entries.items():
        if e.get("level", "parent") != "parent" or n_of.get(int(c), 0) == int(e["n"]):
            keep[c] = e
        elif n_of.get(int(c), 0):
            stale.append(int(c))
    return keep, sorted(stale)


def carry(entries, labels, mapping=None):
    """The list for an output stage: entries whose cluster still holds spikes in `labels`, with
    `source` sent through `mapping` (a merge's {old id: new id}) and `n` recounted."""
    import numpy as np
    labels = np.asarray(labels)
    ids, cnt = np.unique(labels, return_counts=True)
    n_of = dict(zip(ids.tolist(), cnt.tolist()))
    out = []
    for c, e in (entries or {}).items():
        if e.get("level", "parent") != "parent" or n_of.get(int(c), 0) == 0:
            continue
        src = int(e["source"])
        if mapping:
            seen = set()
            while src in mapping and mapping[src] != src and src not in seen:
                seen.add(src); src = int(mapping[src])
        out.append(dict(cluster=int(c), kind=e["kind"], source=src, n=int(n_of[int(c)])))
    return out
