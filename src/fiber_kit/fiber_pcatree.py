#!/usr/bin/env python3
"""fiber-pcatree -- the tree of local per-channel PCA spaces of a clustering (.pct).

A node is one cluster after one step: the per-channel PCA basis fitted on that cluster's spikes
alone, aligned inside the cluster first, with every eigenvalue of each channel both aligned and as
stored.  Its parents are the nodes of the clusters its spikes came from.  Read top-down, the tree is
the lineage of the clustering and the space each cluster was seen in.  Klusters records one as it
curates and moves through it (View > Local PCA: Up / Down the Tree, Next Sibling); fiber-kit records
one per pipeline step.  The format page is neurosuite-3's doc/ndmanager-plugins/formats/pct.md; the
C++ side is neurosuite/core/pcatree.hpp.  Both write the same bytes (test/golden/golden.pct.1) and
fit the same node (test/golden/pct_fit_case.*).

    <base>.pct.<method>.<group>[.<stage>]   named like the .clu it belongs to (".clu." -> ".pct.")

fiber-kit's nodes are made at the step level: a plan step reads the clustering of its `in:` stage
and writes that of its `out:` stage, and each `out:` cluster whose members no node has gets a node,
its parents the nodes of the `in:` clusters it took spikes from (largest share first); an `out:`
cluster that is an `in:` cluster as it was, renamed or not, makes none.  An `in:`
cluster no node has gets an OPEN node from ROOT first.  The `in:` stage's own .pct, when there is
one of the same space, is carried on, so a plan's trees chain from step to step -- and a Klusters
curation of a stage carries on from fiber-kit's.

    fiber-pcatree record SESSION ELEC --in IN_TAG --out OUT_TAG [--method M] [--action fiber-polish] [--step 3]
    fiber-pcatree show FILE.pct
"""
import argparse
import os
import struct
import sys

import numpy as np

try:
    from . import neuro_io as nio
except ImportError:                     # run from a source checkout
    import neuro_io as nio

MAGIC = b"PCTR"
VERSION = 1
PCT_VERSION = (1, 1)                    # (highest read, written): contract.yaml `formats: pct`
_I64_MAX, _I64_MIN = (1 << 63) - 1, -(1 << 63)
_ALL_SPIKES = 20000                     # ROOT is fitted on this many, not aligned (as Klusters)


# ── identity ───────────────────────────────────────────────────────────────

def members_hash(rows):
    """pcatree::membersHash: a cluster's identity by its rows (0-based), whatever its id and the
    rows' order.  Sum of splitmix64 of each row, xor the count times a constant (mod 2**64)."""
    z = np.asarray(rows, np.int64).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        h = int(np.sum(z, dtype=np.uint64)) if z.size else 0
    return (h ^ ((len(z) * 0xD6E8FEB86659FD93) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF


def path_for_clu(clu_path):
    """The .pct of a cluster file: ".clu." swapped for ".pct." in its name ('' without one)."""
    d, name = os.path.split(os.fspath(clu_path))
    at = name.rfind(".clu.")
    if at < 0:
        return ""
    return os.path.join(d, name[:at] + ".pct." + name[at + 5:])


def new_tree(method, group, n_channels, n_samples):
    return {"method": str(method), "group": int(group), "nChannels": int(n_channels),
            "nSamples": int(n_samples), "nodes": []}


def next_id(tree):
    return max((n["id"] for n in tree["nodes"]), default=-1) + 1


def basis_of(tree, node_id):
    """The node whose basis `node_id` uses: itself, or for an alias the first ancestor with one."""
    by = {n["id"]: n for n in tree["nodes"]}
    n = by.get(node_id)
    for _ in range(len(by) + 1):
        if n is None or n["nFit"] > 0:
            break
        n = by.get(n["parents"][0]) if n["parents"] else None
    return n if n is not None and n["nFit"] > 0 else None


# ── file ───────────────────────────────────────────────────────────────────

def _node_bytes(n):
    b = [struct.pack("<qI", n["id"], len(n["parents"])), struct.pack(f"<{len(n['parents'])}q", *n["parents"])]
    for key in ("source", "session", "action"):
        s = n[key].encode()
        b.append(struct.pack("<I", len(s)) + s)
    b.append(struct.pack("<qiBBH", n["step"], n["cluster"], n["layer"], n["status"], 0))
    b.append(struct.pack("<qQiqqif", n["nSpikes"], n["members"], n["nFit"], n["tFirst"], n["tLast"],
                         n["maxShift"], n["meanAbsShift"]))
    if n["nFit"] > 0:
        nch, d, nc = n["nCh"], n["data2use"], n["nComp"]
        b.append(struct.pack("<6i", nch, d, n["recShift"], nc, n["method"], n["nInputChannels"]))
        means = np.asarray(n["means"], np.float32).reshape(nch, d)
        evec = np.asarray(n["evec"], np.float32).reshape(nch, nc * d)
        ea = np.asarray(n["evalAligned"], np.float32).reshape(nch, d)
        es = np.asarray(n["evalStored"], np.float32).reshape(nch, d)
        for ch in range(nch):
            b += [means[ch].astype("<f4").tobytes(), evec[ch].astype("<f4").tobytes(),
                  ea[ch].astype("<f4").tobytes(), es[ch].astype("<f4").tobytes()]
    return b"".join(b)


def write(path, tree):
    """Write `tree` to `path` (atomically, replacing it).  ValueError when a node is not whole."""
    for n in tree["nodes"]:
        if n["nFit"] <= 0:
            if not n["parents"]:
                raise ValueError(f"alias node {n['id']} has no parent")
            continue
        nch, d, nc = n.get("nCh", 0), n.get("data2use", 0), n.get("nComp", 0)
        whole = nch >= 1 and d >= 1 and 1 <= nc <= d and all(
            np.asarray(n.get(k, ()), np.float32).size == nch * d * (nc if k == "evec" else 1)
            for k in ("means", "evec", "evalAligned", "evalStored"))
        if not whole:
            raise ValueError(f"node {n['id']} has no whole basis")
    m = tree["method"].encode()
    head = MAGIC + struct.pack("<I", VERSION) + struct.pack("<I", len(m)) + m \
        + struct.pack("<iiiQ", tree["group"], tree["nChannels"], tree["nSamples"], len(tree["nodes"]))
    with nio.atomic_write(path, "wb") as fh:
        fh.write(head)
        for n in tree["nodes"]:
            fh.write(_node_bytes(n))
    return path


def read(path):
    """Read a .pct into a dict (method, group, nChannels, nSamples, nodes: a dict each, bases as
    float32 arrays means (nCh, D), evec (nCh, nComp, D), evalAligned / evalStored (nCh, D)).
    ValueError when it is not a whole PCA tree of a version read here."""
    with open(path, "rb") as fh:
        b = fh.read()
    at = 0

    def take(fmt):
        nonlocal at
        size = struct.calcsize("<" + fmt)
        if at + size > len(b):
            raise ValueError(f"{path} is cut short")
        v = struct.unpack_from("<" + fmt, b, at)
        at += size
        return v if len(v) > 1 else v[0]

    def text():
        nonlocal at
        k = take("I")
        if k > (1 << 20) or at + k > len(b):
            raise ValueError(f"{path} is cut short")
        s = b[at:at + k].decode("utf-8", "replace")
        at += k
        return s

    def floats(count):
        nonlocal at
        if at + 4 * count > len(b):
            raise ValueError(f"{path} is cut short")
        v = np.frombuffer(b, "<f4", count, at).astype(np.float32)
        at += 4 * count
        return v

    if b[:4] != MAGIC:
        raise ValueError(f"{path} is not a PCA tree")
    at = 4
    version = take("I")
    if not 1 <= version <= PCT_VERSION[0]:
        raise ValueError(f"{path}: version {version} is not read (this reader: <= {PCT_VERSION[0]})")
    t = {"method": text()}
    t["group"], t["nChannels"], t["nSamples"] = take("iii")
    count = take("Q")
    if count > (1 << 24):
        raise ValueError(f"{path}: bad node count")
    nodes = []
    for _ in range(count):
        n = {"id": take("q")}
        np_ = take("I")
        if np_ > (1 << 16):
            raise ValueError(f"{path}: bad parent count")
        n["parents"] = [take("q") for _ in range(np_)]
        n["source"], n["session"], n["action"] = text(), text(), text()
        n["step"], n["cluster"], n["layer"], n["status"], _pad = take("qiBBH")
        (n["nSpikes"], n["members"], n["nFit"], n["tFirst"], n["tLast"], n["maxShift"],
         n["meanAbsShift"]) = take("qQiqqif")
        if n["nFit"] > 0:
            nch, d, rs, nc, meth, nin = take("6i")
            if not (1 <= nch <= 1024 and 1 <= d <= 65536 and 1 <= nc <= d):
                raise ValueError(f"{path}: node {n['id']} has a bad basis geometry")
            n.update(nCh=nch, data2use=d, recShift=rs, nComp=nc, method=meth, nInputChannels=nin)
            means, evec, ea, es = [], [], [], []
            for _ch in range(nch):
                means.append(floats(d))
                evec.append(floats(d * nc).reshape(nc, d))
                ea.append(floats(d))
                es.append(floats(d))
            n["means"], n["evec"] = np.array(means), np.array(evec)
            n["evalAligned"], n["evalStored"] = np.array(ea), np.array(es)
        nodes.append(n)
    if at != len(b):
        raise ValueError(f"{path} has bytes after its last node")
    t["nodes"] = nodes
    return t


# ── fitting ────────────────────────────────────────────────────────────────

def fit_pca(X, n_comp):
    """core::fitPca on X (n, D, nCh) float64: per channel the mean, the n_comp leading eigenvectors
    of the covariance (n - 1), each signed so its largest-magnitude entry is positive, and every
    eigenvalue, descending.  Returns means (nCh, D), evec (nCh, n_comp, D), evals (nCh, D)."""
    n, D, nch = X.shape
    n_comp = min(n_comp, D)
    means = X.sum(axis=0) / n                         # (D, nCh)
    out_m, out_v, out_e = np.empty((nch, D)), np.empty((nch, n_comp, D)), np.empty((nch, D))
    for ch in range(nch):
        x = X[:, :, ch] - means[:, ch]
        w, V = np.linalg.eigh(x.T @ x / (n - 1))
        w, V = w[::-1], V[:, ::-1]
        for k in range(n_comp):
            v = V[:, k]
            out_v[ch, k] = -v if v[int(np.argmax(np.abs(v)))] < 0 else v
        out_m[ch], out_e[ch] = means[:, ch], w
    return out_m, out_v, out_e


def fit_node(spk, rows, times=None, *, n_comp=3, rec_shift=0, data2use=0, max_shift=4, align_channels=2,
             max_spikes=3000, method=0, n_input_channels=0):
    """pcatree::fitNode: the node of `rows` (ascending) of `spk` (n, nSamples, nChannels int16),
    fitted on at most `max_spikes` of them evenly through the rows, each shifted first by up to
    `max_shift` samples to match (least squares) the mean of them all on the cluster's
    `align_channels` largest channels, twice; a sample shifted past the record's end takes the
    record's edge value.  Returns the node's fields but its identity (id, parents, source, session,
    action, step, cluster, layer, status).  ValueError with fewer than 2 spikes or a bad window."""
    _, ns, nch = spk.shape
    rows = np.asarray(rows, np.int64)
    if ns < 1 or nch < 1:
        raise ValueError("no record geometry")
    if rows.size < 2:
        raise ValueError("a node needs at least 2 spikes")
    D = data2use if data2use > 0 else ns
    if rec_shift < 0 or rec_shift + D > ns:
        raise ValueError("the window does not fit the records")
    node = {"nSpikes": int(rows.size), "members": members_hash(rows), "tFirst": 0, "tLast": 0}
    if times is not None and len(times):
        inside = rows[(rows >= 0) & (rows < len(times))]
        t = np.asarray(times)[inside]
        node["tFirst"] = int(t.min()) if t.size else _I64_MAX
        node["tLast"] = int(t.max()) if t.size else _I64_MIN
    n = min(rows.size, max(2, max_spikes))
    pick = rows[(np.arange(n, dtype=np.int64) * rows.size) // n]
    rec = np.asarray(spk[pick], np.float64)            # (n, nSamples, nChannels)
    ii = np.arange(n)[:, None]
    win = rec_shift + np.arange(D)

    def at(shift):                                      # (n, D, nCh): each spike's window, shifted
        return rec[ii, np.clip(win[None, :] + np.asarray(shift)[..., None], 0, ns - 1), :]

    shift = np.zeros(n, np.int64)
    m = max(0, int(max_shift))
    if m > 0:
        for _pass in range(2):
            tmpl = at(shift).sum(axis=0) / n             # (D, nCh)
            ptp = tmpl.max(axis=0) - tmpl.min(axis=0)
            chans = sorted(range(nch), key=lambda c: (-ptp[c], c))[:min(max(align_channels, 1), nch)]
            best = np.full(n, np.finfo(np.float64).max)
            best_shift = np.zeros(n, np.int64)
            for d in range(-m, m + 1):
                r = at(np.full(n, d))[:, :, chans] - tmpl[:, chans]
                e = (r * r).sum(axis=(1, 2))
                take = (e < best - 1e-9) | ((np.abs(e - best) <= 1e-9) & (abs(d) < np.abs(best_shift)))
                best = np.where(take, e, best)
                best_shift = np.where(take, d, best_shift)
            shift = best_shift
    means, evec, ea = fit_pca(at(shift), n_comp)
    _, _, es = fit_pca(at(np.zeros(n, np.int64)), 1)
    node.update(nFit=int(n), maxShift=m, meanAbsShift=float(np.float32(np.abs(shift).sum() / n)),
                nCh=nch, data2use=D, recShift=rec_shift, nComp=min(n_comp, D), method=int(method),
                nInputChannels=int(n_input_channels),
                means=means.astype(np.float32), evec=evec.astype(np.float32),
                evalAligned=ea.astype(np.float32), evalStored=es.astype(np.float32))
    return node


# ── a pipeline step's nodes ────────────────────────────────────────────────

def _groups(ids):
    """{cluster: its rows, ascending}."""
    order = np.argsort(ids, kind="stable")
    u, start = np.unique(ids[order], return_index=True)
    return {int(c): rows for c, rows in zip(u, np.split(order, start[1:]))}


def _window(base, elec, method, nch, ns):
    """The window and components of the .clu space's .pca when it fits the records (as Klusters): the
    method's own .pca, else its waveform token's (stderiv_C5 for stderiv_C5_D34), else the untagged one;
    (rec_shift, data2use, n_comp, method, n_input_channels); else the whole record, 3 components."""
    try:
        from . import fiber_pca
    except ImportError:
        import fiber_pca
    toks = [method]
    if nio.waveform_token(method) != method:
        toks.append(nio.waveform_token(method))          # a _D token's basis may be its waveform token's
    for p in [nio.session_path(base, "pca", elec, variant=t) for t in toks] + [nio.session_path(base, "pca", elec)]:
        if not os.path.exists(p):
            continue
        try:
            b = fiber_pca.read_pcad(p)
        except (OSError, ValueError):
            continue
        if b["nCh"] == nch and b["recShift"] >= 0 and b["recShift"] + b["data2use"] <= ns:
            return b["recShift"], b["data2use"], b["nComp"], b["method"], b["nInputChannels"]
    return 0, ns, 3, 0, 0


def record_stage(base, elec, nch, *, method, in_tag, out_tag, action, step=-1, log=print):
    """Add the nodes of one pipeline step (`in_tag` -> `out_tag`, stage tags of the .clu of `method`)
    to the `in_tag` stage's tree and write it as the `out_tag` stage's .pct.  Returns that path, or
    None with the reason logged when nothing was recorded:
      - the step changed its input in place (in == out: the clustering before it is gone);
      - the two .clu hold different spike counts, or the .spk is not theirs;
      - the out stage's .pct exists and cannot be read (it is left as it is)."""
    pre = "fiber-pcatree: "
    if in_tag == out_tag:
        log(pre + f"{action}: in and out are the same stage ({out_tag or 'base'}); nothing recorded")
        return None
    cin = nio.session_path(base, "clu", elec, variant=method, tag=in_tag)
    cout = nio.session_path(base, "clu", elec, variant=method, tag=out_tag)
    pout = path_for_clu(cout)
    if not os.path.exists(cout):
        log(pre + f"{action}: no {os.path.basename(cout)}; nothing recorded")
        return None
    _, b = nio.read_clu_file(cout)
    if os.path.exists(cin):
        _, a = nio.read_clu_file(cin)
    elif not in_tag:
        # A step with no `in:` (fiber-session) starts from no clustering: all its spikes are one cluster,
        # ROOT, and every cluster it makes is a node from ROOT.
        a = np.zeros_like(b)
        log(pre + f"{action}: no clustering before this step; its clusters are nodes from ROOT")
    else:
        log(pre + f"{action}: no {os.path.basename(cin)}; nothing recorded")
        return None
    if a.size != b.size:
        log(pre + f"{action}: {os.path.basename(cin)} has {a.size:,} spikes, {os.path.basename(cout)} "
            f"{b.size:,}; nothing recorded")
        return None
    r = nio.resolve(base, "spk", elec, method)
    size = os.path.getsize(r.path) if r.found else 0
    if a.size < 2 or not r.found or size % (2 * a.size * nch):
        log(pre + f"{action}: no .spk of these {a.size:,} spikes and {nch} channels; nothing recorded")
        return None
    ns = size // (2 * a.size * nch)
    spk = nio.open_spk_file(r.path, ns, nch)
    times = None
    try:
        times = nio.read_res(base, elec)
        if len(times) != a.size:
            times = None
    except (OSError, ValueError):
        times = None
    rs, d, nc, tmeth, nin = _window(base, elec, method, nch, ns)

    def fresh():
        return new_tree(method, elec, nch, ns)

    if os.path.exists(pout):
        try:
            read(pout)
        except ValueError as e:
            log(pre + f"{action}: {e}; it is left as it is, nothing recorded")
            return None
    tree, pin = fresh(), path_for_clu(cin)
    if os.path.exists(pin) and os.path.exists(cin):
        try:
            t = read(pin)
            if (t["method"], t["nChannels"], t["nSamples"]) == (method, nch, ns):
                tree = t
            else:
                log(pre + f"{os.path.basename(pin)} is of another space; a new tree is started")
        except ValueError as e:
            log(pre + f"{e}; a new tree is started")

    nodes = tree["nodes"]
    known = {}                                        # members -> the newest kept node, else newest
    for n in nodes:
        if n["status"] == 0 or n["members"] not in known:
            known[n["members"]] = n["id"]
    fitted = 0
    # the fits are independent (a node's identity -- id, parents -- needs only its members' hash), so
    # they run in threads while the walk below goes on; the nodes are filled in, in order, before the write
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=max(1, min(16, os.cpu_count() or 1)))
    pending = []                                      # (index in nodes, identity, future)

    def add(rows, *, parents, act, session, stp, cluster, shift=4, most=3000):
        nonlocal fitted
        fut = pool.submit(fit_node, spk, rows, times, n_comp=nc, rec_shift=rs, data2use=d, max_shift=shift,
                          max_spikes=most, method=tmeth, n_input_channels=nin)
        ident = dict(id=next_id(tree), parents=list(parents), source="fiber-kit", session=session, action=act,
                     step=int(stp), cluster=int(cluster), layer=0, status=0)
        nodes.append(ident)                           # a placeholder that holds the id for next_id
        pending.append((len(nodes) - 1, ident, fut))
        known[members_hash(rows)] = ident["id"]
        fitted += 1
        return ident["id"]

    root = next((n["id"] for n in nodes if n["action"] == "ROOT"), None)
    if root is None:
        root = add(np.arange(a.size), parents=(), act="ROOT", session=in_tag, stp=-1, cluster=-1, shift=0,
                   most=_ALL_SPIKES)
    gin, gout = _groups(a), _groups(b)
    hin = {}
    opened = made = 0
    for c, rows in sorted(gout.items()):
        if c <= 1 or rows.size < 2:
            continue                                  # noise and artifact bins make no nodes
        if members_hash(rows) in known:
            continue                                  # the same members as a node: no step changed it
        src, cnt = np.unique(a[rows], return_counts=True)
        if src.size == 1 and cnt[0] == gin[int(src[0])].size:
            continue                                  # an in cluster as it was, renamed or not
        parents = []
        for s in [int(s) for _, s in sorted(zip(-cnt, src))]:
            if s <= 1 or gin[s].size < 2:
                continue
            h = hin.setdefault(s, members_hash(gin[s]))
            if h not in known:
                add(gin[s], parents=(root,), act="OPEN", session=in_tag, stp=step, cluster=s)
                opened += 1
            parents.append(known[h])
        add(rows, parents=parents or (root,), act=action, session=out_tag, stp=step, cluster=c)
        made += 1
    try:
        for i, ident, fut in pending:
            x = fut.result()
            x.update(ident)
            nodes[i] = x
    finally:
        pool.shutdown(cancel_futures=True)
    write(pout, tree)
    log(pre + f"{os.path.basename(pout)}: {made} new node(s) for {action}, {opened} OPEN, "
        f"{len(nodes)} in the tree")
    return pout


# ── command line ───────────────────────────────────────────────────────────

def _show(path):
    t = read(path)
    print(f"{path}: {t['method']}, group {t['group']}, {t['nChannels']} x {t['nSamples']}, {len(t['nodes'])} nodes")
    for n in t["nodes"]:
        basis = (f"{n['nFit']} fitted, window {n['recShift']}+{n['data2use']}, {n['nComp']} comp, "
                 f"shift {n['meanAbsShift']:.2f}/{n['maxShift']}") if n["nFit"] > 0 else "alias"
        print(f"  {n['id']:>5}  {n['action']:<16} cluster {n['cluster']:>5}  {n['nSpikes']:>8} spikes  "
              f"<- {n['parents']}  {n['source']}:{n['session']}  {basis}{'  (undone)' if n['status'] else ''}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fiber-pcatree", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="add one pipeline step's nodes and write its out stage's .pct")
    r.add_argument("session")
    r.add_argument("elec", type=int)
    r.add_argument("--method", default="stderiv", help="the .clu's method token")
    r.add_argument("--in", dest="in_tag", default="", help="the step's in stage ('' = the base .clu)")
    r.add_argument("--out", dest="out_tag", required=True, help="the step's out stage")
    r.add_argument("--action", default="fiber-step", help="the step's stage name (node action)")
    r.add_argument("--step", type=int, default=-1, help="the step's number in its plan")
    s = sub.add_parser("show", help="list a .pct's nodes")
    s.add_argument("file")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        try:
            _show(a.file)
        except (OSError, ValueError) as e:
            print(f"fiber-pcatree: {e}", file=sys.stderr)
            return 1
        return 0
    try:
        from . import session_yaml as sy
    except ImportError:
        import session_yaml as sy
    cfg = sy.resolve_session_params(a.session, a.elec, verbose=False, require=("nchan",))
    record_stage(cfg["base"], a.elec, int(cfg["nchan"]), method=a.method, in_tag=a.in_tag, out_tag=a.out_tag,
                 action=a.action, step=a.step, log=lambda m: print(m, file=sys.stderr, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
