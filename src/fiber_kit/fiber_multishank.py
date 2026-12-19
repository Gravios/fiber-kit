#!/usr/bin/env python3
"""fiber-session-multishank -- sort several spike groups (shanks) TOGETHER as one new spike group.

A unit between two shanks leaves a third of its amplitude or so on the neighbour (0312, probe 0:
claude/inter-shank-derivative-2026-12-03.md); sorted shank by shank that footprint is thrown away.
This builds a SUPER GROUP from the chosen groups and runs fiber-session on it:

  1. a new spikeDetection.channelGroups entry in the session YAML, numbered above the highest one
     (or --group N): the groups' channels concatenated in the order given, their nSamples /
     peakSampleIndex / nFeatures (which must agree), probeId (when they share one), and an
     sdiffPairs pattern made of each group's own pattern shifted to its block (order 5 sets and
     order 6 expressions combine; order 4 partner maps do not -- one root per group -- so the entry
     then has none and fiber-session cannot whiten from the .fil: give --whiten-source spk/nst).
     The YAML is edited as text (comments and layout kept) and kept only when it reads back as the
     old groups unchanged plus the new one last; it is backed up once to <yaml>.pre-multishank.  An existing group with the same channels is reused.
  2. <base>.res.<N>: the groups' spike times merged.  A spike with a larger spike of ANOTHER group
     within --tol-ms (0.3) is a copy of it and is dropped (troughs on each spike's own group's
     channels, the .fil window; strongest first); two spikes of one group are never merged.  <base>.multishank.<N>.tsv records, per super
     row, the source group and row and how many copies were merged into it.
  3. <base>.spk.<v>.<N> for every waveform variant asked for (--variants; default: standard and the
     method's waveform space), cut from the .fil at the merged times -- standard is the .fil window;
     a stderiv variant applies EACH GROUP'S OWN transform to its block of channels
     (fiber_stderiv.space_transform with that group's sdiffPairs), so every block is exactly what
     that shank's extraction would have produced at those times.
  4. <base>.pca.<v>.<N> and <base>.fet.<v>.<N>: when every source group has a .pca for the variant,
     the super basis is their bases stacked channel block by channel block (the same recShift /
     data2use, checked) -- the super group's features ARE the shanks' features; otherwise a
     per-channel PCA (fiber_pca.fit_basis, nFeatures components) is fitted on the super windows.
     The last .fet column is the spike time, as ndm_pca writes it.
  5. fiber-session <session> <N> --method <method> [the arguments after --], unless --prepare-only.

Nothing of the source groups is changed.  The new group is an ordinary group from then on: any
plan step (fk run <N> ...) runs on it.

    fiber-session-multishank <session> --groups 6,7 --method stderiv_C5_D34 [-- <fiber-session args>]
    fiber-session-multishank <session> --groups 5,6,7 --prepare-only
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

import numpy as np
from pathlib import Path

try:
    from . import fiber_pca as fpca
    from . import fiber_stderiv as fst
    from . import neuro_io as nio
    from . import session_yaml as sy
except ImportError:
    import fiber_pca as fpca
    import fiber_stderiv as fst
    import neuro_io as nio
    import session_yaml as sy
try:
    from .usage import UsageError
except ImportError:                                   # run as a script
    from usage import UsageError

P = "▸ fiber-session-multishank"
IND = " " * (len(P) + 3)


def log(m=""):
    print(f"{P} · {m}" if m else P, flush=True)


def det(k, v, w=13):
    print(f"{IND}{k:<{w}} {v}", flush=True)


# ── the super group's sdiffPairs ───────────────────────────────────────────────────────────────
def _shift_sets(spec, off):
    """An order 5 pattern 'a-b+c,...' with every position moved by off."""
    out = []
    for tok in str(spec).split(","):
        if not tok.strip():
            continue
        lhs, rhs = tok.strip().split("-", 1)
        out.append(f"{int(lhs) + off}-" + "+".join(str(int(m) + off) for m in rhs.split("+")))
    return ",".join(out)


def _shift_exprs(spec, off):
    """An order 6 pattern: every channel reference c<i> moved by off."""
    return re.sub(r"\bc(\d+)\b", lambda m: f"c{int(m.group(1)) + off}", str(spec))


def combined_sdiff(specs, sizes):
    """One sdiffPairs pattern for the concatenated groups, or (None, reason)."""
    if any(not s for s in specs):
        return None, "a source group has no sdiffPairs"
    orders = {fst.sdiff_spec_order(s) for s in specs}
    if len(orders) != 1:
        return None, f"the groups' patterns have different orders {sorted(orders)}"
    order = orders.pop()
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    if order == 5:
        spec = ",".join(_shift_sets(s, o) for s, o in zip(specs, offs))
        fst.parse_sdiff_sets(spec)
    elif order == 6:
        spec = ",".join(_shift_exprs(s, o) for s, o in zip(specs, offs))
        fst.check_exprs_fit(fst.parse_sdiff_exprs(spec), int(sum(sizes)))
    else:
        return None, f"order {order} partner maps have one root per group and do not combine"
    return spec, f"order {order}, the groups' patterns side by side"


# ── the YAML entry ─────────────────────────────────────────────────────────────────────────────
def _entry_text(channels, nsamp, peak, nfeat, sdiff, probe_id, groups, dash=4):
    d, k = " " * dash, " " * (dash + 2)
    lines = [f"{d}# fiber-session-multishank: groups {'+'.join(str(g) for g in groups)} sorted together",
             f"{d}- channels: [{', '.join(str(c) for c in channels)}]",
             f"{k}nSamples: {nsamp}",
             f"{k}peakSampleIndex: {peak}",
             f"{k}nFeatures: {nfeat}"]
    if sdiff:
        lines.append(f"{k}sdiffPairs: {sdiff}")
    if probe_id is not None:
        lines.append(f"{k}probeId: {probe_id}")
    return "\n".join(lines) + "\n"


def add_yaml_group(path, entry_fn, old_groups, chans):
    """Append a group after the last spikeDetection.channelGroups item; returns the new group id.  A text
    edit (comments and layout kept); the result is re-read, and kept only if every old group is unchanged
    and the new one is the last, with `chans`.  entry_fn(dash_indent) -> the entry's text."""
    text = Path(path).read_text()
    lines = text.splitlines(keepends=True)
    try:
        sd = next(i for i, l in enumerate(lines) if re.match(r"^spikeDetection\s*:\s*(#.*)?$", l))
        cg = next(i for i in range(sd + 1, len(lines)) if re.match(r"^\s+channelGroups\s*:\s*(#.*)?$", lines[i]))
        first = next(i for i in range(cg + 1, len(lines))
                     if lines[i].strip() and not lines[i].lstrip().startswith("#"))
    except StopIteration:
        raise SystemExit(f"{path}: no block-style spikeDetection.channelGroups list to add to") from None
    if not lines[first].lstrip().startswith("- "):
        raise SystemExit(f"{path}: channelGroups is not a block list ('- channels: ...'); add the group by hand")
    dash = len(lines[first]) - len(lines[first].lstrip())
    last = first
    for i in range(first + 1, len(lines)):
        s = lines[i]
        if not s.strip() or s.lstrip().startswith("#"):
            continue
        ind = len(s) - len(s.lstrip())
        if ind < dash or (ind == dash and not s.lstrip().startswith("- ")):
            break                                                  # the list is over
        last = i
    entry = entry_fn(dash)
    new = "".join(lines[:last + 1]) + entry + "".join(lines[last + 1:])
    tmp = path + ".tmp-multishank"
    with open(tmp, "w") as f:
        f.write(new)
    groups = ((sy._safe_load(tmp) or {}).get("spikeDetection") or {}).get("channelGroups") or []
    ok = (len(groups) == len(old_groups) + 1 and groups[:-1] == old_groups
          and [int(c) for c in (groups[-1] or {}).get("channels", [])] == list(chans))
    if not ok:
        os.remove(tmp)
        raise SystemExit(f"{path}: the edited YAML did not read back as the old groups plus the new one last; "
                         "it is unchanged -- add this entry by hand:\n" + entry)
    bak = path + ".pre-multishank"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    os.replace(tmp, path)
    return len(groups)


# ── spikes ─────────────────────────────────────────────────────────────────────────────────────
def cut_windows(filmm, chans, times, nsamp, tidx, batch=20000):
    """(n, nsamp + 1, len(chans)) .fil windows with ONE leading sample: [t - tidx - 1, t - tidx + nsamp)."""
    chans = np.asarray(chans, int)
    out = np.empty((len(times), nsamp + 1, len(chans)), np.int16)
    w = np.arange(-1, nsamp)
    T = filmm.shape[0]
    for b in range(0, len(times), batch):
        idx = np.clip(np.asarray(times[b:b + batch])[:, None] - tidx + w[None, :], 0, T - 1)
        out[b:b + batch] = filmm[idx][:, :, chans]
    return out


def merge_times(per_group, amps_fn, tol):
    """Merge the groups' spike times.  per_group: [(group, times)].  A spike is a copy of an event when a
    spike of ANOTHER group with a larger trough lies within tol: the larger one is kept, the copy
    dropped (strongest first).  Two spikes of the same group are never merged, however close.
    Returns (times, src_group, src_row, n_copies) -- n_copies counts the kept spike itself."""
    t = np.concatenate([np.asarray(tt, np.int64) for _, tt in per_group])
    g = np.concatenate([np.full(len(tt), gi) for gi, (_, tt) in enumerate(per_group)])
    r = np.concatenate([np.arange(len(tt)) for _, tt in per_group])
    o = np.lexsort((g, t))
    t, g, r = t[o], g[o], r[o]
    keep = np.ones(len(t), bool)
    ncop = np.ones(len(t), int)
    if len(t) < 2:
        return t, g, r, ncop
    # only spikes with a spike of another group within tol can be copies; they come in runs
    close = np.diff(t) <= tol
    near = np.zeros(len(t), bool)
    near[:-1] |= close
    near[1:] |= close
    cand = np.flatnonzero(near)
    if cand.size:
        amp = np.full(len(t), -np.inf)
        amp[cand] = amps_fn(t[cand], g[cand])
        brk = np.r_[True, np.diff(cand) > 1] | np.r_[True, np.diff(t[cand]) > tol]
        starts = np.flatnonzero(brk)
        ends = np.r_[starts[1:], cand.size]
        for a0, a1 in zip(starts, ends):
            ix = cand[a0:a1]
            if len(np.unique(g[ix])) < 2:
                continue
            kept = []
            for i in ix[np.argsort(-amp[ix], kind="stable")]:
                hit = next((k for k in kept if g[k] != g[i] and abs(t[k] - t[i]) <= tol), None)
                if hit is None:
                    kept.append(i)
                else:
                    keep[i] = False
                    ncop[hit] += 1
    return t[keep], g[keep], r[keep], ncop[keep]


def stacked_basis(bases):
    """The groups' .pca bases stacked by channel block, or None when they do not agree."""
    if not bases or any(b is None for b in bases):
        return None
    b0 = bases[0]
    if any((b["recShift"], b["data2use"], b["nComp"], b["centered"]) !=
           (b0["recShift"], b0["data2use"], b0["nComp"], b0["centered"]) for b in bases):
        return None
    return dict(recShift=b0["recShift"], data2use=b0["data2use"], nComp=b0["nComp"], centered=b0["centered"],
                method=b0.get("method", 0), means=np.concatenate([b["means"] for b in bases], 0),
                evec=np.concatenate([b["evec"] for b in bases], 0))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthru = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthru = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(prog="fiber-session-multishank", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="the session (its base path or YAML)")
    ap.add_argument("--groups", required=True, help="the spike groups to sort together, e.g. 6,7 (in channel order)")
    ap.add_argument("--group", type=int, default=None,
                    help="the new group's id (default: one above the highest in the YAML; must be that one "
                         "or an existing group with the same channels)")
    ap.add_argument("--method", default="stderiv_C5_D34",
                    help="fiber-session's --method; its waveform space is cut too (default stderiv_C5_D34)")
    ap.add_argument("--variants", default="",
                    help="waveform variants to cut, comma-separated (default: standard and the method's space)")
    ap.add_argument("--tol-ms", type=float, default=0.3,
                    help="spikes of two groups this close are one event (default 0.3 ms)")
    ap.add_argument("--prepare-only", action="store_true", help="build the group's files; do not run fiber-session")
    ap.add_argument("--force", action="store_true", help="rebuild the group's .res/.spk/.fet/.pca when they exist")
    a = ap.parse_args(argv)

    yp = sy.find_session_yaml(a.session)
    if not yp:
        raise SystemExit(f"fiber-session-multishank: no session YAML for {a.session}")
    doc = sy._safe_load(yp) or {}
    groups_yaml = (doc.get("spikeDetection") or {}).get("channelGroups") or []
    src = [int(x) for x in str(a.groups).replace(" ", "").split(",") if x]
    if len(src) < 2 or len(set(src)) != len(src):
        raise UsageError("fiber-session-multishank: --groups: two or more distinct groups")
    info = [sy.load_session(a.session, g, path=yp) for g in src]
    base = info[0]["base"]
    for k in ("nsamp", "peak", "nfeatures"):
        if len({i[k] for i in info}) != 1:
            raise SystemExit(f"fiber-session-multishank: --groups: the groups' {k} differ ({[i[k] for i in info]})")
    nsamp, peak, nfeat = info[0]["nsamp"], info[0]["peak"], info[0]["nfeatures"] or 3
    if peak is None or nsamp is None:
        raise SystemExit("fiber-session-multishank: the source groups need nSamples and peakSampleIndex")
    chans = [c for i in info for c in i["channels"]]
    if len(set(chans)) != len(chans):
        raise SystemExit("fiber-session-multishank: --groups: the groups share channels")
    sizes = [i["nchan"] for i in info]
    sdiff, why = combined_sdiff([i["sdiff_pairs"] for i in info], sizes)
    pids = {(groups_yaml[g - 1] or {}).get("probeId") for g in src}
    probe_id = pids.pop() if len(pids) == 1 else None
    log(f"{os.path.basename(base)}: groups {'+'.join(map(str, src))} -> {len(chans)} channels")
    det("sdiffPairs", f"{sdiff} ({why})" if sdiff else f"none: {why}")

    # the group: an existing one with these channels, or a new entry
    same = [i + 1 for i, g in enumerate(groups_yaml) if [int(c) for c in (g or {}).get("channels", [])] == chans]
    if same:
        N = same[0]
        if a.group is not None and a.group != N:
            raise SystemExit(f"fiber-session-multishank: --group {a.group}: group {N} already has these channels")
        det("group", f"{N} (already in {os.path.basename(yp)})")
    else:
        if a.group is not None and a.group != len(groups_yaml) + 1:
            raise SystemExit(f"fiber-session-multishank: --group {a.group}: the next free group is {len(groups_yaml) + 1}")
        N = add_yaml_group(yp, lambda dash: _entry_text(chans, nsamp, peak, nfeat, sdiff, probe_id, src, dash),
                           groups_yaml, chans)
        det("group", f"{N} added to {os.path.basename(yp)} (backup {os.path.basename(yp)}.pre-multishank)")

    spk_v = re.sub(r"_D\d+$", "", a.method)                        # the method's waveform space
    variants = [v for v in (a.variants.split(",") if a.variants else ["standard", spk_v]) if v]
    variants = list(dict.fromkeys(variants))
    res_path = nio.session_path(base, "res", N)
    outs = [res_path] + [nio.session_path(base, "spk", N, variant=v) for v in variants]
    if all(os.path.exists(p) for p in outs) and not a.force:
        det("files", f"{os.path.basename(res_path)} and the .spk exist -- kept (--force to rebuild)")
    else:
        build(a, base, src, info, N, chans, nsamp, peak, nfeat, variants, yp)

    if a.prepare_only:
        log(f"prepared group {N}; sort it with: fiber-session {a.session} {N} --method {a.method}")
        return 0
    cmd = [sys.executable, "-m", "fiber_kit.fiber_session", a.session, str(N), "--method", a.method] + passthru
    log("running " + " ".join(cmd[2:]))
    return subprocess.call(cmd)


def build(a, base, src, info, N, chans, nsamp, peak, nfeat, variants, yp):
    ntotal = info[0]["ntotal"]
    sr = info[0]["sr"] or 32552.0
    filp = f"{base}.fil"
    if not os.path.exists(filp):
        raise SystemExit(f"{filp}: the windows are cut from the .fil")
    filmm = nio.open_signal(filp, ntotal)
    tidx = int(peak) - 1                                           # fiber_realign.timestamp_index
    per = []
    for g, i in zip(src, info):
        t = np.asarray(nio.read_res(base, g), np.int64)
        per.append((g, t))
        det(f"group {g}", f"{len(t):,} spikes, channels {i['channels'][0]}..{i['channels'][-1]}")
    blocks = np.concatenate([[0], np.cumsum([i["nchan"] for i in info])]).astype(int)

    def amps(t, gi):                                               # trough on its own group's channels
        out = np.empty(len(t))
        for k in range(len(src)):
            m = np.flatnonzero(gi == k)
            if not m.size:
                continue
            ch = info[k]["channels"]
            for b in range(0, m.size, 50000):
                mm = m[b:b + 50000]
                W = cut_windows(filmm, ch, t[mm], nsamp, tidx)[:, 1:, :].astype(np.float32)
                c0 = max(0, tidx - 3)
                out[mm] = -(W[:, c0:tidx + 4, :] - np.median(W, axis=1, keepdims=True)).min((1, 2))
        return out
    tol = int(round(a.tol_ms * 1e-3 * sr))
    t, g, r, nm = merge_times(per, amps, tol)
    if not len(t):
        raise SystemExit("fiber-session-multishank: the groups have no spikes")
    nsrc = sum(len(tt) for _, tt in per)
    det("merged", f"{len(t):,} spikes ({nsrc - len(t):,} copies of a larger spike on another group within "
                  f"{a.tol_ms:g} ms dropped; {int((nm > 1).sum()):,} spikes seen on more than one group)")
    nio.write_res_file(nio.session_path(base, "res", N), t)
    np.savetxt(f"{base}.multishank.{N}.tsv",
               np.c_[np.arange(len(t)), t, np.asarray(src)[g], r, nm].astype(np.int64), fmt="%d", delimiter="\t",
               header="row\ttime\tgroup\tsource_row\tcopies", comments="")

    for v in variants:
        tf = []
        for i in info:
            try:
                tf.append(fst.space_transform(v, i["sdiff_pairs"]))
            except ValueError as e:
                raise SystemExit(f"fiber-session-multishank: variant {v!r}: {e}") from None
        path = nio.session_path(base, "spk", N, variant=v)
        tmp = path + ".tmp-multishank"
        mm = np.memmap(tmp, np.int16, "w+", shape=(len(t), nsamp, len(chans)))
        for b in range(0, len(t), 50000):
            raw = cut_windows(filmm, chans, t[b:b + 50000], nsamp, tidx)
            for k, f_ in enumerate(tf):
                blk = raw[:, :, blocks[k]:blocks[k + 1]]
                mm[b:b + 50000, :, blocks[k]:blocks[k + 1]] = blk[:, 1:, :] if f_ is None else \
                    np.clip(np.rint(f_(blk)), -32768, 32767).astype(np.int16)
        mm.flush()
        del mm
        os.replace(tmp, path)
        mm = nio.open_spk_file(path, nsamp, len(chans))
        det("spk", f"{os.path.basename(path)}  ({fst.space_label(v, info[0]['sdiff_pairs'])}, per group)")

        # features: the groups' own bases stacked, or a PCA fitted on the super windows
        bases = []
        for gsrc in src:
            r_ = nio.resolve_input(base, "pca", gsrc, [v])
            b_ = fpca.read_pcad(r_.path) if r_.found and r_.variant == v else None
            bases.append(b_ if b_ is not None and b_["nCh"] == info[len(bases)]["nchan"] else None)
        basis = stacked_basis(bases)
        how = "the groups' bases stacked"
        if basis is None:
            data2use = nsamp
            rng = np.random.default_rng(0)
            fit_rows = np.sort(rng.choice(len(t), min(len(t), 50000), replace=False))
            means, evec = fpca.fit_basis(fpca.extract_windows(mm[fit_rows], 0, data2use), nComp=int(nfeat))
            basis = dict(recShift=0, data2use=data2use, nComp=int(nfeat), centered=1, method=0,
                         means=means, evec=evec)
            how = f"fitted here ({int(nfeat)} components per channel; a source group has no matching .pca)"
        fpca.write_pcad(nio.session_path(base, "pca", N, variant=v), basis["means"], basis["evec"],
                        basis["recShift"], centered=basis["centered"], method=basis.get("method", 0))
        fet = np.empty((len(t), len(chans) * basis["nComp"] + 1), np.int64)
        for b in range(0, len(t), 50000):
            w = fpca.extract_windows(mm[b:b + 50000], basis["recShift"], basis["data2use"])
            fet[b:b + 50000, :-1] = fst._round_half_away(fpca.project(w, basis)).astype(np.int64)
        fet[:, -1] = t
        nio.write_fet(base, N, fet, variant=v)
        det("fet/pca", f"{os.path.basename(nio.session_path(base, 'fet', N, variant=v))} -- {how}")
        del mm


if __name__ == "__main__":
    sys.exit(main())
