#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  fk_files.py — the stage files of a session, for `fk ls`, `fk copy`, `fk diff` and `fk clean`.
#
#  A stage of a sort is a tag after the group in the file names (docs/files.md):
#
#      <base>.<type>[.<method>].<group>[.<tag>][.<suffix>...]
#
#  scan() reads them from the session folder and, in a databank `units` session, the
#  units/probe_*/spk_group_* folders.  The cluster triplet of a stage is its .clu, .clc
#  and .clp; the stage's own per-row files (.res, .rsf, .spk, .fet, .spkx), its collision record (.eap, .spkc, .spkr, .fetr) and its
#  cluster information and curation log (.cli, .cur) belong with it.
#
#    fk ls [-g G ...]                    the stages of each group: spikes, clusters, hierarchy, age
#    fk copy OLD NEW [-g G ...]          the triplet of OLD (with its per-row files and collision record) under NEW
#    fk diff A B -g G                    which clusters of A were kept, merged, split, moved to noise in B
#    fk clean TAG ... [-g G ...] --yes   delete a stage's files (the curated sort is kept unless --force)
#    fk upgrade [FILE ...] [-n]          rewrite .npz files that hold pickles without them (npz_safe.py)
# ─────────────────────────────────────────────────────────────────────────────
import glob
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass

import numpy as np

try:
    from . import neuro_io as nio
    from . import npz_safe
except ImportError:                                   # script / direct execution
    import neuro_io as nio
    import npz_safe

TRIPLET = ("clu", "clc", "clp")
# what belongs with a stage's triplet, in whatever method: the rows a stage added, and its collision record (the .eap has no
# method, the .spkc/.spkr/.fetr are in the waveform spaces, not the sort's).  Klusters reads the group's base .eap for a
# stage without one of its own, which is another sort's.
WITH = ("cli", "cur", "res", "rsf", "spk", "fet", "spkx", "eap", "spkc", "spkr", "fetr")
# trailing words that are not a stage: a backup or a temporary copy of an untagged file
NOT_A_TAG = {"bak", "tmp", "old", "stalebkp", "chunkshield", "pending", "fk-backup"}
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")   # Klusters reads '.' as a field separator


class FilesError(ValueError):
    """A stage, group or file the command cannot use."""


@dataclass
class SFile:
    path: str
    type: str
    method: str
    group: int
    tag: str
    suffix: str          # what follows the tag ('' for the stage's own file; 'tsv', 'clusters.npz', 'bak', ...)

    @property
    def name(self):
        return os.path.basename(self.path)


def session_base(session=None, lineage=""):
    """The base the commands work on: --session (a path without extension; default <cwd>/<name of
    cwd>, as fk run), with --lineage's codes appended (<session>-<codes>)."""
    if session is None:
        cwd = os.getcwd()
        session = os.path.join(cwd, os.path.basename(cwd))
    s = str(session)
    for ext in (".yaml", ".yml", ".xml"):
        if s.endswith(ext):
            s = s[:-len(ext)]
    try:
        return nio.with_lineage(s, lineage)
    except ValueError as e:
        raise FilesError(str(e)) from None


def parse_name(rest):
    """(type, method, group, tag, suffix) of a file name without its base and the dot after it, or None
    when it has no group."""
    f = rest.split(".")
    if len(f) < 2 or not f[0]:
        return None
    k = next((i for i in range(1, len(f)) if f[i].isdigit()), None)
    if k is None:
        return None
    after = f[k + 1:]
    tag = after[0] if after and after[0] not in NOT_A_TAG else ""
    suffix = ".".join(after[1:] if tag else after)
    return f[0], ".".join(f[1:k]), int(f[k]), tag, suffix


def scan(base):
    """Every per-group file of the base: [SFile], in the session folder and the databank folders."""
    d, bn = os.path.split(os.path.abspath(base))
    dirs = [d] + sorted(glob.glob(os.path.join(glob.escape(d), "units", "probe_*", "spk_group_*")))
    out = []
    for dd in dirs:
        try:
            names = os.listdir(dd)
        except OSError:
            continue
        for n in names:
            if not n.startswith(bn + "."):
                continue
            p = parse_name(n[len(bn) + 1:])
            if p and os.path.isfile(os.path.join(dd, n)):
                out.append(SFile(os.path.join(dd, n), *p))
    return out


def stage_files(files, tag, groups=None, method=None, types=None, own=True):
    """The files of stage `tag`, of the given groups / method / types; own=True leaves out reports and
    sidecars (files with a suffix)."""
    return [f for f in files if f.tag == tag and (not own or not f.suffix)
            and (not groups or f.group in groups) and (method is None or f.method == method)
            and (types is None or f.type in types)]


def tags_of(files, group=None):
    return sorted({f.tag for f in files if f.type == "clu" and not f.suffix and (group is None or f.group == group)})


def _curated(base, group):
    try:
        from .fiber_rounds import lineage_curated
    except ImportError:
        try:
            from fiber_rounds import lineage_curated
        except ImportError:
            return None
    try:
        p = lineage_curated(base, group)
    except Exception:                                  # noqa: BLE001 - an unreadable .lineage is not fatal here
        return None
    return os.path.abspath(p) if p else None


def _mb(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.1f} kB"


def _when(t):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t))


def _read_ids(path):
    return nio.read_clu_file(path)[1]


# ── fk ls ────────────────────────────────────────────────────────────────────
def stage_rows(base, groups=(), method=None):
    """One dict per stage .clu: group, method, stage, spikes, clusters, kept, tree, reports, curated, path,
    modified (ISO)."""
    files = scan(base)
    clus = [f for f in files if f.type == "clu" and not f.suffix and (not groups or f.group in groups)
            and (method is None or f.method == method)]
    have = {(f.type, f.method, f.group, f.tag) for f in files if not f.suffix}
    nrep = {}
    for f in files:
        if f.suffix and f.tag:
            nrep[(f.group, f.tag)] = nrep.get((f.group, f.tag), 0) + 1
    rows = []
    for g in sorted({f.group for f in clus}):
        cur = _curated(base, g)
        for f in sorted((x for x in clus if x.group == g), key=lambda x: os.path.getmtime(x.path)):
            try:
                ids = _read_ids(f.path)
                n, k, kept = int(ids.size), int(np.unique(ids).size), int(np.unique(ids[ids > 1]).size)
            except (OSError, ValueError):
                n = k = kept = -1
            rows.append(dict(group=g, method=f.method, stage=f.tag, spikes=n, clusters=k, kept=kept,
                             tree=("clc", f.method, g, f.tag) in have and ("clp", f.method, g, f.tag) in have,
                             reports=nrep.get((g, f.tag), 0) if f.tag else 0,
                             curated=cur == os.path.abspath(f.path), path=os.path.abspath(f.path),
                             modified=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(f.path)))))
    return rows


def cmd_ls(base, groups=(), method=None, out=None, as_json=False):
    out = out or sys.stdout
    rows = stage_rows(base, groups, method)
    if as_json:
        out.write(json.dumps(rows, indent=1) + "\n")
        return 0 if rows else 1
    out.write(f"session base: {base}\n")
    if not rows:
        out.write("no .clu files" + (f" for group(s) {', '.join(map(str, groups))}" if groups else "") + "\n")
        return 1
    table = [[str(r["group"]), r["method"] or "-", (r["stage"] or "(no stage)") + (" *" if r["curated"] else ""),
              f"{r['spikes']:,}", str(r["clusters"]), str(r["kept"]), "clc" if r["tree"] else "",
              str(r["reports"]) if r["stage"] else "", r["modified"].replace("T", " ")[:16]] for r in rows]
    head = ["group", "method", "stage", "spikes", "clusters", "kept", "tree", "reports", "modified"]
    w = [max(len(h), *(len(r[i]) for r in table)) for i, h in enumerate(head)]
    out.write("  ".join(h.ljust(w[i]) for i, h in enumerate(head)).rstrip() + "\n")
    for r in table:
        out.write("  ".join(c.rjust(w[i]) if i in (3, 4, 5, 7) else c.ljust(w[i]) for i, c in enumerate(r)).rstrip() + "\n")
    out.write("kept = clusters other than 0 and 1; tree = .clc/.clp beside it; * = the curated sort in the .lineage\n")
    return 0


def group_rows(base):
    """One dict per group with stages: group, stages, methods."""
    files = scan(base)
    out = []
    for g in sorted({f.group for f in files}):
        st = sorted({f.tag for f in files if f.group == g and f.type == "clu" and not f.suffix})
        out.append(dict(group=g, stages=st, methods=sorted({f.method for f in files if f.group == g and f.method})))
    return out


# ── fk copy ──────────────────────────────────────────────────────────────────
def cmd_copy(base, old, new, groups=(), method=None, triplet_only=False, everything=False, dry_run=False,
             force=False, out=sys.stdout):
    if not TAG_RE.match(new or ""):
        raise FilesError(f"new stage name {new!r}: letters, digits, '_' and '-' only (Klusters reads '.' as a separator)")
    if new == old:
        raise FilesError("the new name is the old one")
    files = scan(base)
    types = TRIPLET if triplet_only else TRIPLET + WITH
    # --method chooses the sort (.clu/.clc/.clp); the files that go with it are in other methods, or in none
    src = [f for f in stage_files(files, old, groups, None, None if everything else types, own=not everything)
           if method is None or f.method == method or f.type not in TRIPLET]
    clu_groups = sorted({(f.method, f.group) for f in src if f.type == "clu" and not f.suffix})
    if not clu_groups:
        known = tags_of(files)
        raise FilesError(f"no .clu of stage {old!r}" + (f" in group(s) {', '.join(map(str, groups))}" if groups else "")
                         + (f" (method {method})" if method else "") + "; stages here: "
                         + (", ".join(known) if known else "none"))
    src = [f for f in src if (f.method, f.group) in clu_groups or f.type not in TRIPLET]
    src = [f for f in src if f.group in {g for _, g in clu_groups}]
    plan = []
    for f in src:
        d = os.path.dirname(f.path)
        bn = os.path.basename(base)
        name = ".".join(x for x in (bn, f.type, f.method, str(f.group), new, f.suffix) if x)
        plan.append((f, os.path.join(d, name)))
    clash = [dst for _, dst in plan if os.path.exists(dst)]
    if clash and not force:
        raise FilesError(f"{len(clash)} file(s) of stage {new!r} exist already (--force to overwrite): "
                         + ", ".join(os.path.basename(c) for c in clash[:5]) + (" ..." if len(clash) > 5 else ""))
    total = sum(os.path.getsize(f.path) for f, _ in plan)
    for f, dst in plan:
        out.write(f"{'would copy' if dry_run else 'copy'} {f.name} -> {os.path.basename(dst)}\n")
        if not dry_run:
            tmp = dst + ".fk-copy.tmp"
            shutil.copy2(f.path, tmp)
            os.replace(tmp, dst)
    out.write(f"{'would copy' if dry_run else 'copied'} {len(plan)} file(s), {_mb(total)}: stage {old} -> {new}, "
              f"group(s) {', '.join(str(g) for g in sorted({g for _, g in clu_groups}))}\n")
    return 0


# ── fk diff ──────────────────────────────────────────────────────────────────
def ari(a, b):
    """Adjusted Rand index of two labelings."""
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    n = a.size
    if n < 2:
        return 1.0
    m = np.zeros((ia.max() + 1, ib.max() + 1), np.int64)
    np.add.at(m, (ia, ib), 1)

    def c2(x):
        x = np.asarray(x, np.float64)
        return (x * (x - 1) / 2).sum()
    s, sa, sb, tot = c2(m), c2(m.sum(1)), c2(m.sum(0)), n * (n - 1) / 2
    exp = sa * sb / tot
    den = (sa + sb) / 2 - exp
    return 1.0 if den == 0 else float((s - exp) / den)


def _find_clu(files, base, tag, group, method):
    if os.path.sep in tag or os.path.isfile(tag):
        if not os.path.isfile(tag):
            raise FilesError(f"{tag}: no such file")
        return tag
    c = stage_files(files, "" if tag in ("-", "(no stage)") else tag, {group}, method, ("clu",))
    if not c:
        raise FilesError(f"no .clu of stage {tag!r} in group {group}; stages there: "
                         + (", ".join(tags_of(files, group)) or "none"))
    if len(c) > 1:
        raise FilesError(f"stage {tag!r} of group {group} has a .clu in several methods ("
                         + ", ".join(f.method or "-" for f in c) + "): give --method")
    return c[0].path


def diff_table(a, b, keep=0.95, part=0.2):
    """For each cluster of a: (id, n, [(b id, share of a), ...] in falling share), and the summary
    counts."""
    rows = []
    ua = np.unique(a)
    order = np.argsort(a, kind="stable")
    bounds = np.searchsorted(a[order], ua)
    bounds = np.r_[bounds, a.size]
    target_of = {}
    for i, c in enumerate(ua):
        sel = b[order[bounds[i]:bounds[i + 1]]]
        ids, cnt = np.unique(sel, return_counts=True)
        o = np.argsort(-cnt)
        shares = [(int(ids[j]), cnt[j] / sel.size) for j in o]
        rows.append((int(c), int(sel.size), shares))
        target_of[int(c)] = shares[0][0]
    sizes_b = dict(zip(*np.unique(b, return_counts=True)))
    into = {}
    for c, t in target_of.items():
        if c > 1:
            into.setdefault(t, []).append(c)
    kinds = {}
    for c, n, shares in rows:
        t, s = shares[0]
        if c <= 1:
            k = "noise"
        elif t <= 1 and s >= 0.5:
            k = "to noise"
        elif len(into.get(t, [])) > 1:
            k = "merged"
        elif len(shares) > 1 and shares[1][1] >= part and shares[1][0] > 1:
            k = "split"
        elif s >= keep and int(sizes_b.get(t, 0)) and n * s / sizes_b[t] >= keep:
            k = "kept"
        else:
            k = "changed"
        kinds[c] = k
    return rows, kinds, into


def cmd_diff(base, a_tag, b_tag, group, method=None, show_all=False, out=sys.stdout):
    files = scan(base)
    pa, pb = _find_clu(files, base, a_tag, group, method), _find_clu(files, base, b_tag, group, method)
    a, b = _read_ids(pa), _read_ids(pb)
    if a.size != b.size:
        raise FilesError(f"{os.path.basename(pa)} labels {a.size:,} spikes and {os.path.basename(pb)} {b.size:,}: "
                         "not the same spikes, so there is nothing to compare row by row")
    rows, kinds, into = diff_table(a, b)
    moved = int((a != b).sum())
    out.write(f"A {os.path.basename(pa)}\nB {os.path.basename(pb)}\n")
    out.write(f"{a.size:,} spikes; {np.unique(a).size} -> {np.unique(b).size} clusters; ARI {ari(a, b):.4f}; "
              f"{moved:,} spikes change id ({100.0 * moved / max(a.size, 1):.1f} %)\n")
    cnt = {}
    for k in kinds.values():
        cnt[k] = cnt.get(k, 0) + 1
    out.write("clusters of A: " + ", ".join(f"{cnt[k]} {k}" for k in ("kept", "merged", "split", "changed", "to noise", "noise")
                                            if k in cnt) + "\n")
    n0a, n0b = int((a <= 1).sum()), int((b <= 1).sum())
    out.write(f"noise (0 and 1): {n0a:,} -> {n0b:,} spikes\n")
    merges = {t: cs for t, cs in into.items() if len(cs) > 1}
    if merges:
        out.write("merged in B:\n")
        for t in sorted(merges):
            out.write(f"  B {t} <- A " + " + ".join(str(c) for c in sorted(merges[t])) + "\n")
    out.write(f"{'cluster':>8s} {'spikes':>9s}  {'kind':<9s} where its spikes are in B (share)\n")
    for c, n, shares in rows:
        k = kinds[c]
        if k == "kept" and not show_all:
            continue
        where = ", ".join(f"{t}:{s:.2f}" for t, s in shares[:4]) + (" ..." if len(shares) > 4 else "")
        out.write(f"{c:>8d} {n:>9,d}  {k:<9s} {where}\n")
    if not show_all and cnt.get("kept"):
        out.write(f"({cnt['kept']} kept clusters not listed: --all)\n")
    return 0


# ── fk clean ─────────────────────────────────────────────────────────────────
def cmd_clean(base, tags, groups=(), method=None, yes=False, dry_run=False, force=False, ask=None, out=sys.stdout):
    files = scan(base)
    bad = [t for t in tags if not TAG_RE.match(t)]
    if bad:
        raise FilesError(f"not a stage name: {', '.join(bad)}")
    doomed = [f for t in tags for f in stage_files(files, t, groups, method, own=False)]
    if not doomed:
        raise FilesError("nothing to delete: no file of stage(s) " + ", ".join(tags)
                         + (f" in group(s) {', '.join(map(str, groups))}" if groups else "")
                         + "; stages here: " + (", ".join(tags_of(files)) or "none"))
    curated = {g: _curated(base, g) for g in {f.group for f in doomed}}
    hit = [f for f in doomed if f.type == "clu" and not f.suffix and curated.get(f.group) == os.path.abspath(f.path)]
    if hit and not force:
        raise FilesError("refused: " + ", ".join(f.name for f in hit) + " is the curated sort recorded in the "
                         ".lineage (--force deletes it anyway)")
    total = sum(os.path.getsize(f.path) for f in doomed)
    for f in sorted(doomed, key=lambda x: (x.group, x.tag, x.name)):
        out.write(f"  {f.name}\n")
    out.write(f"{len(doomed)} file(s), {_mb(total)}\n")
    if dry_run:
        out.write("dry run: nothing deleted\n")
        return 0
    if not yes:
        if ask is None:
            if not sys.stdin.isatty():
                raise FilesError("not deleted: add --yes (no terminal to ask on)")
            ask = input
        if ask("delete them? [y/N] ").strip().lower() not in ("y", "yes"):
            out.write("nothing deleted\n")
            return 1
    for f in doomed:
        os.remove(f.path)
    out.write(f"deleted {len(doomed)} file(s)\n")
    return 0


# ── fk upgrade ───────────────────────────────────────────────────────────────
def cmd_upgrade(base, files, dry_run=False, out=sys.stdout):
    """Rewrite each .npz that holds Python objects (pickles, as fiber-kit wrote before 0.156.0) in the
    encodings of npz_safe.py; the original is kept as FILE.pickled.  FILE...: those files; none: every
    such file in the session's folder and its units/ tree.  It reads the pickles, so it is for files
    you trust: what the fiber-kit stages read is never unpickled.  0, or 1 when a file could not be
    converted."""
    if files:
        paths = [str(f) for f in files]
        missing = [f for f in paths if not os.path.isfile(f)]
        if missing:
            raise FilesError(f"no file {', '.join(missing)}")
    else:
        folder = os.path.dirname(os.path.abspath(base)) or "."
        paths = npz_safe.candidates(folder)
        out.write(f"{folder}: {len(paths)} file(s) holding pickles\n")
    bad = 0
    for p in paths:
        try:
            members = npz_safe.upgrade(p, dry_run=dry_run)
        except (TypeError, ValueError, OSError) as e:
            out.write(f"  not converted  {p}: {e}\n")
            bad += 1
            continue
        if not members:
            out.write(f"  nothing to do  {p}\n")
        else:
            verb = "would convert" if dry_run else "converted"
            keep = "" if dry_run else f" (the original: {os.path.basename(p)}{npz_safe.BACKUP})"
            out.write(f"  {verb}  {p}: {', '.join(m or 'its array' for m in members)}{keep}\n")
    if dry_run:
        out.write("dry run: nothing written\n")
    return 1 if bad else 0


# ── the fk subcommands ───────────────────────────────────────────────────────
def _session_args(p):
    p.add_argument("-s", "--session", default=None, metavar="BASE", help="the session by its base path (default: this folder's)")
    p.add_argument("--lineage", default="", metavar="CODES", help="the cleaned recording <session>-<CODES> (e, es1, ...)")


def add_parsers(sub):
    """The subcommands for fk's parser."""
    p = sub.add_parser("ls", help="the stages of each group: spikes, clusters, kept, hierarchy, reports, age, "
                                  "the curated sort")
    p.add_argument("-g", "--group", type=int, action="append", default=[], help="only this group (repeat for more)")
    p.add_argument("--method", default=None, help="only this method (the feature space before the group)")
    p.add_argument("--json", action="store_true", help="the stages as JSON")
    _session_args(p)
    p = sub.add_parser("copy", help="fk copy OLD NEW: copy a stage's .clu/.clc/.clp (and its .cli, .cur, per-row "
                                    ".res/.rsf/.spk/.fet/.spkx and collision record .eap/.spkc/.spkr/.fetr) under a new stage name")
    p.add_argument("old", metavar="OLD", help="the stage to copy (its tag)")
    p.add_argument("new", metavar="NEW", help="the new stage name")
    p.add_argument("-g", "--group", type=int, action="append", default=[], help="only this group (default: every "
                                                                                  "group with the stage)")
    p.add_argument("--method", default=None, help="only the sort of this method (the files that go with a stage are copied whatever theirs)")
    p.add_argument("--triplet", action="store_true", help="the .clu/.clc/.clp only")
    p.add_argument("--all", dest="everything", action="store_true",
                   help="every file of the stage, reports and sidecars included")
    p.add_argument("-n", "--dry-run", action="store_true", help="say what would be copied, copy nothing")
    p.add_argument("-f", "--force", action="store_true", help="overwrite files of the new stage")
    _session_args(p)
    p = sub.add_parser("diff", help="fk diff A B -g G: how the clusters of stage A became those of stage B "
                                    "(kept, merged, split, to noise; ARI)")
    p.add_argument("a", metavar="A", help="a stage (or a .clu path)")
    p.add_argument("b", metavar="B", help="another stage of the same spikes (or a .clu path)")
    p.add_argument("-g", "--group", type=int, required=True, help="the group")
    p.add_argument("--method", default=None, help="the method, when a stage has .clu files of several")
    p.add_argument("--all", dest="show_all", action="store_true", help="list the kept clusters too")
    _session_args(p)
    p = sub.add_parser("clean", help="fk clean TAG...: delete every file of the stage(s), reports included "
                                     "(asks first; the curated sort is refused without --force)")
    p.add_argument("tags", nargs="+", metavar="TAG", help="stage(s) to delete")
    p.add_argument("-g", "--group", type=int, action="append", default=[], help="only this group")
    p.add_argument("--method", default=None, help="only this method")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask")
    p.add_argument("-n", "--dry-run", action="store_true", help="list, delete nothing")
    p.add_argument("-f", "--force", action="store_true", help="delete the curated sort too")
    _session_args(p)
    p = sub.add_parser("upgrade", help="fk upgrade [FILE...]: rewrite .npz files that hold Python objects "
                                       "(pickles, written before fiber-kit 0.156.0) without them; the original "
                                       "is kept as FILE.pickled.  No FILE: the session's folder.  It reads the "
                                       "pickles: run it on files you trust")
    p.add_argument("files", nargs="*", metavar="FILE", help="the files (default: every such file of the session)")
    p.add_argument("-n", "--dry-run", action="store_true", help="say what would be converted, write nothing")
    _session_args(p)


COMMANDS = ("ls", "copy", "diff", "clean", "upgrade")


def run(a):
    """Run the fk subcommand a.cmd; FilesError for a refusal."""
    base = session_base(a.session, a.lineage)
    if a.cmd == "upgrade":
        return cmd_upgrade(base, a.files, a.dry_run)
    if a.cmd == "ls":
        return cmd_ls(base, a.group, a.method, as_json=a.json)
    if a.cmd == "copy":
        return cmd_copy(base, a.old, a.new, a.group, a.method, a.triplet, a.everything, a.dry_run, a.force)
    if a.cmd == "diff":
        return cmd_diff(base, a.a, a.b, a.group, a.method, a.show_all)
    return cmd_clean(base, a.tags, a.group, a.method, a.yes, a.dry_run, a.force)
