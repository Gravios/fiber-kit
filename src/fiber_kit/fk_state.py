#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  fk_state.py — what a run would do and what the machine has: `fk status`, `fk knob`, `fk doctor`.
#
#    fk status G [profile]     each plan step of group G: its in -> out stages, done / stale / missing,
#                              when its output was written (stale = its input is newer than its output)
#    fk knob PATTERN...        an FK_* knob: what it does, its value in each shipped profile, in the
#                              environment and in the config a run here would read, the code that reads it
#    fk doctor                 the installation: versions, the runner, Python packages, KlustaKwik, the
#                              GPU, the Klusters plugin, tab completion, the config of this folder
# ─────────────────────────────────────────────────────────────────────────────
import fnmatch
import importlib.metadata as _md
import json
import os
import re
import shutil
import subprocess
import sys
import time

try:
    from . import plan_steps as ps, init_config as ic, fk_files as ff
except ImportError:                                   # script / direct execution
    import plan_steps as ps
    import init_config as ic
    import fk_files as ff

PKG = os.path.dirname(os.path.abspath(__file__))
ENTRY = re.compile(r"""^(FK_[A-Z0-9_]+):\s*("(?:[^"\\]|\\.)*"|'[^']*'|[^\s#]+)\s*(?:#\s?(.*))?$""")
CONT = re.compile(r"^\s{8,}#\s?(.*)$")


CORE_DISTS = ("numpy", "scipy", "scikit-learn", "pyyaml")       # reported with their versions
GUI_DISTS = ("pyside6", "pyqtgraph")                             # a warning when missing


def requirements():
    """[(distribution, extra or '')] of fiber-kit: the installed metadata, else the checkout's pyproject."""
    try:
        reqs = _md.requires("fiber-kit") or []
    except _md.PackageNotFoundError:
        reqs = []
        pp = os.path.join(PKG, "..", "..", "pyproject.toml")
        if os.path.isfile(pp):
            with open(pp, encoding="utf-8") as fh:
                block = fh.read().split("dependencies = [", 1)[-1].split("]", 1)[0]
            reqs = re.findall(r'"([^"]+)"', block)
    out = []
    for q in reqs:
        name = re.match(r"\s*([A-Za-z0-9_.-]+)", q).group(1)
        m = re.search(r'extra\s*==\s*"([^"]+)"', q)
        out.append((name, m.group(1) if m else ""))
    return out


class StateError(ValueError):
    pass


# ── fk status ────────────────────────────────────────────────────────────────
def _newest(files, tag, group):
    """The newest stage file of `tag` in `group` (.clu first, else any file of the stage), or None."""
    c = [f for f in files if f.tag == tag and f.group == group]
    clu = [f for f in c if f.type == "clu" and not f.suffix]
    pick = clu or c
    return max(pick, key=lambda f: os.path.getmtime(f.path)) if pick else None


def step_states(steps, files, group):
    """[(step, state, out file or None)]: state is done | stale | missing | ran | - (no output to check)."""
    out = []
    for s in steps:
        o = _newest(files, s["out"], group) if s["out"] else None
        i = _newest(files, s["in"], group) if s["in"] else None
        if s["out"]:
            if o is None:
                st = "missing"
            elif i is not None and os.path.getmtime(i.path) > os.path.getmtime(o.path):
                st = "stale"
            else:
                st = "done"
        else:                                          # a step without out: whatever it wrote under its in-stage
            side = [f for f in files if f.group == group and s["in"] and f.tag == s["in"] and f.suffix
                    and s["stage"].replace("fiber-", "").split("-")[0] in f.type]
            o = max(side, key=lambda f: os.path.getmtime(f.path)) if side else None
            st = "ran" if o else "-"
        out.append((s, st, o))
    return out


def cmd_status(group, plan=None, session=None, lineage="", profile="", prefix="", out=None, as_json=False):
    out = out or sys.stdout
    prof = ps.take_profile([profile] if profile else [], session, lineage)[0]
    rc = ps.run_config(session, lineage, prof)
    path = ps.default_plan(plan, rc["base"], "", rc["profile"] or prof)
    if not path:
        raise StateError("no plan: give --plan <file>, or run where the session's config has a 'pipeline:' section")
    steps = ps.apply_prefix(ps.load_steps(path), prefix) if prefix else ps.load_steps(path)
    base = rc["base"]
    files = ff.scan(base)
    rows, recs = [], []
    for k, (s, st, o) in enumerate(step_states(steps, files, group), 1):
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(o.path))) if o else ""
        io = (s["in"] or "·") + " -> " + (s["out"] or "·")
        rows.append([str(k), s["id"], s["name"], io, st, when])
        recs.append(dict(position=k, id=s["id"], name=s["name"], stage=s["stage"], input=s["in"], output=s["out"],
                         state=st, written=when.replace(" ", "T") if when else None, path=o.path if o else None))
    first = next((r for r in rows if r[4] in ("missing", "stale")), None)
    if as_json:
        out.write(json.dumps(dict(plan=path, base=base, group=group, steps=recs,
                                  next=(first[2] or first[1]) if first else None), indent=1) + "\n")
        return 0
    out.write(f"plan: {path}\nsession base: {base}   group {group}\n")
    head = ["#", "step", "name", "in -> out", "state", "written"]
    w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(head)]
    out.write("  ".join(h.ljust(w[i]) for i, h in enumerate(head)).rstrip() + "\n")
    for r in rows:
        out.write("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() + "\n")
    n = {x: sum(1 for r in rows if r[4] == x) for x in ("done", "stale", "missing")}
    out.write(f"{n['done']} done, {n['stale']} stale, {n['missing']} missing"
              + (f"; next: fk run {group} --from {first[2] or first[1]}" if first else "") + "\n")
    out.write("stale = its input stage was written after it; - = the step names no output stage\n")
    return 0


# ── fk knob ──────────────────────────────────────────────────────────────────
def profile_knobs(text):
    """{name: (value, comment)} of a config's text, continuation comment lines joined."""
    d, last = {}, None
    for ln in text.splitlines():
        m = ENTRY.match(ln)
        if m:
            last = m.group(1)
            d[last] = [m.group(2), (m.group(3) or "").strip()]
            continue
        c = CONT.match(ln)
        if c and last:
            d[last][1] = (d[last][1] + " " + c.group(1).strip()).strip()
        elif ln.strip() and not ln.startswith(" "):
            last = None
    return {k: (v[0], v[1]) for k, v in d.items()}


def readers(name):
    """The package files (and the runner script) that read the knob: by its name, else (a stage that
    builds its knob names from a table, fiber-cluster's FK_CLUSTER_<field>) by its prefix."""
    texts = {}
    cands = [os.path.join(PKG, f) for f in sorted(os.listdir(PKG)) if f.endswith(".py")]
    runner = ps.runner_path()
    if os.path.isfile(runner):
        cands.append(runner)
    for p in cands:
        if os.path.basename(p) in ("fk_state.py", "completion.py"):
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                texts[os.path.basename(p)] = fh.read()
        except OSError:
            pass
    pat = re.compile(r"\b" + re.escape(name) + r"\b")
    hits = [f for f, t in texts.items() if pat.search(t)]
    if hits:
        return hits
    parts = name.split("_")
    for k in range(len(parts) - 1, 1, -1):                 # FK_CLUSTER_K_PER -> FK_CLUSTER_K_, FK_CLUSTER_
        pre = "_".join(parts[:k]) + "_"
        hits = [f"{f} (by its prefix {pre})" for f, t in texts.items() if re.search(re.escape(pre) + r"(?![A-Z0-9_])|"
                                                                                  + re.escape(pre) + r"\{", t)]
        if hits:
            return hits
    return []


def match_knobs(patterns, names):
    out = []
    for p in patterns:
        q = p if p.upper().startswith("FK_") else "FK_" + p
        q = q.upper()
        hit = [n for n in names if fnmatch.fnmatchcase(n, q)] if any(ch in q for ch in "*?[") else \
            ([q] if q in names else [n for n in names if n.startswith(q)] or [n for n in names if p.upper() in n])
        out += [h for h in hit if h not in out]
    return out


def cmd_knob(patterns, names_only=False, session=None, lineage="", out=sys.stdout):
    prof = {s: profile_knobs(ic.profile_text(s)[2]) for s in ic.PROFILES}
    names = sorted({k for d in prof.values() for k in d})
    hit = match_knobs(patterns, names) if patterns else names
    if not hit:
        raise StateError("no knob matches " + ", ".join(patterns) + " (fk knob --names lists them)")
    if names_only:
        out.write("\n".join(hit) + "\n")
        return 0
    try:
        rc = ps.run_config(session, lineage, "")
        here = {}
        if rc["path"]:
            with open(rc["path"], encoding="utf-8") as fh:
                here = profile_knobs(fh.read())
        where = rc["path"]
    except (ps.PlanError, OSError):
        here, where = {}, None
    for k in hit:
        doc = next((prof[s][k][1] for s in ("exp", "best", "base") if k in prof.get(s, {}) and prof[s][k][1]), "") or \
            next((d[k][1] for d in prof.values() if k in d and d[k][1]), "")
        out.write(f"{k}\n")
        if doc:
            out.write(f"  {doc}\n")
        vals = [f"{s}={prof[s][k][0]}" for s in ic.PROFILES if k in prof[s]]
        out.write("  profiles: " + (", ".join(vals) if vals else "none sets it") + "\n")
        if os.environ.get(k) is not None:
            out.write(f"  environment: {k}={os.environ[k]}  (wins over the config)\n")
        if where:
            out.write(f"  {os.path.basename(where)}: " + (here[k][0] if k in here else "not set (the built-in default)") + "\n")
        r = readers(k)
        out.write("  read by: " + (", ".join(r) if r else "no code (a stale name?)") + "\n")
    return 0


# ── fk doctor ────────────────────────────────────────────────────────────────
def _version():
    try:
        from . import __version__
    except ImportError:
        from fiber_kit import __version__
    return __version__


def _completion():
    try:
        from . import completion
    except ImportError:
        import completion
    return completion


def cmd_doctor(out=None, home=None, environ=None, as_json=False):
    from cli_lexicon.report import Report
    out = out or sys.stdout
    environ = os.environ if environ is None else environ
    r = Report(out, as_json)
    v = _version()
    if not as_json:
        out.write(f"fiber-kit {v} ({PKG})\n")
    r("ok" if sys.version_info >= (3, 10) else "fail", f"Python {sys.version.split()[0]}", sys.executable)
    # the runner script that fk run calls must be this package's version
    runner = ps.runner_path()
    rv = ""
    if os.path.isfile(runner):
        with open(runner, encoding="utf-8") as fh:
            m = re.search(r'^FK_RUNNER_VERSION="([^"]+)"', fh.read(), re.M)
        rv = m.group(1) if m else ""
    r("ok" if rv == v else "fail", "fiber-pipeline", f"{runner} is {rv or 'unknown'}"
      + ("" if rv == v else f", the package is {v}: reinstall (pip install [-e] <checkout>)"))
    missing, gui = [], []
    for dist, extra in requirements():
        if extra:
            continue
        try:
            dv = _md.version(dist)
        except _md.PackageNotFoundError:
            (gui if dist.lower() in GUI_DISTS else missing).append(dist)
            continue
        if dist.lower() in CORE_DISTS:
            r("ok", dist, dv)
    core = [d for d in missing if d.lower() in CORE_DISTS]
    for d in core:
        r("fail", d, "not installed: the stages need it (pip install [-e] <checkout>)")
    rest = [d for d in missing if d not in core]
    r("ok" if not rest else "warn", "the other dependencies", "all installed" if not rest else
      "missing: " + ", ".join(rest) + " (some stages and tools need them: pip install [-e] <checkout>)")
    if gui:
        r("warn", "GUI dependencies", "missing: " + ", ".join(gui) + " (fiber-view-gui, fiber-plan-edit and "
          "fiber-config-edit need them; the sort does not)")
    kk = next((c for c in (environ.get("FK_KK_BIN", ""), "KiloKlustaKwik_cpu") if c and shutil.which(c)), "")
    r("ok" if kk else "warn", "KlustaKwik", shutil.which(kk) if kk else "neither $FK_KK_BIN nor KiloKlustaKwik_cpu on "
      "the PATH: fiber-recluster falls back to the Python KlustaKwik")
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            q = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
            r("ok", "GPU", "; ".join(q) or "nvidia-smi gave nothing")
        except (OSError, subprocess.SubprocessError) as e:
            r("warn", "GPU", f"nvidia-smi failed ({type(e).__name__})")
        try:
            import cupy
            r("ok", "cupy", f"{cupy.__version__}, {cupy.cuda.runtime.getDeviceCount()} device(s)")
        except Exception as e:                         # noqa: BLE001
            r("warn", "cupy", f"not usable ({type(e).__name__}): fk install gpu")
    else:
        r("info", "GPU", "no nvidia-smi: the stages run on the CPU")
    # the Klusters plugin: installed and the shipped descriptors
    dest = ps.klusters_plugin_dir()
    have = [fn for fn in ps.KLUSTERS_PLUGIN_FILES if os.path.isfile(os.path.join(dest, fn))]
    if not have:
        r("warn", "Klusters plugin", f"not installed in {dest}: fk install klusters-plugin")
    else:
        try:
            from importlib.resources import files
            cdir = ps.klusters_config_dir(dest)
            cp, mp = os.path.join(cdir, ps.KLUSTERS_PLUGIN_CONFIG), os.path.join(cdir, ps.KLUSTERS_MANIFOLD_CONFIG)
            stale = []
            for fn in have:
                want = ((files("fiber_kit") / "klusters" / fn).read_text(encoding="utf-8")
                        .replace('"@KLUSTERS_CONFIG@"', json.dumps(cp)).replace('"@KLUSTERS_MANIFOLD_CONFIG@"', json.dumps(mp)))
                with open(os.path.join(dest, fn), encoding="utf-8") as fh:
                    if fh.read() != want:
                        stale.append(fn)
            missing = [fn for fn in ps.KLUSTERS_PLUGIN_FILES if fn not in have]
            if stale or missing:
                r("warn", "Klusters plugin", ("differs from this version: " + ", ".join(stale) if stale else "")
                  + ("; " if stale and missing else "") + ("missing: " + ", ".join(missing) if missing else "")
                  + " -- fk install klusters-plugin")
            else:
                r("ok", "Klusters plugin", dest)
        except Exception as e:                         # noqa: BLE001
            r("warn", "Klusters plugin", f"could not compare ({type(e).__name__})")
    comp = _completion().installed(home, environ)
    if not comp:
        r("warn", "tab completion", "not installed: fk install completion")
    for p, cv in comp:
        r("ok" if cv == v else "warn", "tab completion", f"{p}" + ("" if cv == v else
          f" was made by fiber-kit {cv or 'before 0.142.0'}: fk install completion"))
    # this folder's config and plan
    try:
        rc = ps.run_config(None, "", "")
        if rc["path"]:
            try:
                p = ps.default_plan(None, rc["base"], "", rc["profile"])
                n = len(ps.load_steps(p)) if p else 0
                r("ok", "config here", f"{rc['path']} ({rc['source']})" + (f", a plan of {n} steps" if n else ", no plan"))
            except ps.PlanError as e:
                r("fail", "config here", str(e))
        else:
            r("info", "config here", "none in this folder (fk set config --profile <name>)")
    except ps.PlanError as e:
        r("warn", "config here", str(e))
    return r.finish(f"fiber-kit {v}")


# ── fk version ───────────────────────────────────────────────────────────────
CONTRACT_RE = re.compile(r"^contract:\s*(\d+)", re.M)
LEXICON_RE = re.compile(r"^lexicon\s*=\s*(\d+)", re.M)


def version_info():
    """fiber-kit's version, the runner's, the contract number (contract.yaml, in a checkout) and the
    cli-lexicon version kept (cli-lexicon.toml)."""
    root = os.path.normpath(os.path.join(PKG, "..", ".."))
    info = dict(version=_version(), runner=None, contract=None, lexicon=None, cli_lexicon=None,
                python=sys.version.split()[0], package=PKG)
    runner = ps.runner_path()
    if os.path.isfile(runner):
        with open(runner, encoding="utf-8") as fh:
            m = re.search(r'^FK_RUNNER_VERSION="([^"]+)"', fh.read(), re.M)
        info["runner"] = m.group(1) if m else None
    for fn, rx, key in (("contract.yaml", CONTRACT_RE, "contract"), ("cli-lexicon.toml", LEXICON_RE, "lexicon")):
        for d in (root, PKG):
            p = os.path.join(d, fn)
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as fh:
                    m = rx.search(fh.read())
                info[key] = int(m.group(1)) if m else None
                break
    try:
        info["cli_lexicon"] = _md.version("cli-lexicon")
    except _md.PackageNotFoundError:
        try:
            import cli_lexicon
            info["cli_lexicon"] = cli_lexicon.__version__
        except ImportError:
            pass
    return info


def cmd_version(as_json=False, out=None):
    out = out or sys.stdout
    v = version_info()
    if as_json:
        out.write(json.dumps(v, indent=1) + "\n")
        return 0
    out.write(f"fiber-kit {v['version']}\n")
    out.write(f"  runner      {v['runner'] or 'not found'}\n")
    out.write(f"  contract    {v['contract'] if v['contract'] is not None else '(not in this install)'} (with neurosuite-3)\n")
    out.write(f"  cli-lexicon {v['lexicon'] if v['lexicon'] is not None else '?'} (kept), "
              f"package {v['cli_lexicon'] or 'not installed'}\n")
    return 0


# ── the fk subcommands ───────────────────────────────────────────────────────
def add_parsers(sub):
    p = sub.add_parser("status", help="fk status G [profile]: each plan step of group G -- done, stale (its input "
                                      "is newer), missing -- and the step to run from")
    p.add_argument("elec", type=int, help="electrode group")
    p.add_argument("profile", nargs="?", default="", help="the recording's config of that name (as fk run)")
    p.add_argument("--plan", help="plan file (default as for fk run)")
    p.add_argument("--prefix", default="", metavar="P", help="the tags a fk run --prefix P writes")
    p.add_argument("-s", "--session", default=None, metavar="BASE", help="the session by its base path")
    p.add_argument("--lineage", default="", metavar="CODES", help="the cleaned recording <session>-<CODES>")
    p.add_argument("--json", action="store_true", help="the steps as JSON")
    p = sub.add_parser("knob", help="fk knob NAME...: what an FK_* knob does, its value in each profile, the "
                                    "environment and this folder's config, and the code that reads it")
    p.add_argument("patterns", nargs="*", metavar="NAME", help="names, prefixes (AUTOSORT), substrings or globs "
                                                           "(FK_*_JOBS); FK_ may be left out")
    p.add_argument("--names", action="store_true", help="the matching names only")
    p.add_argument("-s", "--session", default=None, metavar="BASE", help="the session by its base path")
    p.add_argument("--lineage", default="", metavar="CODES", help="the cleaned recording <session>-<CODES>")
    p = sub.add_parser("doctor", help="check the installation: versions, the runner, packages, KlustaKwik, the GPU, "
                                      "the Klusters plugin, tab completion, this folder's config")
    p.add_argument("--json", action="store_true", help="the checks as JSON")
    p = sub.add_parser("version", help="fiber-kit's version, the runner's, the contract with neurosuite-3 and the "
                                       "cli-lexicon it keeps")
    p.add_argument("--json", action="store_true", help="as JSON")


COMMANDS = ("status", "knob", "doctor", "version")


def run(a):
    if a.cmd == "status":
        return cmd_status(a.elec, a.plan, a.session, a.lineage, a.profile, a.prefix, as_json=a.json)
    if a.cmd == "version":
        return cmd_version(a.json)
    if a.cmd == "knob":
        return cmd_knob(a.patterns, a.names, a.session, a.lineage)
    return cmd_doctor(as_json=a.json)
