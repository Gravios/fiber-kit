#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  plan_steps.py — unique, addressable names for the steps of a pipeline plan,
#  and the `fk` command (`fk list`, `fk run`, `fk list profiles` (= `fk list config`), `fk set config`,
#  `fk completion`, completion.py; `fk ls|copy|diff|clean`, fk_files.py;
#  `fk status|knob|doctor`, fk_state.py).
#
#  A plan may run a stage several times (fiber-kit-exp.yaml runs fiber-realign
#  three times, fiber-cpos twice), so the stage name does not say WHICH run is
#  meant.  Every step therefore gets an id:
#
#      <stage>-<k>     k = the step's occurrence of that stage in plan order,
#                      from 1: fiber-realign-1, fiber-realign-2, fiber-realign-3
#
#  plus, optionally, its own `name:` in the plan (a stable alias that survives
#  reordering, which the positional id does not).  A step is selected by its id,
#  its name, its 1-based position, or -- when the stage occurs once -- the bare
#  stage name.  Names must be unique, may not reuse another step's id, and use
#  letters, digits, '.', '_' and '-'.
#
#  Qt-free and dependency-light (PyYAML), so scripts/fiber-pipeline's plan parser
#  imports it, as do `fk list` / `fk run` and fiber-plan-lint.
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

try:
    from .config import yaml_load as _yaml_load                  # YAML 1.2 booleans: `off` stays "off"
    from . import init_config as _profiles                       # the shipped config profiles
except ImportError:                                              # script / direct execution
    from config import yaml_load as _yaml_load
    import init_config as _profiles

TAG_FIELDS = ("in", "out", "units", "spk", "cpos", "drift")
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class PlanError(ValueError):
    """A plan, a step name or a step selector that cannot be used."""


def load_steps(path):
    """The plan's steps, in order: a list of dicts with stage, the tag fields, params, args and name
    (all present, '' / {} / [] when absent).  Accepts a plan file or a fiber-kit.yaml whose
    `pipeline:` section is the plan."""
    import importlib.util
    if importlib.util.find_spec("yaml") is None:
        raise PlanError("reading a plan needs PyYAML (pip install pyyaml)")
    try:
        with open(path) as fh:
            doc = _yaml_load(fh) or {}
    except OSError as e:
        raise PlanError(f"cannot read plan {path}: {e}") from None
    except Exception as e:                                   # noqa: BLE001 - any YAML error
        raise PlanError(f"cannot parse plan {path}: {e}") from None
    raw = doc.get("pipeline") if isinstance(doc, dict) else doc
    if not isinstance(raw, list) or not raw:
        raise PlanError(f"{path}: no 'pipeline:' list of steps")
    steps = []
    for i, st in enumerate(raw, 1):
        if not isinstance(st, dict) or not st.get("stage"):
            raise PlanError(f"{path}: step {i} is not a mapping with a 'stage'")
        d = {"stage": str(st["stage"])}
        for k in TAG_FIELDS:
            v = st.get(k, "")
            d[k] = "" if v is None else str(v)
        d["params"] = dict(st.get("params") or {})
        d["args"] = [str(a) for a in (st.get("args") or [])]
        nm = st.get("name", "")
        d["name"] = "" if nm is None else str(nm)
        steps.append(d)
    assign_ids(steps)
    return steps


def assign_ids(steps):
    """Give every step its positional id (<stage>-<k>) in place and check the explicit names.
    `steps` are dicts with 'stage' and 'name' (or objects with .stage / .name).  Returns the ids."""
    def get(s, k):
        return s.get(k, "") if isinstance(s, dict) else getattr(s, k, "")
    count = {}
    ids = []
    for s in steps:
        st = get(s, "stage")
        count[st] = count.get(st, 0) + 1
        ids.append(f"{st}-{count[st]}")
    errors = name_errors(steps, ids)
    if errors:
        raise PlanError("; ".join(errors))
    for s, i in zip(steps, ids):
        if isinstance(s, dict):
            s["id"] = i
    return ids


def name_errors(steps, ids=None):
    """Problems with the steps' explicit names (empty list = fine)."""
    def get(s, k):
        return s.get(k, "") if isinstance(s, dict) else getattr(s, k, "")
    if ids is None:
        count = {}
        ids = []
        for s in steps:
            st = get(s, "stage")
            count[st] = count.get(st, 0) + 1
            ids.append(f"{st}-{count[st]}")
    errors = []
    seen = {}
    idset = {i: n for n, i in enumerate(ids, 1)}
    for n, s in enumerate(steps, 1):
        nm = str(get(s, "name") or "")
        if not nm:
            continue
        if not NAME_RE.match(nm):
            errors.append(f"step {n}: name {nm!r} may only hold letters, digits, '.', '_' and '-'")
        elif nm.isdigit():
            errors.append(f"step {n}: name {nm!r} is a number (numbers select steps by position)")
        elif nm in seen:
            errors.append(f"step {n}: name {nm!r} is already the name of step {seen[nm]}")
        elif nm in idset and idset[nm] != n:
            errors.append(f"step {n}: name {nm!r} is step {idset[nm]}'s id")
        seen.setdefault(nm, n)
    return errors


def resolve(steps, selectors):
    """Indices (0-based, plan order, no repeats) of the steps the selectors name.  A selector is a
    step id, a step name, a 1-based position, a stage that occurs once, or a range A..B of any of
    these (inclusive; either end may be left open).  Comma-separated lists are split."""
    by_key = {}
    for i, s in enumerate(steps):
        by_key[s["id"]] = i
        if s["name"]:
            by_key[s["name"]] = i
    stage_runs = {}
    for i, s in enumerate(steps):
        stage_runs.setdefault(s["stage"], []).append(i)

    def one(tok):
        if tok in by_key:
            return by_key[tok]
        if tok.isdigit():
            n = int(tok)
            if 1 <= n <= len(steps):
                return n - 1
            raise PlanError(f"step {n} does not exist (the plan has {len(steps)} steps)")
        runs = stage_runs.get(tok)
        if runs and len(runs) == 1:
            return runs[0]
        if runs:
            raise PlanError(f"{tok!r} runs {len(runs)} times in this plan; name one: "
                            + ", ".join(steps[i]["id"] for i in runs))
        raise PlanError(f"no step {tok!r} in this plan (`fk list` shows the step names)")

    picked = []
    for sel in selectors:
        for tok in [t.strip() for t in str(sel).split(",") if t.strip()]:
            if ".." in tok:
                a, b = tok.split("..", 1)
                lo = one(a) if a else 0
                hi = one(b) if b else len(steps) - 1
                if hi < lo:
                    raise PlanError(f"range {tok!r} runs backwards (step {lo + 1} .. step {hi + 1})")
                rng = range(lo, hi + 1)
            else:
                rng = [one(tok)]
            for i in rng:
                if i not in picked:
                    picked.append(i)
    return sorted(picked)


def run_config(session=None, lineage="", profile=""):
    """The config a run reads and the recording it is on (config_file.resolve, a lineage implied by a
    config's name allowed): dict(path, source, base, lineage, profile, implied).  PlanError when it
    cannot be chosen."""
    try:
        from . import config_file as cf
    except ImportError:
        import config_file as cf
    try:
        return cf.resolve(session, lineage, profile, allow_implied=True)
    except ValueError as e:
        raise PlanError(str(e)) from None


def take_profile(tokens, session=None, lineage=""):
    """`fk run <group> <profile> [steps]`: the first word after the group is a profile when the
    recording has a config of that name (<session>[-<lineage>].fk.<word>.yaml); otherwise every word
    is a plan step, as before.  Returns (profile or '', the remaining words)."""
    if tokens and not os.environ.get("FK_CONFIG") and re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]*$", tokens[0]):
        try:
            if run_config(session, lineage, tokens[0])["path"]:
                return tokens[0], list(tokens[1:])
        except PlanError:
            raise
    return "", list(tokens)


def default_plan(plan=None, session=None, lineage="", profile=""):
    """The plan fiber-pipeline would run: an explicit file, else the `pipeline:` section of the run's
    config -- $FK_CONFIG, else <session>[-<lineage>].fk.<profile>.yaml, else ./fiber-kit.yaml
    (run_config).  None when there is none."""
    if plan:
        return plan
    cfg = run_config(session, lineage, profile)["path"] or os.path.join(os.getcwd(), "fiber-kit.yaml")
    if os.path.isfile(cfg):
        with open(cfg) as fh:
            if any(re.match(r"^pipeline:\s*$", ln) for ln in fh):
                return cfg
    return None


def step_args(s):
    """The step's extra stage flags, as fiber-pipeline passes them (params, then args)."""
    args = []
    for k, v in s["params"].items():
        flag = "--" + str(k).replace("_", "-").lstrip("-")
        if v is True or v is None or v == "":
            args.append(flag)
        else:
            args += [flag, str(v)]
    return args + list(s["args"])


PREFIX_TAGS = ("in", "out", "units", "cpos", "drift")   # the stage-tag fields (spk names a waveform space)
# Settings whose value is a stage tag, and the tag the stage reads when there is no setting; the flag that sets each in a
# step's params/args.
TAG_KNOBS = {"FK_OVERLAP_FROM": "fc_cluster", "FK_AUTOSORT_DRIFT": "", "FK_CELLS_DRIFT": "", "FK_DIVIDE_DRIFT": "", "FK_DIVIDE_SPKC": ""}
TAG_FLAGS = ("--overlap-from",)


def check_prefix(prefix):
    """A run prefix must be usable inside a file name: letters, digits, '.', '_', '-'."""
    if prefix and not NAME_RE.match(prefix):
        raise PlanError(f"--prefix {prefix!r}: letters, digits, '.', '_' and '-' only")
    return prefix or ""


def apply_prefix(steps, prefix):
    """The steps with `prefix` on every stage tag the plan itself writes: each `out:`, and each `in:`,
    `units:`, `cpos:`, `drift:` naming a tag some step's `out:` writes.  A tag no step writes comes from
    outside the plan (a curated stage, an earlier run) and keeps its name.  So for a tag in a step's own flags
    (TAG_FLAGS).  In place; returns steps."""
    prefix = check_prefix(prefix)
    if not prefix:
        return steps
    made = {s["out"] for s in steps if s["out"]}
    for s in steps:
        for k in PREFIX_TAGS:
            if s[k] and (k == "out" or s[k] in made):
                s[k] = prefix + s[k]
        for k, v in s["params"].items():
            if "--" + str(k).replace("_", "-").lstrip("-") in TAG_FLAGS and v in made:
                s["params"][k] = prefix + v
        s["args"] = [prefix + v if i and s["args"][i - 1] in TAG_FLAGS and v in made else v for i, v in enumerate(s["args"])]
        s["args"] = [f"{v.split('=', 1)[0]}={prefix}{v.split('=', 1)[1]}" if v.split("=", 1)[0] in TAG_FLAGS and "=" in v
                     and v.split("=", 1)[1] in made else v for v in s["args"]]
    return steps


def prefixed_knobs(path, prefix, env=None):
    """{setting: value} for the settings that name a stage this plan writes (TAG_KNOBS), with `prefix` on it: the run reads
    its own overlap record and drift table, not those of the run without the prefix.  A path, or a tag no step writes, is
    left out."""
    prefix = check_prefix(prefix)
    env = os.environ if env is None else env
    made = {s["out"] for s in load_steps(path) if s["out"]} if prefix else set()
    now = {k: env.get(k) or d for k, d in TAG_KNOBS.items()}
    return {k: prefix + v for k, v in now.items() if v in made}


def runner_rows(path, selectors=(), known=None, prefix=None):
    """fiber-pipeline's plan rows: one \\x1f-separated line per step -- selected flag (1 when the
    step runs: all steps without selectors), id, name, stage, in, out, units, spk, cpos, drift,
    shell-quoted args.  `known`: the stages the runner can dispatch; any other stage is refused
    before a step runs.  `prefix` (default $FK_PREFIX): put before every tag the plan writes
    (apply_prefix), so runs of one plan with different prefixes keep their files apart."""
    steps = apply_prefix(load_steps(path), os.environ.get("FK_PREFIX", "") if prefix is None else prefix)
    if known:
        for n, s in enumerate(steps, 1):
            if s["stage"] not in known:
                raise PlanError(f"plan step {n}: unknown stage {s['stage']!r} (known: {', '.join(sorted(known))})")
    sel = set(resolve(steps, selectors)) if selectors else set(range(len(steps)))
    rows = []
    for i, s in enumerate(steps):
        rows.append("\x1f".join([
            "1" if i in sel else "0", s["id"], s["name"], s["stage"],
            *(s[k] for k in TAG_FIELDS), " ".join(shlex.quote(a) for a in step_args(s))]))
    return "\n".join(rows)


# ───────────────────────────── the `fk` command ─────────────────────────────
def _table(steps, selected=None):
    head = ["#", "step", "name", "in", "out", "flags"]
    rows = []
    for i, s in enumerate(steps):
        extra = [f"{k}={s[k]}" for k in ("units", "cpos", "spk", "drift") if s[k]]
        flags = " ".join(extra + [shlex.quote(a) for a in step_args(s)])
        mark = "" if selected is None else ("*" if i in selected else " ")
        rows.append([f"{mark}{i + 1}", s["id"], s["name"], s["in"] or "-", s["out"] or "-", flags])
    w = [max(len(str(r[c])) for r in rows + [head]) for c in range(len(head) - 1)]
    out = ["  ".join(h.ljust(w[c]) for c, h in enumerate(head[:-1])) + "  " + head[-1]]
    for r in rows:
        out.append("  ".join(str(r[c]).ljust(w[c]) for c in range(len(head) - 1)) + "  " + r[-1])
    return "\n".join(o.rstrip() for o in out)


PROFILE_WORDS = ("profiles", "profile", "config")      # `fk list <word>` lists the shipped config profiles


def _profile_rows():
    rows = []
    for short, fn in _profiles.PROFILES.items():
        try:
            text = _profiles.profile_text(short)[2]
            knobs, steps = _profiles.summarize(text)
            rows.append(dict(name=short, file=fn, description=_profiles.describe(text), knobs=knobs, steps=list(steps)))
        except (OSError, ValueError):
            rows.append(dict(name=short, file=fn, description=None, knobs=None, steps=None))
    return rows


def _cmd_list(a):
    noun = a.select[0] if a.select and a.select[0] in LIST_NOUNS else ""
    rest = a.select[1:] if noun else a.select
    if noun in ("stages", "groups"):                         # fk list stages = fk ls; fk list groups
        ff = _fk_files()
        base = ff.session_base(a.session, a.lineage)
        if noun == "stages":
            return ff.cmd_ls(base, a.group, None, as_json=a.json)
        rows = ff.group_rows(base)
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            for r in rows:
                print(f"{r['group']:>4d}  {len(r['stages'])} stage(s)" + (f": {', '.join(r['stages'])}" if r["stages"] else ""))
        return 0 if rows else 1
    if noun == "knobs":                                      # fk list knobs [pattern...] = fk knob --names
        st = _fk_state()
        if a.json:
            prof = {s: st.profile_knobs(_profiles.profile_text(s)[2]) for s in _profiles.PROFILES}
            names = sorted({k for d in prof.values() for k in d})
            hit = st.match_knobs(rest, names) if rest else names
            print(json.dumps([dict(name=k, profiles={s: prof[s][k][0] for s in prof if k in prof[s]}) for k in hit], indent=1))
            return 0
        return st.cmd_knob(rest, names_only=True)
    if noun in PROFILE_WORDS:                                # `fk list profiles|config [--names]`
        if rest:
            raise PlanError(f"`fk list {noun}` takes no further arguments")
        if a.json:
            print(json.dumps(_profile_rows(), indent=1))
            return 0
        return _profiles.list_profiles(names_only=a.names)
    a.select = rest                                          # fk list [steps] [selector ...]
    prof, a.select = take_profile(a.select, a.session, a.lineage)
    rc = run_config(a.session, a.lineage, prof)
    path = default_plan(a.plan, rc["base"], "", rc["profile"] or prof)
    if not path:
        raise PlanError("no plan: give --plan <file>, or run where <session>.fk.<profile>.yaml, fiber-kit.yaml "
                        "(or $FK_CONFIG) has a 'pipeline:' section")
    steps = apply_prefix(load_steps(path), getattr(a, "prefix", "") or "")
    selected = set(resolve(steps, a.select)) if a.select else None
    if a.json:
        print(json.dumps([dict(position=i + 1, id=s["id"], name=s["name"], stage=s["stage"], input=s["in"],
                               output=s["out"], selected=selected is None or i in selected)
                          for i, s in enumerate(steps)], indent=1))
        return 0
    if a.names:
        for i, s in enumerate(steps):
            if selected is None or i in selected:
                print(s["name"] or s["id"])
        return 0
    print(f"plan: {path}  ({len(steps)} steps)")
    print(_table(steps, selected))
    return 0


def runner_path():
    """The fiber-pipeline script that belongs to THIS package: the checkout's scripts/fiber-pipeline
    when the package is imported from a checkout (a clone, an editable install), else the one
    installed beside this python, else the first on PATH.  PATH comes last: pip copies the script
    at install time, so the copy on PATH can be older than an editable checkout."""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "..", "..", "scripts", "fiber-pipeline"),
              os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "fiber-pipeline")):
        if os.path.isfile(p):
            return os.path.normpath(p)
    return shutil.which("fiber-pipeline") or "fiber-pipeline"


def _cmd_run(a):
    """`fk run <elec>` runs what `fiber-pipeline <elec>` runs: the whole plan (--plan, else the
    pipeline: of $FK_CONFIG), or the canonical stages when there is no plan.  Steps, --from and --to
    narrow it to those plan steps."""
    # --profile / --config choose the fiber-kit.yaml (knobs AND plan) for this run: FK_CONFIG for
    # fiber-pipeline, and the plan default_plan reads.
    if a.profile and a.config:
        raise PlanError("give --profile or --config, not both")
    # fk run <group> <profile>: the recording's config of that name.  --profile says the same and,
    # when the recording has no such config, falls back to the SHIPPED profile of that name.
    prof = ""
    if not a.config:
        if a.profile:
            if re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]*$", a.profile) and not os.environ.get("FK_CONFIG") \
                    and run_config(a.session, a.lineage, a.profile)["path"]:
                prof = a.profile
        else:
            prof, a.steps = take_profile(a.steps, a.session, a.lineage)
    if a.profile and not prof:
        try:
            os.environ["FK_CONFIG"] = _profiles.profile_path(a.profile)
        except ValueError as e:
            raise PlanError(str(e)) from None
    elif a.config:
        if not os.path.isfile(a.config):
            raise PlanError(f"--config {a.config}: no such file")
        os.environ["FK_CONFIG"] = os.path.abspath(a.config)
    # The config of the recording: <session>[-<lineage>].fk.yaml (config_file).  It is exported, so the
    # runner and every stage read the same file, and a signal base -- named by --lineage, or implied
    # by the name of the only config there is -- is what the run is on.
    rc = run_config(a.session, a.lineage, prof)
    if rc["path"] and rc["source"] not in ("FK_CONFIG", "legacy"):
        os.environ["FK_CONFIG"] = os.path.abspath(rc["path"])
        print(f"fk run: config {rc['path']} ({rc['source']})", file=sys.stderr, flush=True)
    if rc["lineage"] and (a.lineage or rc["implied"]):
        a.session = rc["base"]
        print(f"fk run: signal base {os.path.basename(rc['base'])}"
              + (" (from the config's name)" if rc["implied"] else ""), file=sys.stderr, flush=True)
    path = default_plan(a.plan, a.session, "", prof)
    sel = list(a.steps)
    if a.from_ or a.to:
        sel.append(f"{a.from_ or ''}..{a.to or ''}")
    if sel and not path:
        raise PlanError("no plan to run steps of: give --plan <file>, or run where fiber-kit.yaml (or "
                        "$FK_CONFIG) has a 'pipeline:' section")
    if path:                                                 # fail here, with the plan in hand
        steps = load_steps(path)
        if sel:
            resolve(steps, sel)
    exe = runner_path()
    cmd = ["bash", exe, str(a.elec)] + (["--plan", path] if path else []) + [x for s in sel for x in ("--step", s)]
    if a.method:
        cmd += ["--method", a.method]
    if a.session:
        cmd += ["--session", a.session]
    if a.final_clu:
        cmd += ["--final-clu", a.final_clu]
    if a.prefix:
        if not path:
            raise PlanError("--prefix needs a plan (--plan, or a 'pipeline:' section in fiber-kit.yaml / $FK_CONFIG)")
        cmd += ["--prefix", check_prefix(a.prefix)]
    if a.dry_run:
        cmd.append("--dry-run")
    for k, v in a.knobs:                                     # --FK_<knob> value: exported, so it wins over the config
        os.environ[k] = v
    if a.knobs:
        print("fk run: " + " ".join(f"{k}={v}" for k, v in a.knobs) + "  (from the command line; wins over the config)",
              file=sys.stderr, flush=True)
    return subprocess.call(cmd)


def _cmd_set(a):
    """`fk set config --profile P [--session S] [--lineage L] [-o FILE] [--force]`: write a shipped profile
    as the config of a recording -- <session>[-<lineage>].fk.yaml -- or as -o FILE."""
    if a.what != "config":
        raise PlanError(f"`fk set` knows `config` only, not {a.what!r}")
    return _profiles.set_profile(a.profile, a.output, a.force, session=a.session, lineage=a.lineage, name=a.name)


def _install_completion(shell, dry_run):
    """`fk install completion [--shell S] [-n]` (completion.py on cli-lexicon's engine)."""
    try:
        from . import completion as comp
    except ImportError:
        import completion as comp
    try:
        for line in comp.install(shell, dry_run=dry_run):
            print(line)
    except ValueError as e:
        raise PlanError(str(e)) from None
    return 0


def _cmd_completion(a):
    """`fk completion [bash|zsh|powershell]` prints the script (generated from the commands' own parsers,
    values from the session folder); `fk install completion` installs it.  `fk completion install` is the old
    form of that: it still works, with a note, until the release after next."""
    try:
        from . import completion as comp
    except ImportError:
        import completion as comp
    if a.shell == "install":
        print("fk: `fk completion install` is now `fk install completion`", file=sys.stderr)
        return _install_completion(a.install_shell, a.dry_run)
    sys.stdout.write(comp.completion_script(a.shell, include_stages=not a.fk_only))
    return 0


KLUSTERS_PLUGIN_FILES = ("fiber-kit-recluster.yaml", "fiber-kit-manifold.yaml", "fiber-autoclean.yaml",
                         "fiber-autosort.yaml")
# The XML descriptors fiber-kit installed before 0.80.0; Klusters reads YAML ones only (neurosuite-3,
# 2026-11-30), so `fk install` removes these copies when it writes the YAML ones.
KLUSTERS_OLD_XML_FILES = ("fiber-kit-recluster.xml", "fiber-kit-manifold.xml")
KLUSTERS_PLUGIN_CONFIG = "fiber-kit-klusters.yaml"      # the profile the recluster descriptor runs with
KLUSTERS_MANIFOLD_CONFIG = "fiber-kit-klusters-manifold.yaml"   # the refinement profile, for the second descriptor
# The profiles go in a folder of their own NEXT TO the descriptor folder: Klusters reads every *.yaml in
# the descriptor folder as a descriptor (since the YAML descriptors, neurosuite-3 2026-11-30), so a
# profile there was listed as "not loaded: no program name".  Installs before 0.88.4 put them there;
# `fk install` moves such copies over, edits kept.
KLUSTERS_CONFIG_DIRNAME = "fiber-kit-configs"


def klusters_config_dir(desc_dir):
    """Where `fk install klusters-plugin` puts the profiles: beside the descriptor folder, not in it."""
    return os.path.join(os.path.dirname(os.path.abspath(desc_dir)), KLUSTERS_CONFIG_DIRNAME)


def klusters_plugin_dir():
    """Where Klusters looks for plugin descriptors (PluginRegistry::discoveryDirs, the per-user data
    location of the application `klusters` of the organization `neurosuite-3`):
    $XDG_DATA_HOME/neurosuite-3/klusters/plugins/descriptions (~/.local/share/neurosuite-3/klusters/...),
    ~/Library/Application Support/neurosuite-3/klusters/plugins/descriptions on macOS;
    $KLUSTERS_PLUGIN_PATH's first entry when set."""
    env = os.environ.get("KLUSTERS_PLUGIN_PATH", "")
    if env:
        return env.split(os.pathsep)[0]
    if sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support/neurosuite-3/klusters")
    else:
        base = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
                            "neurosuite-3", "klusters")
    return os.path.join(base, "plugins", "descriptions")


def _cmd_install(a):
    """`fk install klusters-plugin [--dir D]`: copy the shipped Klusters descriptor(s) where Klusters
    finds them.  `fk install completion` and `fk install gpu`: see their functions."""
    if a.what == "completion":
        return _install_completion(a.install_shell, a.dry_run)
    if a.what == "gpu":
        try:
            from . import gpu_install as _gpu
        except ImportError:                               # pragma: no cover
            import gpu_install as _gpu
        return _gpu.main(cuda=a.cuda, only=a.only, dry_run=a.dry_run, hold=not a.no_hold, check_only=a.check,
                         torch=not a.no_torch)
    if a.what != "klusters-plugin":
        raise PlanError(f"`fk install` knows `completion`, `klusters-plugin` and `gpu`, not {a.what!r}")
    try:
        from importlib.resources import files
    except ImportError:                                   # pragma: no cover
        from importlib_resources import files             # type: ignore
    dest = a.dir or klusters_plugin_dir()
    os.makedirs(dest, exist_ok=True)
    cdir = klusters_config_dir(dest)
    os.makedirs(cdir, exist_ok=True)
    # The profile the plugin runs with, in the folder beside the descriptors; the descriptor's `config`
    # default is pointed at that copy (@KLUSTERS_CONFIG@), so Klusters passes it at run time whatever
    # session is open.  An EDITED profile is kept (the user's tuning); --force replaces it with the shipped one.
    # The placeholder is a quoted YAML value; the path replaces it with its quotes as a JSON string,
    # which is a YAML double-quoted scalar (a Windows path's backslashes stay backslashes).
    cfg_path = os.path.join(cdir, KLUSTERS_PLUGIN_CONFIG)
    man_path = os.path.join(cdir, KLUSTERS_MANIFOLD_CONFIG)
    cfg_text = _profiles.profile_text("klusters")[2]
    man_text = _profiles.profile_text("klusters-manifold")[2]
    profiles = {KLUSTERS_PLUGIN_CONFIG: cfg_text, KLUSTERS_MANIFOLD_CONFIG: man_text}
    # a profile an older install left IN the descriptor folder: moved to the new folder (an edited one
    # keeps its edits there); when the new folder already holds one, the old copy is dropped if it is
    # the same or the shipped text, else renamed <name>.old (no longer *.yaml, so Klusters skips it)
    for fn, shipped in profiles.items():
        old, new = os.path.join(dest, fn), os.path.join(cdir, fn)
        if not os.path.isfile(old):
            continue
        with open(old, encoding="utf-8") as fh:
            otext = fh.read()
        if not os.path.exists(new):
            os.replace(old, new)
            print(f"fk install: moved {old} -> {new} (Klusters read it as a descriptor)")
            continue
        with open(new, encoding="utf-8") as fh:
            ntext = fh.read()
        if otext in (ntext, shipped):
            os.remove(old)
            print(f"fk install: removed {old} (the profile lives in {cdir} now)")
        else:
            os.replace(old, old + ".old")
            print(f"fk install: {old} differs from {new}: renamed it {fn}.old (Klusters skips it); "
                  "merge any edits you want into the new copy", file=sys.stderr)
    def descriptor(fn, cp, mp):
        return ((files("fiber_kit") / "klusters" / fn).read_text(encoding="utf-8")
                .replace('"@KLUSTERS_CONFIG@"', json.dumps(cp)).replace('"@KLUSTERS_MANIFOLD_CONFIG@"', json.dumps(mp)))
    items = [(os.path.join(dest, fn), descriptor(fn, cfg_path, man_path)) for fn in KLUSTERS_PLUGIN_FILES] \
        + [(os.path.join(cdir, fn), t) for fn, t in profiles.items()]
    # the shipped descriptor as an older install wrote it (profiles in the descriptor folder): replaced
    # without --force, since only its config paths differ
    previous = {os.path.join(dest, fn): descriptor(fn, os.path.join(os.path.abspath(dest), KLUSTERS_PLUGIN_CONFIG),
                                                   os.path.join(os.path.abspath(dest), KLUSTERS_MANIFOLD_CONFIG))
                for fn in KLUSTERS_PLUGIN_FILES}
    for q, text in items:
        fn = os.path.basename(q)
        if os.path.exists(q) and not a.force:
            with open(q, encoding="utf-8") as fh:
                cur = fh.read()
            if cur == text:
                print(f"fk install: {q} is current"); continue
            if fn in (KLUSTERS_PLUGIN_CONFIG, KLUSTERS_MANIFOLD_CONFIG):
                print(f"fk install: {q} is edited -- kept (--force replaces it with the shipped profile)"); continue
            if cur != previous.get(q):                    # an older install's copy is rewritten below
                print(f"fk install: {q} exists and differs; --force overwrites it", file=sys.stderr)
                return 1
        with open(q, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"fk install: wrote {q}")
    for fn in KLUSTERS_OLD_XML_FILES:
        q = os.path.join(dest, fn)
        if os.path.isfile(q):
            os.remove(q)
            print(f"fk install: removed {q} (an XML descriptor of an older fiber-kit; Klusters reads the YAML one)")
    print(f"fk install: Klusters runs the plugin with {cfg_path} -- edit it to change what a recluster runs;\n"
          f"fk install: the fiber-kit-manifold plugin (refinement of a selected unit) runs with {man_path}.\n"
          "fk install: in Klusters, Plugins > Reload Plugins; the plugins' defaults are in Preferences > Plugins.")
    return 0


def _fk_files():
    try:
        from . import fk_files
    except ImportError:
        import fk_files
    return fk_files


def _fk_state():
    try:
        from . import fk_state
    except ImportError:
        import fk_state
    return fk_state


def _cmd_subsession(a):
    """`fk subsession ...`: the sub-session export / cleanup (fiber_subsession)."""
    try:
        from . import fiber_subsession as fss
    except ImportError:
        import fiber_subsession as fss
    return fss.main(a.rest)


_FK_COMMANDS = ("list", "run", "set", "completion", "install", "subsession", "ls", "copy", "diff", "clean",
               "upgrade", "status", "knob", "doctor", "version", "help")
LIST_NOUNS = ("steps", "profiles", "profile", "config", "stages", "knobs", "groups")


def console_scripts():
    """[(name, "module:function")] of fiber-kit's Python commands: the checkout's pyproject.toml when
    the package runs from one, else the installed entry points."""
    from pathlib import Path
    here = Path(__file__).resolve().parent
    pp = here.parent.parent / "pyproject.toml"
    out = []
    if pp.is_file():
        text = pp.read_text(encoding="utf-8")
        block = text.split("[project.scripts]", 1)[1].split("\n[", 1)[0] if "[project.scripts]" in text else ""
        for line in block.splitlines():
            m = re.match(r'\s*"?([\w.-]+)"?\s*=\s*"([\w.]+):(\w+)"', line)
            if m:
                out.append((m.group(1), f"{m.group(2)}:{m.group(3)}"))
    if not out:
        from importlib.metadata import entry_points
        out = [(e.name, e.value) for e in entry_points(group="console_scripts") if e.value.startswith("fiber_kit.")]
    return sorted(set(out))


def stage_entry(word):
    """(command, "module:function") of a fiber-* command named in full or without `fiber-` (`fk autosort`
    = fiber-autosort), or None.  fk's own subcommands win: `fk clean` is fk's, `fk fiber-clean` the stage."""
    scripts = dict(console_scripts())
    for n in (word, "fiber-" + word):
        if n in scripts and n != "fk" and n.startswith("fiber"):
            return n, scripts[n]
    return None


def run_stage(entry, args):
    """Run a fiber-* command with `args`, as its own script would."""
    import importlib
    name, target = entry
    mod, fn = target.split(":")
    argv0 = sys.argv
    sys.argv = [name] + list(args)
    try:
        rc = getattr(importlib.import_module(mod), fn)()
    finally:
        sys.argv = argv0
    return rc if isinstance(rc, int) else 0


def _cmd_help(topic, ap):
    """`fk help`: fk's subcommands and the stages; `fk help <subcommand|stage>`: its help."""
    if not topic:
        ap.print_help()
        try:
            from . import stages as _st
        except ImportError:
            import stages as _st
        print("\nstages, by plan group (fk <stage> ... runs fiber-<stage> ...; fk help <stage> for its options):")
        print(_st.listing())
        plan = set(_st.names())
        other = [n for n, _ in console_scripts() if n.startswith("fiber") and n not in plan]
        print("\nother commands: " + ", ".join(n[6:] if n.startswith("fiber-") else n for n in other))
        return 0
    if topic in _FK_COMMANDS and topic != "help":
        return main([topic, "-h"])
    ent = stage_entry(topic)
    if ent is None:
        raise PlanError(f"no fk subcommand or stage {topic!r} (fk help lists them)")
    return run_stage(ent, ["-h"])


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="fk", description="fiber-kit pipeline plans and configs: list the plan's steps by their unique "
                               "names, run the plan or chosen steps of it, list the shipped config profiles and "
                               "write one as ./fiber-kit.yaml.  A step is named <stage>-<k> (its k-th run of that "
                               "stage, in plan order) or by its own `name:` in the plan; a stage that runs once is "
                               "also its bare stage name.  Every stage runs as fk <stage> ... (fk autosort ... = "
                               "fiber-autosort ...); fk help lists them.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list", help="fk list steps|profiles|stages|knobs|groups: the plan's steps (also with no "
                                     "noun), the shipped profiles, the session's stages (= fk ls), the knobs, the groups")
    pl.add_argument("select", nargs="*", help="steps, profiles (= config), stages, knobs or groups; then, for steps, "
                                              "only these steps (names, positions, ranges A..B), for knobs patterns")
    pl.add_argument("-g", "--group", type=int, action="append", default=[], help="stages: only this group")
    pl.add_argument("--json", action="store_true", help="as JSON")
    pl.add_argument("--plan", help="plan file (default: the 'pipeline:' section of $FK_CONFIG or "
                                   "./fiber-kit.yaml, as fiber-pipeline)")
    pl.add_argument("-s", "--session", default=None, metavar="BASE", help="the session by its base path")
    pl.add_argument("--lineage", default="", metavar="CODES", help="the cleaned recording <session>-<CODES>")
    pl.add_argument("--names", action="store_true", help="print only the step names, one per line")
    pl.add_argument("--prefix", default="", metavar="P", help="show the tags as `fk run --prefix P` would use them")
    pr = sub.add_parser("run", help="run the plan, or chosen steps of it (fk run 6 | fk run 6 fiber-realign-2)")
    pr.add_argument("elec", type=int, help="electrode group")
    pr.add_argument("steps", nargs="*", help="steps to run: names, positions, ranges A..B (e.g. fiber-realign-2, "
                                             "fiber-consensus-1..fiber-cpos-2); none = the whole plan (the "
                                             "canonical stages when there is no plan), as fiber-pipeline <elec>")
    pr.add_argument("--from", dest="from_", metavar="STEP", help="run from this step (to the end, or --to)")
    pr.add_argument("--to", metavar="STEP", help="run up to and including this step")
    pr.add_argument("--plan", help="plan file (default as for `fk list`)")
    pr.add_argument("--method", "--variant", dest="method", help="session method token for the run")
    pr.add_argument("--profile", metavar="NAME", help="run with a shipped config profile (base, exp, best; or a "
                                                       "file) instead of ./fiber-kit.yaml / $FK_CONFIG")
    pr.add_argument("--config", metavar="PATH", help="run with this fiber-kit.yaml (knobs and plan)")
    pr.add_argument("-s", "--session", metavar="BASE", help="the session by its base path (= FK_DIR/FK_SESS), e.g. a "
                                                       "Klusters recluster sub-session (fk subsession)")
    pr.add_argument("--lineage", default="", metavar="CODES",
                    help="run on the cleaned recording <session>-<CODES> (e, es1, ...: the ndm pipeline's "
                         "cleaning codes) with its config <session>-<CODES>.fk.<profile>.yaml; implied when "
                         "that is the only such config beside the session")
    pr.add_argument("--final-clu", metavar="PATH", help="copy the run's final .clu (and .clc/.clp) to PATH when it ends")
    pr.add_argument("--prefix", default="", metavar="P",
                    help="put P before every stage tag the plan writes (fc_session -> P fc_session ...), so runs of "
                         "one plan keep their .clu/.clc/.clp, reports and lists apart; a tag no step writes keeps its "
                         "name.  Shared still: the .res/.spk/.fet fiber-session's realign rewrites, the artifact mask")
    pr.add_argument("-n", "--dry-run", action="store_true", help="print the stage commands only")
    st = sub.add_parser("set", help="fk set config --profile <name> [--lineage e]: write a shipped config profile "
                                    "as the config of a recording, <session>[-<lineage>].fk.<profile>.yaml (./fiber-kit.yaml "
                                    "outside a session folder)")
    st.add_argument("what", help="`config`")
    st.add_argument("--profile", required=True,
                    help="profile: " + ", ".join(f"{k} ({v})" for k, v in _profiles.PROFILES.items())
                         + "; a short name, a file name, or a path to a yaml of your own")
    st.add_argument("-o", "--out", "--output", dest="output", default=None,
                    help="destination (default: <session>[-<lineage>].fk.<profile>.yaml in a session folder, else "
                         "./fiber-kit.yaml)")
    st.add_argument("-s", "--session", default=None, metavar="BASE", help="the session by its base path (default: this folder's)")
    st.add_argument("--lineage", default="", metavar="CODES",
                    help="the config is for the cleaned recording <session>-<CODES> (e, es1, ...)")
    st.add_argument("--name", default=None, help="the config's name in its file name (default: the profile's), "
                                                 "what `fk run <group> <name>` then takes")
    st.add_argument("-f", "--force", action="store_true", help="overwrite an existing destination")
    cp = sub.add_parser("completion", help="tab completion for fk and every fiber-* command: `fk completion "
                                           "bash|zsh|powershell` prints it (eval \"$(fk completion bash)\"); "
                                           "`fk install completion` puts it where the shell finds it")
    cp.add_argument("shell", nargs="?", default="bash", choices=["bash", "zsh", "powershell", "install"],
                    help="print the bash, zsh or PowerShell script (install: the old form of fk install completion)")
    cp.add_argument("--shell", dest="install_shell", choices=["bash", "zsh", "powershell"], default=None,
                    help=argparse.SUPPRESS)
    cp.add_argument("-n", "--dry-run", action="store_true", help=argparse.SUPPRESS)
    cp.add_argument("--fk-only", action="store_true", help="print: fk alone, not the fiber-* commands")
    ins = sub.add_parser("install", help="fk install completion [--shell bash|zsh|powershell] [-n]: tab completion "
                                         "for fk and every fiber-* command where the shell finds it; "
                                         "fk install klusters-plugin [--dir D] [--force]: install the Klusters "
                                         "plugin descriptor (Recluster with fiber-kit) where Klusters finds it; "
                                         "fk install gpu [--cuda auto|13|12|cpu] [--only cupy,cnn,consensus] "
                                         "[--dry-run]: pip-install the GPU builds that match this machine's driver")
    ins.add_argument("what", help="`completion`, `klusters-plugin` or `gpu`")
    ins.add_argument("--shell", dest="install_shell", choices=["bash", "zsh", "powershell"], default=None,
                     help="completion: for this shell (default: the login shell, from $SHELL; PowerShell on Windows)")
    ins.add_argument("--cuda", default="auto", choices=("auto", "13", "12", "cpu"),
                     help="gpu: the CUDA builds to install (default auto: from nvidia-smi's 'CUDA Version')")
    ins.add_argument("--only", default="", help="gpu: these parts only, from cupy,cnn,consensus (default all)")
    ins.add_argument("-n", "--dry-run", action="store_true",
                     help="completion: say what would be written; gpu: print the pip commands; install nothing")
    ins.add_argument("--check", action="store_true",
                     help="gpu: install nothing; check the GPU libraries, record the machine (GPU, RAM, cores) and "
                          "list what changed since the last record")
    ins.add_argument("--no-hold", action="store_true",
                     help="gpu: let pip change the major version of pandas / numpy / packaging (held by default)")
    ins.add_argument("--no-torch", action="store_true",
                     help="gpu: leave an installed PyTorch of the other CUDA major as it is (moved to this CUDA's "
                          "build by default)")
    ins.add_argument("--dir", help="destination (default: Klusters' per-user plugin directory, or $KLUSTERS_PLUGIN_PATH)")
    ins.add_argument("-f", "--force", action="store_true", help="overwrite a differing descriptor")
    ss = sub.add_parser("subsession", help="export the spikes of chosen clusters as a sub-session a plan can run on "
                                           "(what Klusters' fiber-kit recluster does), or remove one: "
                                           "fk subsession export|clean ... (-h for the options)", add_help=False)
    ss.add_argument("rest", nargs=argparse.REMAINDER)
    _fk_files().add_parsers(sub)                              # fk ls / copy / diff / clean / upgrade
    _fk_state().add_parsers(sub)                              # fk status / knob / doctor
    hp = sub.add_parser("help", help="fk help [subcommand|stage]: fk's subcommands and the stages, or the help of one; "
                                     "any stage also runs as fk <stage> ... (fk autosort = fiber-autosort)")
    hp.add_argument("topic", nargs="?", default="", help="a subcommand or a stage (with or without fiber-)")
    # `fk run ... --FK_<knob> value`: any FK_* knob on the command line (a Klusters plugin descriptor's
    # parameters arrive this way); pulled out before argparse sees them, exported for the run.
    argv = list(sys.argv[1:] if argv is None else argv)
    # `fk <stage> ...` runs the stage; `fk help [topic]`
    if argv and argv[0] not in _FK_COMMANDS and not argv[0].startswith("-"):
        ent = stage_entry(argv[0])
        if ent is not None:
            return run_stage(ent, argv[1:])
    if argv[:1] == ["help"]:
        try:
            return _cmd_help(argv[1] if len(argv) > 1 else "", ap)
        except PlanError as e:
            print(f"fk: {e}", file=sys.stderr)
            return 2
    knobs, rest = [], []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--FK_") and tok[2:].split("=", 1)[0].replace("_", "").isalnum():
            if "=" in tok:
                k, v = tok[2:].split("=", 1); knobs.append((k, v)); i += 1; continue
            if i + 1 < len(argv):
                knobs.append((tok[2:], argv[i + 1])); i += 2; continue
            raise SystemExit(f"fk: {tok} needs a value")
        rest.append(tok); i += 1
    a = ap.parse_args(rest)
    a.knobs = knobs
    if knobs and a.cmd != "run":
        ap.error("--FK_* knobs apply to `fk run` only")
    try:
        if a.cmd == "list":
            return _cmd_list(a)
        if a.cmd == "run":
            return _cmd_run(a)
        if a.cmd == "set":
            return _cmd_set(a)
        if a.cmd == "subsession":
            return _cmd_subsession(a)
        if a.cmd == "install":
            return _cmd_install(a)
        if a.cmd in _fk_state().COMMANDS:
            st = _fk_state()
            try:
                return st.run(a)
            except st.StateError as e:
                raise PlanError(str(e)) from None
        if a.cmd in _fk_files().COMMANDS:
            ff = _fk_files()
            try:
                return ff.run(a)
            except ff.FilesError as e:
                raise PlanError(str(e)) from None
        return _cmd_completion(a)
    except PlanError as e:
        print(f"fk: {e}", file=sys.stderr)
        return 2


def _runner_main(argv, known=None):
    """`rows <plan> [selector ...]` -- fiber-pipeline's plan parser (it passes `known`); `knobs <plan>` -- the settings
    $FK_PREFIX moves, a line NAME=value each (prefixed_knobs)."""
    if len(argv) < 2 or argv[0] not in ("rows", "knobs"):
        print("usage: python3 -m fiber_kit.plan_steps rows <plan> [selector ...] | knobs <plan>", file=sys.stderr)
        return 2
    try:
        if argv[0] == "knobs":
            sys.stdout.write("".join(f"{k}={v}\n" for k, v in prefixed_knobs(argv[1], os.environ.get("FK_PREFIX", "")).items()))
            return 0
        sys.stdout.write(runner_rows(argv[1], argv[2:], known))
    except PlanError as e:
        print(f"fiber-pipeline: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_runner_main(sys.argv[1:]))
