#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  completion.py — tab completion for `fk` and every fiber-* command.
#
#  `fk completion bash|zsh|powershell` prints a script; `fk install completion` puts it where the
#  shell looks for it.  The engine is cli-lexicon's (cli_lexicon.completion, shared with
#  ndm, fdlc and mufasa): the scripts are GENERATED from the commands' own argparse
#  parsers (captured without running a stage), so they know every command, option and
#  choice of the fiber-kit that made them; make them again after an update.
#
#  This module gives the engine fiber-kit's programs, what each value completes to
#  (value_kind) and the shell helpers that list the values from the session folder --
#  no Python runs at a tab:
#
#    groups    the electrode groups that have a .res / .clu (or units/probe_*/spk_group_*)
#    sessions  the session bases: <base>.yaml files that are not fiber-kit configs
#    methods   the feature spaces before the group: <base>.clu.<method>.<g>...
#    tags      the stage tags after the group:      <base>.clu[.<method>].<g>.<tag>
#    steps     the plan's step ids (<stage>-<k>), names, and stages that run once
#    profiles  the shipped profiles, and the recording's own configs <session>.fk.<name>.yaml
#
#  The session folder is the directory of --session/-s/--base or of the session argument
#  on the line (a word W with a W.yaml beside it), else the current one.  The plan is
#  --plan, --config, $FK_CONFIG, the config named on the line, ./fiber-kit.yaml, else the
#  folder's only <session>.fk.<name>.yaml.
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import contextlib
import io
import os
import re
import sys

try:
    from cli_lexicon import completion as lc
except ImportError as e:                               # pragma: no cover - a dependency since 0.145.0
    raise ImportError("fk completion needs cli-lexicon (pip install 'cli-lexicon @ "
                      "git+https://github.com/Gravios/cli-lexicon.git')") from e

SHELLS = lc.SHELLS
GROUPS, SESSIONS, METHODS, TAGS, STEPS, PROFILES = "groups", "sessions", "methods", "tags", "steps", "profiles"
FILES, DIRS, NOTHING = lc.FILES, lc.DIRS, lc.NOTHING
DATA_KINDS = (GROUPS, SESSIONS, METHODS, TAGS, STEPS, PROFILES)

_METHOD_DESTS = {"clu_method", "variant", "method", "spk_variant", "res_variant", "spk_method", "cpos_method",
                 "in_variant", "fet_variant", "clu_variant"}
_TAG_DESTS = {"clu_stage", "tag", "cpos_tag", "cpos_stage", "in_", "in_tag", "assign_tag", "stage", "in_stage",
              "drift", "ref_stage", "gt_stage"}
_FILE_WORDS = ("file", "path", "dir", "out", "output", "clu", "res", "spk", "fil", "signal", "manifest", "plan",
               "config", "yaml", "tsv", "csv", "json", "npz", "gt_", "morpholog", "cells", "table", "log")


def value_kind(prog, dest, help_text="", metavar=None, positional=False):
    """What a value completes to: one of the kinds, or several joined by '+'."""
    dest = (dest or "").lower()
    text = (help_text or "").lower()
    meta = str(metavar or "").upper()
    if prog == "fk":
        if dest in ("steps", "from_", "to"):
            return STEPS
        if dest == "select":
            return "w:steps,profiles,config,stages,knobs,groups+" + STEPS
        if dest == "profile":
            return PROFILES + "+" + FILES
        if dest in ("old", "tags"):
            return TAGS
        if dest in ("a", "b"):
            return TAGS + "+" + FILES
        if dest == "new":
            return NOTHING
    if dest in ("elec", "group", "g", "electrode") and (positional or "group" in text or "elec" in text):
        return GROUPS if not ("new group" in text or "default: one above" in text) else NOTHING
    if dest in ("session", "base"):
        return SESSIONS
    if dest in _METHOD_DESTS:
        return METHODS
    if dest in _TAG_DESTS:
        return TAGS + ("+" + FILES if ("path" in text or dest == "drift") else "")
    if meta in ("DIR", "DIRECTORY"):
        return DIRS
    if meta in ("FILE", "PATH") or any(w in dest for w in _FILE_WORDS):
        return FILES
    return NOTHING




class _Captured(Exception):
    def __init__(self, parser):
        super().__init__("captured")
        self.parser = parser


@contextlib.contextmanager
def _intercept():
    real = (argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args)

    def grab(self, *a, **k):
        raise _Captured(self)
    argparse.ArgumentParser.parse_args = grab
    argparse.ArgumentParser.parse_known_args = grab
    try:
        yield
    finally:
        argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args = real


def capture(fn, prog, args=None):
    """The first parser `fn` parses with, or None (it did something else first, or failed)."""
    argv = sys.argv
    sys.argv = [prog]
    try:
        with _intercept(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            fn() if args is None else fn(args)
    except _Captured as c:
        return c.parser
    except BaseException:              # noqa: BLE001 - a GUI without Qt, a config it wants first, ...
        return None
    finally:
        sys.argv = argv
    return None


def console_scripts():
    """fiber-kit's Python commands (plan_steps.console_scripts)."""
    from . import plan_steps
    return plan_steps.console_scripts()


def fk_command():
    """`fk`, with `fk subsession`'s own parser in place of its pass-through."""
    from . import plan_steps, fiber_subsession
    p = capture(plan_steps.main, "fk", [])
    cmd = lc.describe(p, ["fk"], value_kind, p.description or "")
    words = {"set": "w:config", "install": "w:completion,klusters-plugin,gpu"}    # `what`: checked by fk itself, not argparse
    for names, c in cmd.subcommands:
        for p in c.positionals:
            if p.name == "what" and names[0] in words:
                p.kind = words[names[0]]
            if names[0] == "knob" and p.name == "NAME":    # dest patterns
                p.kind = "w:" + ",".join(knob_names())
            if names[0] == "status" and p.name == "profile":
                p.kind = PROFILES
        if names[0] == "run":                          # `fk run ... --FK_<knob> value`
            c.options += [lc.Option([f"--{k}"], "a knob for this run", True, False, "") for k in knob_names()]
    sp = capture(fiber_subsession.main, "fk subsession", [])
    if sp is not None:
        for i, (names, c) in enumerate(cmd.subcommands):
            if names[0] == "subsession":
                sub = lc.describe(sp, ["fk", "subsession"], value_kind, c.help)
                cmd.subcommands[i] = (names, sub)
    return cmd


def commands(include_stages=True):
    """[Command]: fk first, then every fiber-* command whose parser could be captured (77 of 81; the GUIs
    without Qt and the bash scripts complete file names), and fk's aliases [(word, program)]: a stage runs
    as fk <stage> (the full name where fk has a subcommand of that name)."""
    import importlib
    fk = fk_command()
    out, aliases = [fk], []
    if include_stages:
        for name, target in console_scripts():
            if name == "fk" or not name.startswith("fiber"):
                continue
            mod, fn = target.split(":")
            try:
                f = getattr(importlib.import_module(mod), fn)
            except Exception:              # noqa: BLE001
                continue
            p = capture(f, name)
            if p is not None:
                out.append(lc.describe(p, [name], value_kind, p.description or ""))
        own = {n for names, _ in fk.subcommands for n in names}
        for c in out[1:]:
            n = c.path[0]
            short = n[len("fiber-"):] if n.startswith("fiber-") and n[len("fiber-"):] not in own else n
            fk.subcommands.append(([short], lc.Command(path=["fk", short], help=lc.short(c.help, 60), alias_of=n)))
            aliases.append((short, n))
    for names, c in fk.subcommands:
        if names[0] == "help":
            c.positionals[0].kind = "w:" + ",".join(n for nm, _ in fk.subcommands for n in nm)
    return out, aliases


def _version():
    from . import __version__
    return __version__


def spec(include_stages=True):
    """The engine's Spec for fiber-kit."""
    cmds, aliases = commands(include_stages)
    values = os.path.join(os.path.dirname(os.path.abspath(__file__)), "completion_values.py") + ":values"
    return lc.Spec(tool="fk", display="fiber-kit", version=_version(), commands=cmds,
                   bash_helpers=BASH_HELPERS, zsh_helpers=ZSH_HELPERS, aliases=aliases, values=values,
                   variables={"_fk_awk_names": AWK_NAMES, "_fk_awk_steps": AWK_STEPS,
                              "_fk_profiles": " ".join(profile_names())})


def completion_script(shell, include_stages=True):
    return lc.script(spec(include_stages), shell)


def program_names():
    """fk and the fiber-* commands (the links `install` makes for bash)."""
    return ["fk"] + [n for n, _ in console_scripts() if n.startswith("fiber")]


def install(shell=None, dry_run=False, **kw):
    """Install the script for `shell` (default: the login shell): cli_lexicon.completion.install."""
    shell = shell or lc.detect_shell(kw.get("environ"))
    if shell not in SHELLS:
        return lc.install("fk", "", (), shell, dry_run=dry_run, **kw)      # raises with the message
    return lc.install("fk", completion_script(shell), program_names(), shell, dry_run=dry_run, **kw)


def installed(home=None, environ=None):
    """[(path, version or '')] of the installed fk completion scripts (for fk doctor)."""
    out = []
    for sh in SHELLS:
        p = lc.targets("fk", sh, home, environ)
        if p.is_file():
            st = lc.stamp(p)
            out.append((str(p), st[1] if st and st[0] == "fiber-kit" else ""))
    return out


def knob_names():
    """The FK_* knobs of the shipped profiles (what `fk run --FK_<knob> value` takes)."""
    from . import init_config as ic
    names = set()
    for short in ic.PROFILES:
        try:
            text = ic.profile_text(short)[2]
        except Exception:              # noqa: BLE001
            continue
        names.update(re.findall(r"^(FK_[A-Z0-9_]+)\s*:", text, re.M))
    return sorted(names)


def profile_names():
    from . import init_config as ic
    return list(ic.PROFILES)


# ── shared awk programs (the same text in both shells) ───────────────────────
# file names in, one per line -> groups | methods | tags
AWK_NAMES = r'''
{ n = split($0, p, "/"); f = p[n]
  if (f ~ /^spk_group_[0-9]+$/) { sub(/^spk_group_0*/, "", f); if (f == "") f = "0"; if (mode == "groups") v[f] = 1; next }
  i = index(f, ".clu."); if (!i) i = index(f, ".res."); if (!i) next
  m = split(substr(f, i + 5), q, "."); k = 0
  for (j = 1; j <= m; j++) if (q[j] ~ /^[0-9]+$/) { k = j; break }
  if (!k) next
  if (mode == "groups") v[q[k]] = 1
  else if (mode == "methods" && k > 1) { s = q[1]; for (j = 2; j < k; j++) s = s "." q[j]; v[s] = 1 }
  else if (mode == "tags" && k < m) {
    s = q[k + 1]; for (j = k + 2; j <= m; j++) s = s "." q[j]
    if (s !~ /(^|[.])(bak|stalebkp|tmp|old|chunkshield|tsv|npz|npy|csv|txt|json|pending)$/) v[s] = 1 } }
END { for (x in v) print x }
'''

# a plan (a fiber-kit.yaml's pipeline: or a plan file) -> step ids, names, stages that run once
AWK_STEPS = r'''
function val(s, key,   r) {
  if (!match(s, "(^|[{,[:space:]])" key ":[[:space:]]*[^,}#]+")) return ""
  r = substr(s, RSTART, RLENGTH); sub(/^[{,[:space:]]*[A-Za-z_]+:[[:space:]]*/, "", r)
  gsub(/^["']|["'][[:space:]]*$|[[:space:]]+$/, "", r); return r }
function flush() { if (st != "") { ns++; S[ns] = st; N[ns] = nm; C[st]++ } st = ""; nm = "" }
/^pipeline:/ { inp = 1; next }
inp && /^[^[:space:]#-]/ { flush(); inp = 0 }
FNR == 1 && /^[[:space:]]*-([[:space:]]|$)/ { inp = 1 }
inp { line = $0; sub(/[[:space:]]#.*$/, "", line)
  if (line ~ /^[[:space:]]*-([[:space:]]|$)/) { flush(); sub(/^[[:space:]]*-[[:space:]]*/, " ", line) }
  s = val(line, "stage"); if (s != "") st = s
  s = val(line, "name"); if (s != "") nm = s }
END { flush(); for (i = 1; i <= ns; i++) { K[S[i]]++; print S[i] "-" K[S[i]]; if (N[i] != "") print N[i]
        if (C[S[i]] == 1) print S[i] } }
'''


# ── the shell helpers (cli_lexicon.completion calls _fk_values / _fk_kind_<kind>, _fk_zvalues / _fk_zkind_<kind>) ──
BASH_HELPERS = r'''
_fk_ctx() {  # sets _fk_dir and _fk_bn: the session folder and the session's base name ('' = any)
  local i w b=""
  for (( i = 1; i < ${#COMP_WORDS[@]}; i++ )); do
    w=${COMP_WORDS[i]}
    case $w in
      --session|--base|-s) (( i + 1 < COMP_CWORD )) && b=${COMP_WORDS[i+1]} ;;
      --session=*|--base=*) b=${w#*=} ;;
      -*) ;;
      *) (( i != COMP_CWORD )) && [[ -z $b && -f "${w/#\~/$HOME}.yaml" ]] && b=$w ;;
    esac
  done
  b=${b/#\~/$HOME}
  if [[ -n $b ]]; then _fk_dir=$(dirname -- "$b"); _fk_bn=$(basename -- "$b"); else _fk_dir=.; _fk_bn=""; fi
}

_fk_plan() {  # the plan file the line would run
  local i w p="" c=""
  for (( i = 1; i < ${#COMP_WORDS[@]} - 1; i++ )); do
    w=${COMP_WORDS[i]}
    case $w in
      --plan|--config) p=${COMP_WORDS[i+1]} ;;
      --plan=*|--config=*) p=${w#*=} ;;
    esac
  done
  [[ -z $p && -n $FK_CONFIG && -f $FK_CONFIG ]] && p=$FK_CONFIG
  if [[ -z $p ]]; then
    shopt -s nullglob
    local -a cf=( "$_fk_dir"/${_fk_bn:-*}.fk.*.yaml )
    for w in "${COMP_WORDS[@]}"; do
      for c in "${cf[@]}"; do [[ $c == *".fk.$w.yaml" ]] && p=$c; done
    done
    [[ -z $p && -f "$_fk_dir/fiber-kit.yaml" ]] && p="$_fk_dir/fiber-kit.yaml"
    [[ -z $p && ${#cf[@]} -eq 1 ]] && p=${cf[0]}
    shopt -u nullglob
  fi
  p=${p/#\~/$HOME}
  [[ -f $p ]] && printf '%s' "$p"
}

_fk_values() {  # the words of a kind of value
  local f p
  _fk_ctx
  shopt -s nullglob
  case $1 in
    groups|methods|tags)
      printf '%s\n' "$_fk_dir"/${_fk_bn:-*}.res.* "$_fk_dir"/${_fk_bn:-*}.clu.* \
        "$_fk_dir"/units/probe_*/spk_group_* "$_fk_dir"/units/probe_*/spk_group_*/*.clu.* \
        | awk -v mode="$1" "$_fk_awk_names" | sort -u ;;
    sessions)
      for f in "$_fk_dir"/*.yaml; do
        f=${f##*/}; f=${f%.yaml}
        [[ $f == *.fk.* || $f == fiber-kit* ]] || printf '%s\n' "$f"
      done ;;
    steps) p=$(_fk_plan); [[ -n $p ]] && awk "$_fk_awk_steps" "$p" ;;
    profiles)
      { printf '%s\n' $_fk_profiles
        for f in "$_fk_dir"/*.fk.*.yaml; do f=${f##*.fk.}; printf '%s\n' "${f%.yaml}"; done; } | awk '!s[$0]++' ;;
  esac
  shopt -u nullglob
}

_fk_kind_sessions() {  # session bases (<base>.yaml without the extension) and folders
  local f
  if [[ $1 == */* ]]; then
    for f in $(compgen -f -X '!*.yaml' -- "$1"); do
      [[ $f == *.fk.*.yaml || ${f##*/} == fiber-kit* ]] || COMPREPLY+=( "${f%.yaml}" ); done
    COMPREPLY+=( $(compgen -d -S / -- "$1") )
  else
    COMPREPLY+=( $(compgen -W "$(_fk_values sessions)" -- "$1") $(compgen -d -S / -- "$1") )
  fi
}
'''

ZSH_HELPERS = r'''
_fk_zctx() {  # sets _fk_dir and _fk_bn from the line
  local i w b=""
  for (( i = 2; i <= $#words; i++ )); do
    w=$words[i]
    case $w in
      --session|--base|-s) (( i + 1 < CURRENT )) && b=$words[i+1] ;;
      --session=*|--base=*) b=${w#*=} ;;
      -*) ;;
      *) (( i != CURRENT )) && [[ -z $b && -f ${~w}.yaml ]] && b=$w ;;
    esac
  done
  b=${~b}
  if [[ -n $b ]]; then _fk_dir=${b:h}; _fk_bn=${b:t}; else _fk_dir=.; _fk_bn=""; fi
}

_fk_zplan() {
  local i w p="" c
  for (( i = 2; i < $#words; i++ )); do
    case $words[i] in
      --plan|--config) p=$words[i+1] ;;
      --plan=*|--config=*) p=${words[i]#*=} ;;
    esac
  done
  [[ -z $p && -n $FK_CONFIG && -f $FK_CONFIG ]] && p=$FK_CONFIG
  if [[ -z $p ]]; then
    local -a cf; cf=( $_fk_dir/${_fk_bn:-*}.fk.*.yaml(N) )
    for w in $words; do for c in $cf; do [[ $c == *.fk.$w.yaml ]] && p=$c; done; done
    [[ -z $p && -f $_fk_dir/fiber-kit.yaml ]] && p=$_fk_dir/fiber-kit.yaml
    [[ -z $p && $#cf -eq 1 ]] && p=$cf[1]
  fi
  p=${~p}
  [[ -f $p ]] && REPLY=$p
}

_fk_zvalues() {  # reply: the words of a kind of value
  local f REPLY
  reply=()
  _fk_zctx
  case $1 in
    groups|methods|tags)
      reply=( ${(f)"$(print -rl -- $_fk_dir/${_fk_bn:-*}.(res|clu).*(N) $_fk_dir/units/probe_*/spk_group_*(N) \
        $_fk_dir/units/probe_*/spk_group_*/*.clu.*(N) | awk -v mode=$1 $_fk_awk_names | sort -u)"} ) ;;
    sessions)
      for f in $_fk_dir/*.yaml(N:t:r); do [[ $f == *.fk.* || $f == fiber-kit* ]] || reply+=( $f ); done ;;
    steps) _fk_zplan && reply=( ${(f)"$(awk $_fk_awk_steps $REPLY)"} ) ;;
    profiles) reply=( ${=_fk_profiles} ); for f in $_fk_dir/*.fk.*.yaml(N:t); do f=${f##*.fk.}; reply+=( ${f%.yaml} ); done; reply=( ${(u)reply} ) ;;
  esac
}
'''
