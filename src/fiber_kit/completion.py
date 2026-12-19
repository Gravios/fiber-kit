#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  completion.py — tab completion for `fk` and every fiber-* command.
#
#  `fk completion bash|zsh` prints a script; `fk completion install` puts it where the
#  shell looks for it.  The script is GENERATED from the commands' own argparse parsers
#  (captured without running a stage: parse_args is intercepted, as fiber-plan-edit does),
#  so it knows every command, option and choice of the fiber-kit that made it; make it
#  again after an update (`fk completion install` once more).
#
#  Completing runs no Python (starting it costs more than a key press may): the values
#  come from the session folder by globs and awk --
#
#    groups    the electrode groups that have a .res / .clu (or units/probe_*/spk_group_*)
#    sessions  the session bases: <base>.yaml files that are not fiber-kit configs
#    methods   the feature spaces before the group: <base>.clu.<method>.<g>...
#    tags      the stage tags after the group:      <base>.clu[.<method>].<g>.<tag>
#    steps     the plan's step ids (<stage>-<k>), names, and stages that run once
#    profiles  the shipped profiles, and the recording's own configs <session>.fk.<name>.yaml
#
#  The session folder is the directory of --session/--base or of the session argument on
#  the line (a word W with a W.yaml beside it), else the current one.  The plan is --plan,
#  --config, $FK_CONFIG, the config named on the line, ./fiber-kit.yaml, else the folder's
#  only <session>.fk.<name>.yaml.
#
#  Modelled on FreeDLC's `fdlc completion` (deeplabcut/workspace/completion.py).
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import contextlib
import io
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SHELLS = ("bash", "zsh")
GROUPS, SESSIONS, METHODS, TAGS, STEPS, PROFILES = "groups", "sessions", "methods", "tags", "steps", "profiles"
FILES, DIRS, NOTHING = "files", "dirs", ""
DATA_KINDS = (GROUPS, SESSIONS, METHODS, TAGS, STEPS, PROFILES)

_METHOD_DESTS = {"clu_method", "variant", "method", "spk_variant", "res_variant", "spk_method", "cpos_method",
                 "in_variant", "fet_variant", "clu_variant"}
_TAG_DESTS = {"clu_stage", "tag", "cpos_tag", "cpos_stage", "in_", "in_tag", "assign_tag", "stage", "in_stage",
              "drift", "ref_stage", "gt_stage"}
_FILE_WORDS = ("file", "path", "dir", "out", "output", "clu", "res", "spk", "fil", "signal", "manifest", "plan",
               "config", "yaml", "tsv", "csv", "json", "npz", "gt_", "morpholog", "cells", "table", "log")
_SAFE = re.compile(r"^[\w.:/@+=-]+$")


# ── the commands, from their parsers ─────────────────────────────────────────
@dataclass
class Option:
    flags: list
    help: str
    takes_value: bool
    repeat: bool
    kind: str


@dataclass
class Positional:
    name: str
    help: str
    nargs: object
    kind: str


@dataclass
class Command:
    path: list                       # ["fk"], ["fk", "run"], ["fiber-autosort"]
    help: str = ""
    alias_of: str = ""               # fk <stage>: completes as the stage command
    options: list = field(default_factory=list)
    positionals: list = field(default_factory=list)
    subcommands: list = field(default_factory=list)   # [(names, Command)]


def _words(choices):
    """Choices as the `w:` kind (only those a shell word can hold as is)."""
    good = [str(c) for c in choices if _SAFE.match(str(c))]
    return ("w:" + ",".join(good)) if good else NOTHING


def value_kind(prog, dest, help_text="", metavar=None, positional=False):
    """What a value completes to: one of the kinds, or several joined by '+'."""
    dest = (dest or "").lower()
    text = (help_text or "").lower()
    meta = str(metavar or "").upper()
    if prog == "fk":
        if dest in ("steps", "from_", "to"):
            return STEPS
        if dest == "select":
            return "w:profiles,config+" + STEPS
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


def describe(parser, path, help_text=""):
    """The parser as a Command tree."""
    prog = path[0]
    cmd = Command(path=path, help=help_text)
    for a in parser._actions:          # argparse keeps no public list of its arguments
        if isinstance(a, argparse._HelpAction):
            cmd.options.append(Option(list(a.option_strings), "show the help", False, False, NOTHING))
            continue
        if isinstance(a, argparse._SubParsersAction):
            helps = {c.dest: c.help or "" for c in a._choices_actions}
            seen = {}
            for name, sub in a.choices.items():
                seen.setdefault(id(sub), []).append(name)
            for names in seen.values():
                sub = a.choices[names[0]]
                cmd.subcommands.append((names, describe(sub, path + [names[0]], helps.get(names[0], ""))))
            continue
        if a.option_strings:
            takes = a.nargs != 0 and not isinstance(
                a, (argparse._StoreConstAction, argparse._CountAction, argparse.BooleanOptionalAction))
            kind = _words(a.choices) if a.choices else value_kind(prog, a.dest, a.help, a.metavar)
            cmd.options.append(Option(list(a.option_strings), a.help or "", takes,
                                      isinstance(a, argparse._AppendAction), kind if takes else NOTHING))
        else:
            if a.nargs == argparse.REMAINDER:
                continue
            kind = _words(a.choices) if a.choices else value_kind(prog, a.dest, a.help, a.metavar, True)
            name = a.metavar if isinstance(a.metavar, str) else a.dest
            cmd.positionals.append(Positional(name, a.help or "", a.nargs, kind))
    return cmd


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
    """[(name, "module:function")] of fiber-kit's Python commands: the checkout's pyproject.toml when
    the package runs from one, else the installed entry points."""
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


def fk_command():
    """`fk`, with `fk subsession`'s own parser in place of its pass-through."""
    from . import plan_steps, fiber_subsession
    p = capture(plan_steps.main, "fk", [])
    cmd = describe(p, ["fk"], p.description or "")
    words = {"set": "w:config", "install": "w:klusters-plugin,gpu"}    # `what`: checked by fk itself, not argparse
    for names, c in cmd.subcommands:
        for p in c.positionals:
            if p.name == "what" and names[0] in words:
                p.kind = words[names[0]]
            if names[0] == "knob" and p.name == "NAME":    # dest patterns
                p.kind = "w:" + ",".join(knob_names())
            if names[0] == "status" and p.name == "profile":
                p.kind = PROFILES
    sp = capture(fiber_subsession.main, "fk subsession", [])
    if sp is not None:
        for i, (names, c) in enumerate(cmd.subcommands):
            if names[0] == "subsession":
                sub = describe(sp, ["fk", "subsession"], c.help)
                cmd.subcommands[i] = (names, sub)
    return cmd


def commands(include_stages=True):
    """[Command]: fk first, then every fiber-* command whose parser could be captured.  A command whose
    parser cannot be (a GUI without Qt, a bash script) completes file names only.  fk gets a subcommand
    per stage (`fk autosort` = fiber-autosort; the full name where fk has a subcommand of that name)."""
    import importlib
    fk = fk_command()
    out = [fk]
    if not include_stages:
        return out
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
            out.append(describe(p, [name], p.description or ""))
    own = {n for names, _ in fk.subcommands for n in names}
    for c in out[1:]:
        n = c.path[0]
        short = n[len("fiber-"):] if n.startswith("fiber-") and n[len("fiber-"):] not in own else n
        fk.subcommands.append(([short], Command(path=["fk", short], help=_short(c.help, 60), alias_of=n)))
    for names, c in fk.subcommands:
        if names[0] == "help":
            c.positionals[0].kind = "w:" + ",".join(n for nm, _ in fk.subcommands for n in nm)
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


def _version():
    from . import __version__
    return __version__


def _short(text, limit=70):
    text = " ".join((text or "").replace("%(default)s", "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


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


# ── bash ─────────────────────────────────────────────────────────────────────
_BASH_HELPERS = r'''
_fk_ctx() {  # sets _fk_dir and _fk_bn: the session folder and the session's base name ('' = any)
  local i w b=""
  for (( i = 1; i < ${#COMP_WORDS[@]}; i++ )); do
    w=${COMP_WORDS[i]}
    case $w in
      --session|--base) (( i + 1 < COMP_CWORD )) && b=${COMP_WORDS[i+1]} ;;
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

_fk_complete_kind() {  # $1: kind, or kinds joined by +; $2: the word being completed
  local part
  COMPREPLY=()
  for part in ${1//+/ }; do
    case $part in
      dirs) COMPREPLY+=( $(compgen -d -- "$2") ) ;;
      files) COMPREPLY+=( $(compgen -f -- "$2") ) ;;
      sessions)
        if [[ $2 == */* ]]; then
          local f; for f in $(compgen -f -X '!*.yaml' -- "$2"); do
            [[ $f == *.fk.*.yaml || ${f##*/} == fiber-kit* ]] || COMPREPLY+=( "${f%.yaml}" ); done
          COMPREPLY+=( $(compgen -d -S / -- "$2") )
        else
          COMPREPLY+=( $(compgen -W "$(_fk_values sessions)" -- "$2") $(compgen -d -S / -- "$2") )
        fi ;;
      w:*) local w=${part#w:}; COMPREPLY+=( $(compgen -W "${w//,/ }" -- "$2") ) ;;
      groups|methods|tags|steps|profiles) COMPREPLY+=( $(compgen -W "$(_fk_values "$part")" -- "$2") ) ;;
    esac
  done
}
'''


def _bash_entries(prog, command, out):
    if command.alias_of:
        return
    key = " ".join(command.path[1:])
    options = " ".join(f for o in command.options for f in o.flags)
    value_kinds = []
    for o in command.options:
        if o.takes_value:
            for flag in o.flags:
                value_kinds.append(f"{flag}) kind='{o.kind or 'none'}' ;;")
    kinds = [p.kind or "none" for p in command.positionals]
    repeats = 1 if command.positionals and command.positionals[-1].nargs in ("+", "*") else 0
    takes = " ".join(f for o in command.options if o.takes_value for f in o.flags)
    subs = " ".join(a for names, _ in command.subcommands for a in names)
    out.append(f"    '{prog}|{key}')")
    out.append(f"      opts='{options}'; subs='{subs}'; pos=({' '.join(kinds)}); repeats={repeats}; vals='{takes}'")
    out.append(("      case $prev in " + " ".join(value_kinds) + " esac ;;") if value_kinds else "      ;;")
    for _, sub in command.subcommands:
        _bash_entries(prog, sub, out)


def _sh_single(s):
    return "'" + s.replace("'", "'\\''") + "'"


def bash_script(cmds, knobs, profiles):
    entries = []
    for c in cmds:
        _bash_entries(c.path[0], c, entries)
    names = " ".join(c.path[0] for c in cmds)
    aliases = " ".join(f"{sub.path[1]}) w={sub.alias_of} ;;" for _, sub in cmds[0].subcommands if sub.alias_of)
    return (
        f"# bash completion for fiber-kit {_version()} (fk and the fiber-* commands), made by `fk completion bash`;\n"
        "# make it again after updating fiber-kit (`fk completion install`).\n"
        f"_fk_awk_names={_sh_single(AWK_NAMES)}\n"
        f"_fk_awk_steps={_sh_single(AWK_STEPS)}\n"
        f"_fk_profiles='{' '.join(profiles)}'\n"
        f"_fk_knobs='{' '.join(knobs)}'\n"
        + _BASH_HELPERS + r'''
_fk_complete() {
  local cur=${COMP_WORDS[COMP_CWORD]} prev=${COMP_WORDS[COMP_CWORD-1]} prog=${COMP_WORDS[0]##*/}
  local path="" w i opts subs kind="" repeats=0 vals=""
  local -a pos=()
  # `fk <stage> ...` completes as the stage: fk and the stage's short name become fiber-<stage>
  if [[ $prog == fk ]] && (( COMP_CWORD >= 2 )); then
    w=""
    case ${COMP_WORDS[1]} in ''' + (aliases or "*) ;;") + r''' esac
    if [[ -n $w ]]; then
      COMP_WORDS=("$w" "${COMP_WORDS[@]:2}"); COMP_CWORD=$((COMP_CWORD - 1)); prog=$w
      cur=${COMP_WORDS[COMP_CWORD]}; prev=${COMP_WORDS[COMP_CWORD-1]}
    fi
  fi
  # `fk run ... --FK_<knob> value`
  if [[ $prog == fk && $cur == --FK_* ]]; then COMPREPLY=( $(compgen -P -- -W "$_fk_knobs" -- "${cur#--}") ); return; fi
  if [[ $prog == fk && $prev == --FK_* ]]; then COMPREPLY=(); return; fi
  # the command path: the words naming (sub)commands, before the word being completed
  for (( i = 1; i < COMP_CWORD; i++ )); do
    w=${COMP_WORDS[i]}
    [[ $w == -* ]] && continue
    _fk_lookup "$prog" "${path:+$path }$w" && path="${path:+$path }$w"
  done
  kind=""
  _fk_lookup "$prog" "$path" || return
  if [[ -n $kind ]]; then
    [[ $kind == none ]] && { COMPREPLY=(); return; }
    _fk_complete_kind "$kind" "$cur"; return
  fi
  if [[ $cur == -* ]]; then COMPREPLY=( $(compgen -W "$opts" -- "$cur") ); return; fi
  if [[ -n $subs ]]; then COMPREPLY=( $(compgen -W "$subs" -- "$cur") ); return; fi
  # which positional argument: the plain words after the command path, option values and --FK_ knobs left out
  local npath n=0 seen=0 p
  npath=$(wc -w <<<"$path")
  for (( i = 1; i < COMP_CWORD; i++ )); do
    w=${COMP_WORDS[i]}; p=${COMP_WORDS[i-1]}
    [[ $w == -* || " $vals " == *" $p "* || $p == --FK_* ]] && continue
    if (( seen < npath )); then seen=$((seen + 1)); continue; fi
    n=$((n + 1))
  done
  if (( n >= ${#pos[@]} )); then
    (( repeats && ${#pos[@]} )) && n=$(( ${#pos[@]} - 1 )) || { COMPREPLY=( $(compgen -W "$opts" -- "$cur") ); return; }
  fi
  w=${pos[n]}
  [[ $w == none ]] && { COMPREPLY=( $(compgen -W "$opts" -- "$cur") ); return; }
  _fk_complete_kind "$w" "$cur"
}

_fk_lookup() {  # $1 program, $2 command path: sets opts, subs, pos, repeats, vals and (for the option before the cursor) kind
  case "$1|$2" in
''' + "\n".join(entries) + r'''
    *) return 1 ;;
  esac
}

complete -o default -o bashdefault -F _fk_complete ''' + names + "\n")


# ── zsh ──────────────────────────────────────────────────────────────────────
_ZSH_HELPERS = r'''
_fk_zctx() {  # sets _fk_dir and _fk_bn from the line
  local i w b=""
  for (( i = 2; i <= $#words; i++ )); do
    w=$words[i]
    case $w in
      --session|--base) (( i + 1 < CURRENT )) && b=$words[i+1] ;;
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

_fk_zkind() {  # complete the kinds named in the LAST argument (joined by +; _arguments puts compadd options before it)
  local part
  local -a alts reply
  for part in ${(s:+:)${@[-1]}}; do
    case $part in
      files) alts+=( 'files:file:_files' ) ;;
      dirs) alts+=( 'directories:directory:_files -/' ) ;;
      sessions) alts+=( 'sessions:session:_fk_zsessions' ) ;;
      w:*) alts+=( "words:value:(${${part#w:}//,/ })" ) ;;
      groups|methods|tags|steps|profiles) alts+=( "$part:${part%s}:_fk_zlist $part" ) ;;
    esac
  done
  (( $#alts )) && _alternative $alts
}

_fk_zlist() { local -a reply; _fk_zvalues ${@[-1]}; compadd "${@[1,-2]}" -a reply }

_fk_zsessions() {
  local -a reply; _fk_zvalues sessions
  compadd "$@" -a reply
  _files -/ -g '*.yaml(:r)'
}

'''


def _zsh_text(text):
    return re.sub(r"[\[\]:'\\$`]", "", _short(text))


def _zsh_action(kind):
    if not kind:
        return " "
    if kind == FILES:
        return "_files"
    if kind == DIRS:
        return "_files -/"
    return f"_fk_zkind {kind}"


def _zsh_name(command):
    path = [command.alias_of] if command.alias_of else command.path
    return "_fk_c_" + "_".join(re.sub(r"\W", "_", p) for p in path)


def _zsh_functions(command, knobs=()):
    name = _zsh_name(command)
    specs = []
    for o in command.options:
        value = f":{o.flags[-1].lstrip('-')}:{_zsh_action(o.kind)}" if o.takes_value else ""
        text = f"[{_zsh_text(o.help)}]"
        if len(o.flags) == 1:
            specs.append(f"'{'*' if o.repeat else ''}{o.flags[0]}{text}{value}'")
        else:
            group = "*" if o.repeat else "(" + " ".join(o.flags) + ")"
            specs.append(f"'{group}'{{{','.join(o.flags)}}}'{text}{value}'")
    if command.path == ["fk", "run"]:            # `fk run ... --FK_<knob> value`
        specs += [f"'*--{k}[knob for this run]:value: '" for k in knobs]
    lines = [f"{name}() {{"]
    if command.subcommands:
        lines += ['  local curcontext="$curcontext" state line ret=1', "  typeset -A opt_args"]
        lines.append("  _arguments -C " + " ".join(specs + ["'1: :->command'", "'*:: :->args'"]) + " && ret=0")
        lines.append("  case $state in")
        described = [f"'{a}:{_zsh_text(sub.help)}'" for names, sub in command.subcommands for a in names]
        lines.append("    command) local -a commands; commands=(" + " ".join(described) + ")")
        lines.append(f"      _describe -t commands '{' '.join(command.path)} command' commands && ret=0 ;;")
        lines.append("    args) case $line[1] in")
        for names, sub in command.subcommands:
            lines.append(f"        {'|'.join(names)}) {_zsh_name(sub)} && ret=0 ;;")
        lines.append("      esac ;;")
        lines.append("  esac")
        lines.append("  return ret")
    else:
        for p in command.positionals:
            text = _zsh_text(p.help) or p.name
            act = _zsh_action(p.kind)
            if p.nargs in ("+", "*"):
                specs.append(f"'*:{text}:{act}'")
            elif p.nargs == "?":
                specs.append(f"'::{text}:{act}'")
            else:
                specs.append(f"':{text}:{act}'")
        lines.append("  _arguments -s -S " + " ".join(specs))
    lines.append("}")
    out = ["\n".join(lines)]
    for _, sub in command.subcommands:
        if not sub.alias_of:
            out += _zsh_functions(sub, knobs)
    return out


def zsh_script(cmds, knobs, profiles):
    names = [c.path[0] for c in cmds]
    body = "\n\n".join(f for c in cmds for f in _zsh_functions(c, knobs))
    dispatch = "\n".join(f"    {n}) {_zsh_name(c)} \"$@\" ;;" for n, c in zip(names, cmds))
    return (
        "#compdef " + " ".join(names) + "\n"
        f"# zsh completion for fiber-kit {_version()} (fk and the fiber-* commands), made by `fk completion zsh`;\n"
        "# make it again after updating fiber-kit (`fk completion install`).\n"
        f"_fk_awk_names={_sh_single(AWK_NAMES)}\n"
        f"_fk_awk_steps={_sh_single(AWK_STEPS)}\n"
        f"_fk_profiles='{' '.join(profiles)}'\n"
        f"_fk_knobs='{' '.join(knobs)}'\n"
        + _ZSH_HELPERS + "\n" + body + "\n\n"
        "_fiber_kit() {\n  case $service in\n" + dispatch + "\n  esac\n}\n\n"
        "if [[ $zsh_eval_context[-1] == loadautofunc ]]; then\n  _fiber_kit \"$@\"\nelse\n"
        "  compdef _fiber_kit " + " ".join(names) + "\nfi\n")


def completion_script(shell, include_stages=True):
    cmds = commands(include_stages)
    knobs, profiles = knob_names(), profile_names()
    if shell == "bash":
        return bash_script(cmds, knobs, profiles)
    if shell == "zsh":
        return zsh_script(cmds, knobs, profiles)
    raise ValueError(f"no completion for {shell!r}: use one of {', '.join(SHELLS)}")


# ── installing ───────────────────────────────────────────────────────────────
_MARK = "# fiber-kit tab completion (added by `fk completion install`)"
_ZSH_LOADERS = re.compile(
    r"^\s*(autoload\b.*\bcompinit\b|compinit\b|(source|\.)\s+\S*oh-my-zsh\.sh\b|zinit\b|antigen\s+apply\b"
    r"|zplug\s+load\b|source\s+\S*(prezto|zim)\S*)", re.M)
_BASH_COMPLETION_V2 = ("/usr/share/bash-completion/bash_completion",
                       "/usr/local/share/bash-completion/bash_completion",
                       "/opt/homebrew/share/bash-completion/bash_completion")


def detect_shell(environ=None):
    name = Path((environ if environ is not None else os.environ).get("SHELL", "")).name
    return name if name in SHELLS else None


def _tilde(path, home):
    try:
        return "~/" + str(Path(path).relative_to(home))
    except ValueError:
        return str(path)


def _add_to_rc(rc, block, before=None, dry_run=False):
    text = rc.read_text(encoding="utf-8") if rc.is_file() else ""
    if _MARK in text:
        return f"{rc} already has the completion line"
    found = before.search(text) if before is not None else None
    lines = block.rstrip("\n") + "\n"
    new = (text[:found.start()] + lines + "\n" + text[found.start():] if found
           else text + ("\n" if text and not text.endswith("\n") else "") + ("\n" if text else "") + lines)
    if dry_run:
        return f"would add to {rc}:\n{lines}"
    if text:
        backup = rc.with_name(rc.name + ".fk-backup")
        if not backup.exists():
            backup.write_text(text, encoding="utf-8")
    rc.parent.mkdir(parents=True, exist_ok=True)
    rc.write_text(new, encoding="utf-8")
    return f"added to {rc}" + (" (before completion is loaded)" if found else "") + f":\n{lines}"


def install(shell=None, *, home=None, environ=None, platform=None, dry_run=False, script=None, names=None):
    """Install the script for `shell` (default: the login shell); what was done, as lines.

    zsh: ~/.zfunc/_fk, and `fpath=(~/.zfunc $fpath)` in ~/.zshrc before completion is loaded.
    bash: ~/.local/share/bash-completion/completions/fk plus a link named after every command (so
    bash-completion 2 loads it when any of them is completed); without bash-completion 2 (or on macOS)
    a line sourcing the file in ~/.bashrc (~/.bash_profile).  A startup file is copied to
    <file>.fk-backup before its first change."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    home = Path(home) if home is not None else Path.home()
    shell = shell or detect_shell(environ)
    if platform.startswith("win"):
        raise ValueError("tab completion is for bash and zsh; Windows shells are not supported")
    if shell not in SHELLS:
        raise ValueError(f"cannot tell the shell from $SHELL ({environ.get('SHELL', 'unset')!r}): "
                         "name one, `fk completion install --shell bash` or `--shell zsh`")
    if script is None or names is None:
        cmds = commands()
        names = [c.path[0] for c in cmds]
        knobs, profiles = knob_names(), profile_names()
        script = bash_script(cmds, knobs, profiles) if shell == "bash" else zsh_script(cmds, knobs, profiles)
    done = []
    if shell == "zsh":
        folder = home / ".zfunc"
        target = folder / "_fk"
        zdot = environ.get("ZDOTDIR")
        rc = (Path(zdot) if zdot else home) / ".zshrc"
        block = f"{_MARK}\nfpath=({_tilde(folder, home)} $fpath)\n"
        rc_text = rc.read_text(encoding="utf-8") if rc.is_file() else ""
        if not _ZSH_LOADERS.search(rc_text):
            block += "autoload -Uz compinit && compinit\n"
        after = "open a new shell (if it still completes the old way: rm -f ~/.zcompdump*; exec zsh)"
        links = []
    else:
        data = Path(environ["XDG_DATA_HOME"]) if environ.get("XDG_DATA_HOME") else home / ".local" / "share"
        folder = data / "bash-completion" / "completions"
        target = folder / "fk"
        macos = platform == "darwin"
        rc = home / (".bash_profile" if macos else ".bashrc")
        loader = next((p for p in _BASH_COMPLETION_V2 if Path(p).is_file()), None)
        src = _tilde(target, home)
        block = None if loader and not macos else f"{_MARK}\n[ -f {src} ] && . {src}\n"
        after = "open a new shell"
        links = [n for n in names if n != "fk"]
    if dry_run:
        done.append(f"would write {target}" + (f" and {len(links)} links beside it" if links else ""))
    else:
        folder.mkdir(parents=True, exist_ok=True)
        target.write_text(script, encoding="utf-8")
        for n in links:
            lk = folder / n
            if lk.is_symlink() or lk.exists():
                if not lk.is_symlink():
                    continue                    # a file of someone else's: left alone
                lk.unlink()
            lk.symlink_to("fk")
        done.append(f"wrote {target}" + (f" and {len(links)} links beside it (one per command)" if links else ""))
    if block is not None:
        done.append(_add_to_rc(rc, block, before=_ZSH_LOADERS if shell == "zsh" else None, dry_run=dry_run))
    elif shell == "bash":
        done.append("bash-completion loads it from there by itself")
    if not dry_run:
        done.append(f"then {after}; after updating fiber-kit run `fk completion install` again")
    return done
