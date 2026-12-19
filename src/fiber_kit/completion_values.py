"""The words of fk's kinds of value, in Python: what PowerShell's completion offers (cli-lexicon 0.3.0).

bash and zsh list these with their own helpers (completion.py, BASH_HELPERS / ZSH_HELPERS).  PowerShell's
script runs cli-lexicon's lookup in Python, which loads this one file by its path, without the fiber_kit
package (importing it takes about a second): so this module uses the standard library and PyYAML only.

values(kind, cur, words, cword, variables) -> [str]: groups, methods, tags, sessions, steps, profiles, found
as the shell helpers find them -- the session from --session/--base/-s or a word naming <base>.yaml, the plan
from --plan/--config, $FK_CONFIG, a <base>.fk.<name>.yaml named on the line, fiber-kit.yaml, or the only one.
"""
from __future__ import annotations

import os
import re
from glob import glob

_SKIP_TAG = re.compile(r"(^|[.])(bak|stalebkp|tmp|old|chunkshield|tsv|npz|npy|csv|txt|json|pending)$")


def _context(words, cword):
    """(folder, base name or '') of the session the line is about."""
    base = ""
    for i, w in enumerate(words[1:], 1):
        if w in ("--session", "--base", "-s"):
            if i + 1 < cword:
                base = words[i + 1]
        elif w.startswith(("--session=", "--base=")):
            base = w.split("=", 1)[1]
        elif not w.startswith("-") and i != cword and not base and os.path.isfile(os.path.expanduser(w) + ".yaml"):
            base = w
    base = os.path.expanduser(base)
    return (os.path.dirname(base) or ".", os.path.basename(base)) if base else (".", "")


def names(paths, mode):
    """Groups, methods or tags from file names (completion.AWK_NAMES, in Python)."""
    out = set()
    for path in paths:
        f = re.split(r"[\\/]", path)[-1]
        if re.fullmatch(r"spk_group_[0-9]+", f):
            if mode == "groups":
                out.add(str(int(f[len("spk_group_"):])))
            continue
        i = f.find(".clu.")
        if i < 0:
            i = f.find(".res.")
        if i < 0:
            continue
        q = f[i + 5:].split(".")
        k = next((j for j, part in enumerate(q) if part.isdigit()), None)
        if k is None:
            continue
        if mode == "groups":
            out.add(q[k])
        elif mode == "methods" and k > 0:
            out.add(".".join(q[:k]))
        elif mode == "tags" and k < len(q) - 1:
            tag = ".".join(q[k + 1:])
            if not _SKIP_TAG.search(tag):
                out.add(tag)
    return sorted(out, key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))


def _plan(words, cword, folder, bn):
    plan = ""
    for i, w in enumerate(words[1:cword], 1):
        if w in ("--plan", "--config") and i + 1 < len(words):
            plan = words[i + 1]
        elif w.startswith(("--plan=", "--config=")):
            plan = w.split("=", 1)[1]
    if not plan and os.environ.get("FK_CONFIG") and os.path.isfile(os.environ["FK_CONFIG"]):
        plan = os.environ["FK_CONFIG"]
    if not plan:
        configs = sorted(glob(os.path.join(folder, (bn or "*") + ".fk.*.yaml")))
        for w in words:
            for c in configs:
                if c.endswith(f".fk.{w}.yaml"):
                    plan = c
        if not plan and os.path.isfile(os.path.join(folder, "fiber-kit.yaml")):
            plan = os.path.join(folder, "fiber-kit.yaml")
        if not plan and len(configs) == 1:
            plan = configs[0]
    plan = os.path.expanduser(plan)
    return plan if plan and os.path.isfile(plan) else ""


def steps(plan_path):
    """Step ids (<stage>-<n>), names, and stages that run once (completion.AWK_STEPS, in Python)."""
    try:
        import yaml
        with open(plan_path, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh)
    except Exception:                                   # noqa: BLE001 - completion never fails loudly
        return []
    items = doc.get("pipeline") if isinstance(doc, dict) else doc
    items = [x for x in items or [] if isinstance(x, dict) and x.get("stage")]
    total = {}
    for x in items:
        total[str(x["stage"])] = total.get(str(x["stage"]), 0) + 1
    seen, out = {}, []
    for x in items:
        st = str(x["stage"])
        seen[st] = seen.get(st, 0) + 1
        out.append(f"{st}-{seen[st]}")
        if x.get("name"):
            out.append(str(x["name"]))
        if total[st] == 1:
            out.append(st)
    return out


def values(kind, cur, words, cword, variables=None):
    words = list(words)
    folder, bn = _context(words, cword)
    pattern = bn or "*"
    if kind in ("groups", "methods", "tags"):
        paths = (glob(os.path.join(folder, pattern + ".res.*")) + glob(os.path.join(folder, pattern + ".clu.*"))
                 + glob(os.path.join(folder, "units", "probe_*", "spk_group_*"))
                 + glob(os.path.join(folder, "units", "probe_*", "spk_group_*", "*.clu.*")))
        return names(paths, kind)
    if kind == "sessions":
        out = []
        for f in sorted(glob(os.path.join(folder, "*.yaml"))):
            stem = os.path.basename(f)[: -len(".yaml")]
            if ".fk." not in stem and not stem.startswith("fiber-kit"):
                out.append(stem)
        return out
    if kind == "steps":
        plan = _plan(words, cword, folder, bn)
        return steps(plan) if plan else []
    if kind == "profiles":
        out = list((variables or {}).get("_fk_profiles", "").split())
        for f in sorted(glob(os.path.join(folder, "*.fk.*.yaml"))):
            name = os.path.basename(f).split(".fk.", 1)[1][: -len(".yaml")]
            if name not in out:
                out.append(name)
        return out
    return []
