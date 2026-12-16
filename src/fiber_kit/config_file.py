"""Which fiber-kit config a run reads: `<session>[-<lineage>].fk.<profile>.yaml`, and the rule that finds it.

Until 0.128.0 a session folder had one config, `./fiber-kit.yaml`, whatever was sorted there and
whatever was run on it.  A session has several recordings, though -- the raw one and each cleaned
version of it, the signal bases `<session>-e`, `<session>-es1` of neurosuite-3's lineage -- and
several things are run on each: a sort, a cleaning round, the morphology stages.  A config is
therefore named for the recording it belongs to and for what it runs:

    <session>.fk.cluster.yaml       the session's `cluster` config (the raw recording, and the
                                    default of its signal bases)
    <session>-e.fk.cluster.yaml     the EMG-cleaned recording's
    <session>-e.fk.morpho.yaml      the same recording's `morpho` config
    <session>-es1.fk.cluster.yaml   ... with the round-1 units subtracted

`<profile>` is a name: the shipped profile the file was written from (`fk set config --profile
morpho`), or one of your own (`--name`).  The files lie beside the session's parameter file.
`resolve()` is the one rule, used by `fk`, `fiber-pipeline` and every stage that loads its knobs:

  1. `$FK_CONFIG`, when set: that file, nothing else is looked for.
  2. With a profile named -- `fk run <group> <profile>`:
       a signal base:   <session>-<lineage>.fk.<profile>.yaml, then <session>.fk.<profile>.yaml;
       the session:     <session>.fk.<profile>.yaml; when there is none and exactly ONE
                        <session>-<lineage>.fk.<profile>.yaml exists, that one -- the run is then
                        that signal base's (the lineage is IMPLIED by the file's name; only where
                        the caller allows it).
     ./fiber-kit.yaml is not read for a named profile.
  3. With no profile named: the recording's config when it has exactly one (the signal base's
     own first, then the session's, then -- implied -- the one signal base that has one);
     several and no way to choose is an error that names them; none: ./fiber-kit.yaml in the
     working directory, as before.

Light on purpose (os, re, glob): the runner calls it before anything else is loaded.  The lineage
grammar is neuro_io's (`with_lineage`, `parse_signal_base`), imported when first needed.
"""
import glob
import os
import re

MARK = ".fk."
EXT = ".yaml"
LEGACY = "fiber-kit.yaml"
PROFILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class ConfigFileError(ValueError):
    """The config cannot be chosen: several candidates, or a lineage that is none."""


def _nio():
    try:
        from . import neuro_io
    except ImportError:                               # pragma: no cover - script use
        import neuro_io
    return neuro_io


def strip_ext(session):
    """A session path without its extension: .yaml / .yml, or the whole .fk.<profile>.yaml of a config."""
    s = str(session).rstrip("/")
    m = re.match(r"^(.*)\.fk\.[A-Za-z0-9][A-Za-z0-9_-]*\.yaml$", s)
    if m:
        return m.group(1)
    for ext in (".yaml", ".yml"):
        if s.endswith(ext):
            return s[:-len(ext)]
    return s


def profile_name(name):
    """A profile name as it stands in a file name; ConfigFileError when it cannot."""
    n = str(name or "").strip()
    if not PROFILE_RE.match(n):
        raise ConfigFileError(f"'{name}' cannot name a config: letters, digits, '-' and '_' "
                              "(<session>.fk.<profile>.yaml)")
    return n


def name_for(base, profile):
    """The config of a session or signal base for a profile: <base>.fk.<profile>.yaml."""
    return strip_ext(base) + MARK + profile_name(profile) + EXT


def configs(base):
    """{profile: path} of the configs of ONE recording: <base>.fk.<profile>.yaml."""
    b = strip_ext(base)
    out = {}
    for p in sorted(glob.glob(glob.escape(b) + MARK + "*" + EXT)):
        prof = p[len(b) + len(MARK):-len(EXT)]
        if PROFILE_RE.match(prof):
            out[prof] = p
    return out


def split_base(session, lineage=""):
    """(root, lineage) of a session path and an optional lineage.

    The lineage can come three ways and they must agree: the `lineage` argument, the name itself
    when it is a signal base of a session whose parameter file is there (neuro_io.parse_signal_base),
    or -- with no parameter file to tell -- a name ending in `-<codes>` when `lineage` repeats it.
    """
    nio = _nio()
    s = strip_ext(session)
    try:
        base = nio.with_lineage(s, lineage)
    except ValueError as e:
        raise ConfigFileError(str(e)) from None
    root, codes = nio.parse_signal_base(base)
    if codes:
        return root, "".join(codes)
    lin = str(lineage or "").strip().lstrip("-")
    if lin and base.endswith("-" + lin):              # no parameter file beside it: take the caller's word
        return base[:-len(lin) - 1], lin
    return base, ""


def signal_configs(root, profile=None):
    """{(lineage, profile): path} of the configs of a session's signal bases,
    <root>-<lineage>.fk.<profile>.yaml; one profile's when `profile` is given."""
    nio = _nio()
    out = {}
    for p in sorted(glob.glob(glob.escape(root) + "-*" + MARK + "*" + EXT)):
        rest = p[len(root) + 1:-len(EXT)]
        lin, sep, prof = rest.partition(MARK)
        if sep and nio._LINEAGE_RE.match(lin) and PROFILE_RE.match(prof) and profile in (None, prof):
            out[(lin, prof)] = p
    return out


def _several(what, paths, hint):
    return ConfigFileError(f"{what} has several configs (" + ", ".join(os.path.basename(p) for p in paths)
                           + f"): {hint}")


def resolve(session=None, lineage="", profile="", cwd=None, env=None, allow_implied=False):
    """The config of a run.  Returns a dict:

      path     the file, or None when there is none (built-in defaults; for a named profile the
               caller may then take the shipped profile of that name)
      source   'FK_CONFIG' | 'signal base' | 'session' | 'implied' | 'legacy' | 'none'
      base     the session or signal base the run is on (<dir>/<session>[-<lineage>])
      lineage  its lineage ('' for the session itself)
      profile  the config's profile name ('' for $FK_CONFIG, ./fiber-kit.yaml and none)
      implied  True when the lineage came from the config's name

    session: a path without extension; None = <cwd>/<name of cwd>, the runner's default.
    allow_implied: let a config's name choose the signal base (fk, fiber-pipeline); a stage called
    by hand names its own base and does not.  Raises ConfigFileError when the choice is not possible.
    """
    env = os.environ if env is None else env
    cwd = os.path.abspath(cwd or os.getcwd())
    if session is None:
        session = os.path.join(cwd, os.path.basename(cwd))
    root, lin = split_base(session, lineage)
    base = f"{root}-{lin}" if lin else root
    prof = profile_name(profile) if str(profile or "").strip() else ""
    out = dict(path=None, source="none", base=base, lineage=lin, profile="", implied=False)
    explicit = (env.get("FK_CONFIG") or "").strip()
    if explicit:
        out.update(path=explicit, source="FK_CONFIG")
        return out
    legacy = os.path.join(cwd, LEGACY)
    sname, bname = os.path.basename(root), os.path.basename(base)

    def found(path, source, p, **kw):
        out.update(path=path, source=source, profile=p, **kw)
        return out

    if prof:                                           # ── a named profile ──
        if lin and os.path.isfile(name_for(base, prof)):
            return found(name_for(base, prof), "signal base", prof)
        if os.path.isfile(name_for(root, prof)):
            return found(name_for(root, prof), "session", prof)
        if not lin and allow_implied:
            sig = signal_configs(root, prof)
            if len(sig) == 1:
                ((l1, _), p1), = sig.items()
                return found(p1, "implied", prof, lineage=l1, base=f"{root}-{l1}", implied=True)
            if len(sig) > 1:
                raise _several(f"{sname}, profile {prof},", sig.values(), "say which recording with --lineage")
        return out
    # ── no profile named: the recording's one config ──
    if lin:
        own = configs(base)
        if len(own) == 1:
            (p1, f1), = own.items()
            return found(f1, "signal base", p1)
        if len(own) > 1:
            raise _several(bname, own.values(), "say which: fk run <group> <profile>")
    ses = configs(root)
    if len(ses) == 1:
        (p1, f1), = ses.items()
        return found(f1, "session", p1)
    if len(ses) > 1:
        raise _several(sname, ses.values(), "say which: fk run <group> <profile>")
    if not lin and allow_implied:
        sig = signal_configs(root)
        if len(sig) == 1:
            ((l1, p1), f1), = sig.items()
            return found(f1, "implied", p1, lineage=l1, base=f"{root}-{l1}", implied=True)
        if len(sig) > 1 and not os.path.isfile(legacy):
            raise _several(sname, sig.values(), "say which: fk run <group> <profile> [--lineage <codes>]")
    if os.path.isfile(legacy):
        out.update(path=legacy, source="legacy")
    return out


def argv_session(argv):
    """(session, lineage) a stage's own command line names: its first positional argument and a
    --lineage, or (None, '').  For a stage called by hand, which loads its knobs before it parses."""
    sess, lin = None, ""
    it = iter(range(len(argv)))
    for i in it:
        a = argv[i]
        if a == "--lineage" and i + 1 < len(argv):
            lin = argv[i + 1]; next(it, None)
        elif a.startswith("--lineage="):
            lin = a.split("=", 1)[1]
        elif a.startswith("-"):
            continue
        elif sess is None:
            sess = a
    return sess, lin


def for_stage(argv=None, cwd=None, env=None):
    """The config path of a stage called by hand as `<stage> <session> ...`, or None.  Never raises:
    a stage that cannot tell says so on stderr and falls back to ./fiber-kit.yaml, as before."""
    import sys
    legacy = os.path.join(os.path.abspath(cwd or os.getcwd()), LEGACY)
    try:
        sess, lin = argv_session(list(sys.argv[1:] if argv is None else argv))
        if sess is None:
            return legacy if os.path.isfile(legacy) else None
        return resolve(sess, lin, cwd=cwd, env=env)["path"]
    except ConfigFileError as e:
        print(f"fiber-kit: {e} -- or set FK_CONFIG; "
              + ("./fiber-kit.yaml is read" if os.path.isfile(legacy) else "built-in defaults are used"),
              file=sys.stderr)
    except Exception:                                 # noqa: BLE001 - see the docstring
        pass
    return legacy if os.path.isfile(legacy) else None


def main(argv=None):
    """`python -m fiber_kit.config_file [--session B] [--lineage L] [--profile P] [--strict]`.
    Prints three lines -- the config path (empty = none), the base the run is on, and how it was
    found -- and exits 2 with the reason when the choice is not possible."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="fiber_kit.config_file")
    ap.add_argument("--session", default=None)
    ap.add_argument("--lineage", default="")
    ap.add_argument("--profile", default="")
    ap.add_argument("--strict", action="store_true", help="no lineage implied by a config's name")
    a = ap.parse_args(argv)
    try:
        r = resolve(a.session, a.lineage, a.profile, allow_implied=not a.strict)
    except ConfigFileError as e:
        print(f"fiber-kit: {e}", file=sys.stderr)
        return 2
    print(r["path"] or ""); print(r["base"]); print(r["source"])
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
