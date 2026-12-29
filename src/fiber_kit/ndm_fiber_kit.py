#!/usr/bin/env python3
"""ndm_fiber-kit -- fiber-kit as an ndmanager plugin (ndm plugin protocol v1).

Run:        ndm_fiber-kit <session>.yaml [<group>] [stages...]
            With <group>: run that group.  Without one (the ndmanager convention -- programs are invoked
            with just the session parameter file): run every spikeDetection.channelGroup in the session;
            a group that fails is logged (<session>.fiber-kit.failed.tsv) and skipped, and only a run in
            which every group failed fails; with some failed, the exit is $NDM_PARTLY_DONE when
            neurosuite-3's ndm_start sets it (13: partly done, the next run retries them), else 0.  A group already sorted (every .clu of its plan there, the newest
            newer than its .res) is skipped unless flagged for overwrite: parameter overwrite: yes,
            --overwrite, or FK_OVERWRITE=1.  A stage list given is always run.
            Translates to fiber-pipeline (FK_DIR/FK_SESS + group); each stage reads its knobs from the
            session yaml programs[ndm_fiber-kit] entry, a pipeline node's own values first
            ($NDM_NODE_PARAMS, ndm plugin protocol 2).  <session> may be a signal base
            (rat01-es1: the recording with round 1's units subtracted).
Config:     profile (cluster-gates | cluster-morpho | cluster | morpho | rounds | base | exp | best | klusters | klusters-manifold |
            a path; `fk list profiles`): the session's fiber-kit config is written from that profile, with profileOverrides (FK_SESSION_RKK_DIMS=9; FK_AUTO_TUNE=off) applied, as profileFile (default
            fiber-kit.yaml beside the session file) and the run reads it ($FK_CONFIG).  profileUpdate:
            auto (default) rewrites it when the profile, the overrides or the fiber-kit release changed and
            leaves a hand-edited one alone; force always rewrites it; never only writes a missing one.
            Empty profile: nothing is written; ./fiber-kit.yaml is read if present, as before.
            prefix: put before every stage name the plan writes (r3_ -> r3_fc_cluster_final), as fk run
            --prefix: a new sort of the same spikes beside the ones there.
Protocol:   ndm_fiber-kit --ndm-describe [--format yaml]  NDManager program: schema (YAML; the source of truth)
            ndm_fiber-kit --ndm-programs                   the session.yaml `programs:` entry to paste in
            ndm_fiber-kit --ndm-version                    protocol, plugin version, format versions
"""
import os
import subprocess
import sys
import contextlib

try:
    from .config import FiberKitPlugin
    from . import session_yaml
    from . import neuro_io, fiber_pca, fiber_pcatree
except ImportError:
    from config import FiberKitPlugin
    import session_yaml
    import neuro_io
    import fiber_pca
    import fiber_pcatree

# The ndm-plugin-protocol this plugin speaks; contract.yaml `plugin_protocol`.
PROTOCOL = "2"
# contract.yaml `contract`: bumped when plugin_protocol, session_schema or formats change.
CONTRACT = 7


def formats():
    """(name, read, write) for each version-tagged format: the highest version
    read and the version written.  contract.yaml `formats` states the same."""
    return [
        ("pca", fiber_pca.PCAE_VERSION, fiber_pca.PCAE_VERSION),
        ("wti",) + neuro_io.WTI_VERSION,
        ("wtl",) + neuro_io.WTL_VERSION,
        ("tcl",) + neuro_io.TCL_VERSION,
        ("eap",) + neuro_io.EAP_VERSION,
        ("spkc",) + neuro_io.SPKC_VERSION,
        ("nst",) + neuro_io.NST_VERSION,
        ("pct",) + fiber_pcatree.PCT_VERSION,
        ("rsf",) + neuro_io.RSF_VERSION,
    ]


def ndm_version():
    """The --ndm-version answer: the protocol line first (ndmanager's handshake),
    then the plugin version, then one `format <name> <read> <write>` line per
    format (ndmanager warns when they do not match its own)."""
    lines = ["ndm-plugin-protocol %s" % PROTOCOL, "fiber-kit %s" % _version()]
    lines += ["format %s %d %d" % f for f in formats()]
    return "\n".join(lines) + "\n"


def _version():
    try:
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version("fiber-kit")
        except PackageNotFoundError:
            pass
    except Exception:
        pass
    try:                                    # imported from a source checkout
        from . import __version__
        return __version__
    except Exception:
        return "0+unknown"


def _runner():
    """The fiber-pipeline script of this package (plan_steps.runner_path)."""
    try:
        from . import plan_steps
    except ImportError:
        import plan_steps
    return plan_steps.runner_path()


def session_config(session, directory):
    """The session's fiber-kit config from the plugin's profile parameters (see Config in the module
    docstring): its path, None when no profile is set, False on an error (reported)."""
    params = session_yaml.program_parameters(session, FiberKitPlugin.name)
    profile = str(params.get("profile") or "").strip()
    if not profile:
        return None
    try:
        from . import init_config
    except ImportError:
        import init_config
    target = str(params.get("profileFile") or "").strip() or init_config.TARGET
    if not os.path.isabs(target):
        target = os.path.join(directory, target)
    try:
        status, path = init_config.materialize(profile, str(params.get("profileOverrides") or ""), target,
                                               str(params.get("profileUpdate") or "auto").strip())
    except ValueError as e:
        sys.stderr.write("ndm_fiber-kit: %s\n" % e)
        return False
    sys.stderr.write("ndm_fiber-kit: config %s (%s profile): %s\n" % (path, profile, status))
    return path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--ndm-describe":
        fmt = "yaml"
        if "--format" in argv:
            i = argv.index("--format")
            fmt = argv[i + 1] if i + 1 < len(argv) else "yaml"
        if fmt != "yaml":
            sys.stderr.write("ndm_fiber-kit: only --format yaml is supported\n")
            return 2
        sys.stdout.write(FiberKitPlugin.describe())
        return 0
    if argv and argv[0] == "--ndm-programs":
        sys.stdout.write(FiberKitPlugin.programs_entry())
        return 0
    if argv and argv[0] == "--ndm-version":
        sys.stdout.write(ndm_version())
        return 0
    if not argv or argv[0] in ("-h", "--help"):
        sys.stderr.write(__doc__)
        return 0 if argv[:1] in (["-h"], ["--help"]) else 2

    session = argv[0]
    rest = argv[1:]
    p = os.path.abspath(session)
    d = os.path.dirname(p) or "."
    base = os.path.basename(p)
    for ext in (".yaml", ".yml"):
        if base.endswith(ext):
            base = base[:-len(ext)]
            break
    env = dict(os.environ, FK_DIR=d, FK_SESS=base)
    # A spike group already sorted is skipped unless flagged for overwrite: the parameter overwrite
    # (yes), --overwrite on the command line, or FK_OVERWRITE=1.  "Sorted": every .clu the plan writes
    # is there, the newest newer than the group's .res (fiber-pipeline checks, FK_SKIP_DONE=1).  A stage list
    # given on the command line is always run.
    overwrite = "--overwrite" in rest
    rest = [x for x in rest if x != "--overwrite"]
    params = session_yaml.program_parameters(os.path.join(d, base), FiberKitPlugin.name)
    truthy = ("yes", "true", "1", "on")
    # NDM_OVERWRITE=1: ndm_start runs this step again on purpose (its parameters changed since it
    # ran, or NDM_RERUN=1) and wants its outputs made anew -- a skip would leave the old sort under
    # the new parameters.
    overwrite = (overwrite or str(params.get("overwrite") or "").strip().lower() in truthy
                 or str(os.environ.get("FK_OVERWRITE") or "").strip().lower() in truthy
                 or str(os.environ.get("NDM_OVERWRITE") or "").strip() == "1")
    stages_given = [x for x in rest if not x.isdigit()]
    if not overwrite and not stages_given:
        env["FK_SKIP_DONE"] = "1"
    else:
        env.pop("FK_SKIP_DONE", None)
    # prefix: the stage names of this run (fk run --prefix, $FK_PREFIX): a new sort beside the ones there.
    # The check for "already sorted" above reads the plan with it, so it asks for the prefixed stages.
    prefix = str(params.get("prefix") or "").strip()
    if prefix:
        import re
        if not re.fullmatch(r"[A-Za-z0-9_-]+", prefix):
            sys.stderr.write("ndm_fiber-kit: prefix %r: letters, digits, _ and - only (it becomes part of file names)\n" % prefix)
            return 2
        env["FK_PREFIX"] = prefix
    cfg = session_config(os.path.join(d, base), d)
    if cfg is False:
        return 2
    if cfg:
        env["FK_CONFIG"] = cfg

    # explicit group (leading numeric arg): hand straight to fiber-pipeline (exec, single process).
    if rest and rest[0].isdigit():
        try:
            os.execvpe("bash", ["bash", _runner(), *rest], env)
        except FileNotFoundError:
            sys.stderr.write("ndm_fiber-kit: 'fiber-pipeline' not found on PATH (is fiber-kit installed?)\n")
            return 127

    # ndmanager convention: just the session file (no group) -> run every spike group.  `rest`
    # (an optional stage list) is forwarded to each group.
    groups = session_yaml.spike_groups(session)
    if not groups:
        sys.stderr.write("ndm_fiber-kit: no spikeDetection.channelGroups in %s; nothing to run "
                         "(give an explicit group: ndm_fiber-kit <session>.yaml <group>)\n"
                         % os.path.basename(session))
        return 2
    rc = 0
    failed = []
    for g in groups:
        sys.stderr.write("== ndm_fiber-kit: group %d/%d ==\n" % (g, len(groups)))
        try:
            r = subprocess.call(["bash", _runner(), str(g), *rest], env=env)
        except FileNotFoundError:
            sys.stderr.write("ndm_fiber-kit: 'fiber-pipeline' not found on PATH (is fiber-kit installed?)\n")
            return 127
        if r != 0:
            failed.append((g, r)); rc = r
    # A failed group is logged and skipped: the other groups' sorts stand and the pipeline goes on
    # (one group's error stopped every step after this one, the gate included).  The failures are
    # listed in <session>.fiber-kit.failed.tsv (removed when none failed); only a run in which
    # every group failed fails.
    listing = os.path.join(d, base + ".fiber-kit.failed.tsv")
    if failed:
        sys.stderr.write("ndm_fiber-kit: warning: %d of %d group(s) failed and were skipped: %s (listed in %s; "
                         "their errors are above)\n"
                         % (len(failed), len(groups), ", ".join("g%d(exit %d)" % (g, r) for g, r in failed),
                            os.path.basename(listing)))
        try:
            import datetime
            when = datetime.datetime.now().isoformat(timespec="seconds")
            with open(listing, "w") as f:
                f.write("group\texit\twhen\n")
                for g, r in failed:
                    f.write("%d\t%d\t%s\n" % (g, r, when))
        except OSError as e:
            sys.stderr.write("ndm_fiber-kit: could not write %s: %s\n" % (listing, e))
    elif os.path.exists(listing):
        with contextlib.suppress(OSError):
            os.remove(listing)
    if failed and len(failed) == len(groups):
        sys.stderr.write("ndm_fiber-kit: every group failed\n")
        return rc
    # Some failed, some sorted: "partly done" for an ndm_start that knows it (NDM_PARTLY_DONE, the
    # exit code, set by neurosuite-3's ndm_start): the steps after this one run on the sorted groups,
    # and the step is not recorded as done, so the next run runs it again and, the sorted groups
    # skipped, sorts only the failed ones.  Without it, 0 (an older ndm_start takes 13 for a failure).
    if failed:
        code = str(os.environ.get("NDM_PARTLY_DONE") or "").strip()
        if code.isdigit() and int(code) > 0:
            sys.stderr.write("ndm_fiber-kit: partly done (exit %s): the next run of the pipeline retries the "
                             "failed group(s)\n" % code)
            return int(code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
