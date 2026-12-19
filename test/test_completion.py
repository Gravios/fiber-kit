#!/usr/bin/env python3
# test_completion.py -- `fk completion`: the scripts generated from the commands' parsers.
#
#   * bash (and zsh, when installed) accept the scripts; every fiber-* command whose parser can be captured
#     is in them, with fk's subcommands;
#   * the plan's steps by the scripts' awk are the ids, names and once-run stages plan_steps gives, for every
#     shipped profile, in flow and block style;
#   * bash, in a session folder: subcommands, groups, methods, tags (no backups or tables), sessions, steps of
#     the folder's config, --plan on the line winning over it, profiles, --FK_ knobs, choices, `fk set` /
#     `fk install` words, `fk subsession` options; in an empty folder no groups, methods or tags (control);
#   * install: bash writes the file and a link per command, adds a sourcing line only without bash-completion 2
#     (and on macOS), keeps a backup; zsh writes ~/.zfunc/_fk and puts the fpath line BEFORE compinit; a second
#     install leaves the startup file alone; Windows and an unknown shell are refused.
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fiber_kit import completion as comp, plan_steps as ps, init_config as ic   # noqa: E402

fails = 0


def check(cond, what):
    global fails
    print(f"  {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        fails += 1


def expected_steps(path):
    steps = ps.load_steps(path)
    out = set()
    count = {}
    for s in steps:
        count[s["stage"]] = count.get(s["stage"], 0) + 1
    for s in steps:
        out.add(s["id"])
        if s["name"]:
            out.add(s["name"])
        if count[s["stage"]] == 1:
            out.add(s["stage"])
    return out


def awk_steps(path):
    r = subprocess.run(["awk", comp.AWK_STEPS, path], capture_output=True, text=True)
    return set(r.stdout.split())


BLOCK_PLAN = """# a plan in block style
pipeline:
  - stage: fiber-cluster
    name: cluster       # the sort
    out: fc_cluster
  - stage: fiber-realign
    in: fc_cluster
  -
    stage: fiber-realign
    name: "again"
  - {stage: fiber-autosort, in: fc_cluster}
FK_CHUNKS: ""
"""


def main():
    cmds = comp.commands()
    names = [c.path[0] for c in cmds]
    knobs, profiles = comp.knob_names(), comp.profile_names()
    bash = comp.bash_script(cmds, knobs, profiles)
    zsh = comp.zsh_script(cmds, knobs, profiles)
    check(names[0] == "fk" and len(names) >= 70, f"fk and the fiber-* commands are described ({len(names)})")
    for must in ("fiber-autosort", "fiber-cluster", "fiber-lowmix", "fiber-morpho-drift", "fiber-morpho"):
        check(must in names, f"{must} is in the scripts")
    fk = cmds[0]
    subs = [n for names_, _ in fk.subcommands for n in names_]
    check(subs[:6] == ["list", "run", "set", "completion", "install", "subsession"], f"fk's subcommands ({subs})")
    check(knobs and all(k.startswith("FK_") for k in knobs) and "FK_AUTOSORT_THR" in knobs, f"the knobs ({len(knobs)})")
    if shutil.which("bash"):
        r = subprocess.run(["bash", "-n"], input=bash, capture_output=True, text=True)
        check(r.returncode == 0, "bash -n accepts the bash script" + (f": {r.stderr[:200]}" if r.returncode else ""))
    if shutil.which("zsh"):
        r = subprocess.run(["zsh", "-n"], input=zsh, capture_output=True, text=True)
        check(r.returncode == 0, "zsh -n accepts the zsh script" + (f": {r.stderr[:200]}" if r.returncode else ""))
    check(zsh.startswith("#compdef fk fiber-"), "the zsh script is a #compdef file for every command")
    if shutil.which("bash"):
        small = comp.bash_script(comp.commands(include_stages=False), knobs, profiles)
        r = subprocess.run(["bash", "-n"], input=small, capture_output=True, text=True)
        check(r.returncode == 0, "bash -n accepts the fk-only script (no stage aliases)")

    tmp = tempfile.mkdtemp(prefix="fkcomp-")
    try:
        # the plan's steps: awk against plan_steps, every shipped profile, and a block-style plan
        for short in ic.PROFILES:
            path = ic.profile_path(short)
            try:
                want = expected_steps(path)
            except ps.PlanError:
                continue                                     # a profile without a plan
            got = awk_steps(path)
            check(got == want, f"steps of the {short} profile by awk = plan_steps ({len(want)})"
                  + ("" if got == want else f": missing {sorted(want - got)[:4]}, extra {sorted(got - want)[:4]}"))
        bp = os.path.join(tmp, "block.yaml")
        with open(bp, "w") as fh:
            fh.write(BLOCK_PLAN)
        check(awk_steps(bp) == expected_steps(bp), f"steps of a block-style plan by awk = plan_steps ({sorted(awk_steps(bp))})")

        if not shutil.which("bash"):
            return
        sess = os.path.join(tmp, "sess")
        os.makedirs(os.path.join(sess, "units", "probe_0001", "spk_group_0009"))
        for f in ("rat01.yaml", "rat01.res.stderiv.7", "rat01.clu.stderiv.7.fc_cluster",
                  "rat01.clu.stderiv.7.fc_cluster_lowmix", "rat01.clu.cmstd.5.fc_cluster.bak", "rat01.res.5",
                  "rat01.autosort.stderiv.7.fc_x.tsv", "rat01.morpho-clu.stderiv.7.fc_y.tsv"):
            open(os.path.join(sess, f), "w").close()
        shutil.copy(ic.profile_path("cluster"), os.path.join(sess, "rat01.fk.cluster.yaml"))
        empty = os.path.join(tmp, "empty")
        os.makedirs(empty)
        sp = os.path.join(tmp, "fk.bash")
        with open(sp, "w") as fh:
            fh.write(bash)

        def t(cwd, *words):
            drive = (f"source {sp}\nCOMP_WORDS=(" + " ".join(f"'{w}'" for w in words) + ")\n"
                     "COMP_CWORD=$(( ${#COMP_WORDS[@]} - 1 )); COMPREPLY=(); _fk_complete; printf '%s\\n' \"${COMPREPLY[@]}\"\n")
            r = subprocess.run(["bash", "-c", drive], cwd=cwd, capture_output=True, text=True,
                               env={k: v for k, v in os.environ.items() if k != "FK_CONFIG"})
            return [w for w in r.stdout.split("\n") if w]

        check(t(sess, "fk", "") == subs, "fk <tab>: the subcommands")
        check(sorted(t(sess, "fk", "copy", "")) == ["fc_cluster", "fc_cluster_lowmix"], "fk copy <tab>: the stages")
        check(sorted(t(sess, "fk", "ls", "-g", "")) == ["5", "7", "9"], "fk ls -g <tab>: the groups")
        check(sorted(t(sess, "fk", "status", "")) == ["5", "7", "9"], "fk status <tab>: the groups")
        check(t(sess, "fk", "knob", "FK_AUTOSORT_T") == ["FK_AUTOSORT_THR"], "fk knob <tab>: the knobs")
        check("autosort" in subs and "fiber-clean" in subs and "clean" in subs, "fk's stage aliases (fiber-clean in full: fk clean is fk's)")
        check(sorted(t(sess, "fk", "autosort", "rat01", "7", "--in", "")) == ["fc_cluster", "fc_cluster_lowmix"],
              "fk autosort ... <tab>: completes as fiber-autosort")
        check(sorted(t(sess, "fk", "autosort", "rat01", "")) == ["5", "7", "9"], "fk autosort rat01 <tab>: the groups")
        check(sorted(t(sess, "fk", "help", "autos")) == ["autosort"], "fk help <tab>: subcommands and stages")
        check(sorted(t(sess, "fk", "run", "")) == ["5", "7", "9"], f"fk run <tab>: the groups ({t(sess, 'fk', 'run', '')})")
        got = t(sess, "fk", "run", "7", "--from", "")
        check(got and set(got) == expected_steps(os.path.join(sess, "rat01.fk.cluster.yaml")),
              "fk run 7 --from <tab>: the steps of the folder's config")
        check(sorted(t(sess, "fk", "run", "7", "--from", "au")) == ["autoclean", "autosort"], "... by prefix")
        got = t(sess, "fk", "run", "7", "--plan", bp, "--from", "")
        check(set(got) == expected_steps(bp), "--plan on the line wins over the folder's config")
        check(t(sess, "fk", "run", "7", "--FK_AUTOSORT_T") == ["--FK_AUTOSORT_THR"], "fk run --FK_<tab>: the knobs")
        got = t(sess, "fk", "set", "config", "--profile", "")
        check(got[:3] == ["base", "exp", "best"] and "cluster-morpho" in got and got.count("cluster") == 1,
              "fk set config --profile <tab>: the profiles, the folder's config once")
        check(t(sess, "fk", "set", "") == ["config"], "fk set <tab>: config")
        check(t(sess, "fk", "install", "") == ["klusters-plugin", "gpu"], "fk install <tab>")
        check(t(sess, "fk", "completion", "") == ["bash", "zsh", "install"], "fk completion <tab>")
        check(t(sess, "fk", "subsession", "") == ["export", "clean"], "fk subsession <tab>: its own parser")
        check("--clusters" in t(sess, "fk", "subsession", "export", "--"), "fk subsession export --<tab>: its options")
        check(sorted(t(sess, "fiber-autosort", "")) == ["rat01", "units/"], "fiber-autosort <tab>: the sessions and folders")
        check(sorted(t(sess, "fiber-autosort", "rat01", "")) == ["5", "7", "9"], "fiber-autosort rat01 <tab>: the groups")
        check(sorted(t(sess, "fiber-autosort", "rat01", "7", "--clu-method", "")) == ["cmstd", "stderiv"],
              "--clu-method <tab>: the methods")
        check(sorted(t(sess, "fiber-autosort", "rat01", "7", "--in", "")) == ["fc_cluster", "fc_cluster_lowmix"],
              "--in <tab>: the tags, no backups and no tables")
        check(sorted(t(sess, "fiber-autosort", "rat01", "7", "--drift-missing", "")) == ["error", "skip"],
              "an option's choices")
        check("--drift" in t(sess, "fiber-autosort", "rat01", "7", "--dr"), "the options of a stage")
        check("drift" in t(sess, "fiber-morpho", ""), "fiber-morpho <tab>: its subcommands")
        check(t(empty, "fiber-autosort", "x", "") == [] and t(empty, "fiber-autosort", "x", "7", "--in", "") == [],
              "control: an empty folder has no groups and no tags")
        check(t(empty, "fk", "run", "7", "--from", "") == [], "control: no plan, no steps")

        # install
        home = os.path.join(tmp, "home")
        os.makedirs(home)
        script = "# test script\n"
        env = {"SHELL": "/bin/bash", "XDG_DATA_HOME": os.path.join(home, "data")}
        comp.install("bash", home=home, environ=env, platform="darwin", script=script, names=names)
        folder = os.path.join(home, "data", "bash-completion", "completions")
        check(Path(folder, "fk").read_text() == script, "bash: writes the script")
        check(os.path.islink(os.path.join(folder, "fiber-autosort"))
              and os.readlink(os.path.join(folder, "fiber-autosort")) == "fk", "bash: a link per command")
        prof = os.path.join(home, ".bash_profile")
        check(os.path.isfile(prof) and comp._MARK in Path(prof).read_text(), "bash on macOS: a sourcing line in ~/.bash_profile")
        comp.install("bash", home=home, environ=env, platform="darwin", script=script, names=names)
        check(Path(prof).read_text().count(comp._MARK) == 1, "a second install leaves the startup file alone")
        zrc = os.path.join(home, ".zshrc")
        with open(zrc, "w") as fh:
            fh.write("export X=1\nautoload -Uz compinit && compinit\n")
        comp.install("zsh", home=home, environ={"SHELL": "/bin/zsh"}, platform="linux", script=script, names=names)
        text = Path(zrc).read_text()
        check(os.path.isfile(os.path.join(home, ".zfunc", "_fk")), "zsh: writes ~/.zfunc/_fk")
        check(text.index("fpath=(~/.zfunc $fpath)") < text.index("autoload -Uz compinit"), "zsh: fpath before compinit")
        check(text.count("compinit") == 2 and os.path.isfile(zrc + ".fk-backup"), "zsh: no second compinit, a backup kept")
        for bad, kw in (("windows", dict(platform="win32")), ("unknown shell", dict(environ={"SHELL": "/bin/fish"}))):
            try:
                comp.install(home=home, script=script, names=names, **kw)
                check(False, f"{bad} is refused")
            except ValueError:
                check(True, f"{bad} is refused")
        lines = comp.install("bash", home=os.path.join(tmp, "dry"), environ=env, platform="linux", dry_run=True,
                             script=script, names=names)
        check(lines and lines[0].startswith("would write") and not os.path.exists(os.path.join(tmp, "dry", ".bashrc")),
              "--dry-run writes nothing")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
    print(f"test_completion: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    sys.exit(1 if fails else 0)
