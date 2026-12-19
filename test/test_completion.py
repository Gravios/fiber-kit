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
    spec = comp.spec()
    cmds = spec.commands
    names = [c.path[0] for c in cmds]
    knobs = comp.knob_names()
    bash = comp.lc.bash_script(spec)
    zsh = comp.lc.zsh_script(spec)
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
        small = comp.lc.bash_script(comp.spec(include_stages=False))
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
        check(t(sess, "fk", "knob", "FK_AUTOSORT_TH") == ["FK_AUTOSORT_THR"], "fk knob <tab>: the knobs")
        check({"FK_AUTOSORT_THR", "FK_AUTOSORT_TOP_CH"} <= set(t(sess, "fk", "knob", "FK_AUTOSORT_T")),
              "fk knob <tab>: every knob with the prefix")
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
        check(t(sess, "fk", "run", "7", "--FK_AUTOSORT_TH") == ["--FK_AUTOSORT_THR"], "fk run --FK_<tab>: the knobs")
        got = t(sess, "fk", "set", "config", "--profile", "")
        check(got[:3] == ["base", "exp", "best"] and "cluster-morpho" in got and got.count("cluster") == 1,
              "fk set config --profile <tab>: the profiles, the folder's config once")
        check(t(sess, "fk", "set", "") == ["config"], "fk set <tab>: config")
        check(t(sess, "fk", "install", "") == ["completion", "klusters-plugin", "gpu"], "fk install <tab>")
        check(t(sess, "fk", "completion", "") == ["bash", "zsh", "powershell", "install"], "fk completion <tab>")
        check("--shell" in t(sess, "fk", "install", "completion", "--sh"), "fk install completion --sh<tab>")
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

        # PowerShell: cli-lexicon's lookup in Python, fk's kinds from completion_values.py (loaded alone)
        data = comp.lc.tree(spec)

        def p(cwd, *words):
            here = os.getcwd()
            os.chdir(cwd)
            try:
                return [x[0] for x in comp.lc.complete(data, list(words), len(words) - 1)]
            finally:
                os.chdir(here)
        same = [(sess, "fk", ""), (sess, "fk", "copy", ""), (sess, "fk", "ls", "-g", ""), (sess, "fk", "status", ""),
                (sess, "fk", "knob", "FK_AUTOSORT_T"), (sess, "fk", "autosort", "rat01", "7", "--in", ""),
                (sess, "fk", "autosort", "rat01", ""), (sess, "fk", "run", ""), (sess, "fk", "run", "7", "--from", ""),
                (sess, "fk", "run", "7", "--plan", bp, "--from", ""), (sess, "fk", "set", "config", "--profile", ""),
                (sess, "fk", "completion", ""), (sess, "fiber-autosort", "rat01", ""),
                (sess, "fiber-autosort", "rat01", "7", "--clu-method", ""), (sess, "fiber-autosort", "rat01", "7", "--in", ""),
                (empty, "fiber-autosort", "x", "7", "--in", ""), (empty, "fk", "run", "7", "--from", "")]
        for case in same:
            got, want = sorted(w.rstrip("/") for w in p(*case)), sorted(w.rstrip("/") for w in t(*case))  # folders: x/ vs x
            check(got == want, f"PowerShell = bash: {' '.join(case[1:])}<tab>" + ("" if got == want else f": only PowerShell {sorted(set(got) - set(want))}, only bash {sorted(set(want) - set(got))}"))
        check("rat01" in p(sess, "fiber-autosort", ""), "PowerShell: the sessions")
        ps_text = comp.completion_script("powershell")
        check(ps_text.startswith(f"# powershell completion for fiber-kit {comp._version()} (fk)")
              and "'fiber-autosort', 'fiber-autosort.exe'" in ps_text, "PowerShell: the script, every command")
        r = subprocess.run([sys.executable, "-X", "importtime", os.path.join(os.path.dirname(comp.__file__),
                            "completion_values.py")], capture_output=True, text=True)
        check("sklearn" not in r.stderr and "fiber_kit" not in r.stderr, "completion_values.py imports no fiber_kit, no sklearn")
        check(comp.lc.bash32_problems(bash) == [], "macOS: the bash script has nothing bash 3.2 lacks")

        # install (the engine's own behavior is cli-lexicon's test_completion)
        home = os.path.join(tmp, "home")
        os.makedirs(home)
        env = {"SHELL": "/bin/bash", "XDG_DATA_HOME": os.path.join(home, "data")}
        comp.install("bash", home=home, environ=env, platform="linux")
        folder = os.path.join(home, "data", "bash-completion", "completions")
        check(Path(folder, "fk").read_text().startswith(f"# bash completion for fiber-kit {comp._version()} (fk)"),
              "install: the script, stamped with fiber-kit's version")
        check(os.path.islink(os.path.join(folder, "fiber-autosort")), "install: a link per command")
        check(comp.installed(home, env) == [(os.path.join(folder, "fk"), comp._version())], "installed(): path and version")
        import contextlib
        import io

        def fk(*args):
            out, err = io.StringIO(), io.StringIO()
            env_was = {k: os.environ.get(k) for k in ("HOME", "XDG_DATA_HOME", "SHELL")}
            os.environ.update({"HOME": home, "XDG_DATA_HOME": os.path.join(home, "data2"), "SHELL": "/bin/bash"})
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = ps.main(list(args))
            finally:
                for k, v in env_was.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            return rc, out.getvalue(), err.getvalue()
        rc, out, err = fk("install", "completion", "--shell", "bash", "-n")
        check(rc in (0, None) and out.startswith("would write") and "data2" in out and not err,
              "fk install completion -n: says, writes nothing")
        check(not os.path.exists(os.path.join(home, "data2")), "... and nothing is written")
        rc, out, err = fk("completion", "install", "--shell", "bash", "-n")
        check(rc in (0, None) and out.startswith("would write") and "is now `fk install completion`" in err,
              "fk completion install: the old form still works, with a note")
        try:
            comp.install(home=home, environ={"SHELL": "/bin/fish"})
            check(False, "an unknown shell is refused")
        except ValueError:
            check(True, "an unknown shell is refused")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
    print(f"test_completion: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    sys.exit(1 if fails else 0)
