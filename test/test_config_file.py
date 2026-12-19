"""Configs named for the recording and the profile: <session>[-<lineage>].fk.<profile>.yaml (0.128.0).

  * config_file.resolve, the one rule: $FK_CONFIG first; a named profile -> the signal base's file,
    then the session's, then (where allowed) the one signal base that has it, its lineage implied;
    no profile -> the recording's one config, an error naming them when there are several, and
    ./fiber-kit.yaml when there is none (negative controls: a named profile never reads
    ./fiber-kit.yaml; no lineage is implied for a stage called by hand);
  * `fk set config --profile P [--lineage L] [--name N]` writes that file in a session folder, and
    ./fiber-kit.yaml where there is no session, as before;
  * `fk run <group> <profile>` runs the recording's config of that name on the recording its name
    says; a word that names no config is a plan step, as before; `fk run <group>` with one config
    needs no name and with several asks which; `fk list <profile>` shows its plan;
  * fiber-pipeline finds the same file by itself and takes --profile / --lineage;
  * a stage called by hand loads the knobs of the recording it is called on;
  * a folder with ./fiber-kit.yaml alone behaves as before (same plan, no signal base).
"""
import io
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "src")
PIPE = os.path.join(ROOT, "scripts", "fiber-pipeline")
sys.path.insert(0, SRC)
from fiber_kit import config_file as cf, config as cfgmod, init_config as ic      # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def fk(*args, cwd, env=None):
    e = dict(os.environ, PYTHONPATH=SRC)
    for k in [k for k in e if k.startswith("FK_")]:
        e.pop(k)
    e.update(env or {})
    return subprocess.run([sys.executable, "-c", "from fiber_kit.plan_steps import main; import sys; sys.exit(main(sys.argv[1:]))", *args],
                          cwd=cwd, env=e, capture_output=True, text=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "rat01"); os.makedirs(d)
        s = os.path.join(d, "rat01")
        with open(s + ".yaml", "w") as fh:
            fh.write("acquisitionSystem: {nChannels: 8, samplingRate: 30000}\n")

        def touch(name, text="FK_X: 1\n"):
            with open(os.path.join(d, name), "w") as fh:
                fh.write(text)

        def r(**k):
            try:
                o = cf.resolve(s, cwd=d, env=k.pop("env", {}), **k)
            except cf.ConfigFileError as e:
                return ("ERR", str(e))
            return (os.path.basename(o["path"]) if o["path"] else None, o["source"], os.path.basename(o["base"]), o["profile"], o["implied"])
        check(cf.name_for(s + "-e", "morpho") == s + "-e.fk.morpho.yaml" and cf.strip_ext(s + "-e.fk.morpho.yaml") == s + "-e", "the name: <session>-<lineage>.fk.<profile>.yaml")
        check(r() == (None, "none", "rat01", "", False), "nothing there: no config")
        touch("fiber-kit.yaml")
        check(r()[:2] == ("fiber-kit.yaml", "legacy"), "./fiber-kit.yaml alone is read, as before")
        touch("rat01-e.fk.morpho.yaml")
        check(r(lineage="e") == ("rat01-e.fk.morpho.yaml", "signal base", "rat01-e", "morpho", False), "the signal base's one config is its config")
        check(r(allow_implied=True) == ("rat01-e.fk.morpho.yaml", "implied", "rat01-e", "morpho", True), "the only config beside the session is a cleaned recording's: the lineage is implied")
        check(r()[:2] == ("fiber-kit.yaml", "legacy"), "not for a stage called by hand, which names its own base (negative control)")
        check(r(profile="cluster")[:2] == (None, "none"), "a named profile that is not there is not ./fiber-kit.yaml (negative control)")
        touch("rat01-e.fk.cluster.yaml")
        e = r(lineage="e")
        check(e[0] == "ERR" and "rat01-e.fk.cluster.yaml" in e[1] and "rat01-e.fk.morpho.yaml" in e[1] and "fk run <group> <profile>" in e[1], "two configs for a recording and none named: an error that names them")
        check(r(lineage="e", profile="cluster")[:4] == ("rat01-e.fk.cluster.yaml", "signal base", "rat01-e", "cluster"), "named, it is found")
        touch("rat01.fk.cluster.yaml")
        check(r()[:4] == ("rat01.fk.cluster.yaml", "session", "rat01", "cluster"), "the session's own config")
        check(r(lineage="es1")[:4] == ("rat01.fk.cluster.yaml", "session", "rat01-es1", "cluster"), "a signal base without a config of its own takes the session's")
        check(r(profile="cluster", lineage="e")[0] == "rat01-e.fk.cluster.yaml" and r(profile="cluster")[0] == "rat01.fk.cluster.yaml", "its own comes before the session's")
        check(r(profile="morpho", allow_implied=True)[:3] == ("rat01-e.fk.morpho.yaml", "implied", "rat01-e"), "a profile only a cleaned recording has implies that recording")
        touch("rat01-es1.fk.morpho.yaml")
        e = r(profile="morpho", allow_implied=True)
        check(e[0] == "ERR" and "--lineage" in e[1], "two cleaned recordings have it: say which with --lineage")
        check(r(profile="morpho", lineage="es1")[0] == "rat01-es1.fk.morpho.yaml", "and with --lineage it is found")
        check(r(env={"FK_CONFIG": "/x/y.yaml"})[:2] == ("y.yaml", "FK_CONFIG") and r(profile="morpho", lineage="e", env={"FK_CONFIG": "/x/y.yaml"})[1] == "FK_CONFIG", "$FK_CONFIG wins over everything")
        e = r(lineage="zz")
        check(e[0] == "ERR" and "cleaning codes" in e[1], "codes that are no lineage are refused")
        try:
            cf.name_for(s, "a b"); ok = False
        except cf.ConfigFileError:
            ok = True
        check(ok, "a profile name that cannot be in a file name is refused")
        check(sorted(cf.configs(s)) == ["cluster"] and sorted(cf.signal_configs(s)) == [("e", "cluster"), ("e", "morpho"), ("es1", "morpho")], "configs() / signal_configs() list them")

        # ── a stage called by hand loads the knobs of its recording ──
        for f in os.listdir(d):
            if ".fk." in f or f == "fiber-kit.yaml":
                os.remove(os.path.join(d, f))
        touch("rat01-e.fk.morpho.yaml", "FK_MORPHO_STEP: 7\n"); touch("rat01.fk.cluster.yaml", "FK_MORPHO_STEP: 9\n")
        code = "import sys; from fiber_kit import config as c; print(c.load_global_config().get('FK_MORPHO_STEP'))"
        env = dict(os.environ, PYTHONPATH=SRC); env.pop("FK_CONFIG", None)
        run = lambda *a, **k: subprocess.run([sys.executable, "-c", code, *a], cwd=d, env=k.get("env", env), capture_output=True, text=True).stdout.strip()      # noqa: E731
        check(run("rat01-e", "7") == "7" and run("rat01", "7", "--lineage", "e") == "7", "a stage called on rat01-e (or rat01 --lineage e) reads rat01-e.fk.morpho.yaml")
        check(run("rat01", "7") == "9", "called on rat01 it reads rat01.fk.cluster.yaml")
        check(run("rat01", "7", env=dict(env, FK_CONFIG=os.path.join(d, "rat01-e.fk.morpho.yaml"))) == "7", "$FK_CONFIG wins for a stage too")
        check(run("other", "7") == "None", "called on another session: no config (negative control)")

        # ── fk set config ──
        for f in os.listdir(d):
            if ".fk." in f:
                os.remove(os.path.join(d, f))
        a = fk("set", "config", "--profile", "morpho", "--lineage", "e", cwd=d)
        check(a.returncode == 0 and os.path.isfile(s + "-e.fk.morpho.yaml") and "fk run <elec> morpho" in a.stdout, "fk set config --profile morpho --lineage e writes rat01-e.fk.morpho.yaml" + ("" if a.returncode == 0 else ": " + a.stderr[-200:]))
        a = fk("set", "config", "--profile", "cluster", cwd=d)
        check(a.returncode == 0 and os.path.isfile(s + ".fk.cluster.yaml"), "without --lineage: rat01.fk.cluster.yaml")
        a = fk("set", "config", "--profile", "cluster", "--name", "mine", "--lineage", "e", cwd=d)
        check(a.returncode == 0 and os.path.isfile(s + "-e.fk.mine.yaml"), "--name gives the config a name of its own")
        a = fk("set", "config", "--profile", "cluster", cwd=d)
        check(a.returncode == 1 and "already exists" in a.stderr, "an existing config is not overwritten without --force")
        a = fk("set", "config", "--profile", "morpho", "--lineage", "q", cwd=d)
        check(a.returncode == 2 and "cleaning codes" in a.stderr, "a lineage that is none is refused")
        bare = os.path.join(tmp, "bare"); os.makedirs(bare)
        a = fk("set", "config", "--profile", "cluster", cwd=bare)
        check(a.returncode == 0 and os.path.isfile(os.path.join(bare, "fiber-kit.yaml")) and "fiber-kit.yaml" in a.stdout, "outside a session folder: ./fiber-kit.yaml, as before")
        a = fk("list", "profiles", cwd=d)
        check(a.returncode == 0 and "rat01-e.fk.morpho.yaml: the morpho profile" in a.stdout and "rat01.fk.cluster.yaml: the cluster profile" in a.stdout, "fk list profiles names the session's configs")

        # ── fk run / fk list ──
        a = fk("run", "7", "morpho", "--dry-run", cwd=d)
        o = a.stdout + a.stderr
        check(a.returncode == 0 and "config " in o and "rat01-e.fk.morpho.yaml" in o and "signal base rat01-e" in o and "fiber-morpho-localize rat01-e 7" in o and "fiber-cluster" not in o,
              "fk run 7 morpho: the morpho config, on the recording its name says" + ("" if a.returncode == 0 else ": " + a.stderr[-300:]))
        a = fk("run", "7", "cluster", "--dry-run", cwd=d)
        o = a.stdout + a.stderr
        check(a.returncode == 0 and "rat01.fk.cluster.yaml (session)" in o and "fiber-cluster rat01 7" in o and "signal base" not in o, "fk run 7 cluster: the session's cluster config, on the raw recording")
        a = fk("run", "7", "cluster", "--lineage", "es1", "--dry-run", cwd=d)
        check(a.returncode == 0 and "fiber-cluster rat01-es1 7" in a.stdout and "rat01.fk.cluster.yaml" in a.stderr, "--lineage es1: the same config, on rat01-es1")
        a = fk("run", "7", "mine", "--dry-run", cwd=d)
        check(a.returncode == 0 and "fiber-cluster rat01-e 7" in a.stdout, "a config with a name of its own runs by that name")
        a = fk("run", "7", "morpho", "pack", "--dry-run", cwd=d)
        check(a.returncode == 0 and "fiber-morpho-pack rat01-e 7" in a.stdout and "fiber-morpho-localize rat01-e" not in a.stdout, "fk run 7 morpho pack: one step of that config")
        a = fk("run", "7", "--dry-run", cwd=d)
        check(a.returncode == 0 and "fiber-cluster rat01 7" in a.stdout and "rat01.fk.cluster.yaml" in a.stderr, "no name: the raw recording's one config, whatever its cleaned recordings have")
        a = fk("run", "7", "--lineage", "e", "--dry-run", cwd=d)
        check(a.returncode != 0 and "several configs" in a.stderr and "fk run <group> <profile>" in a.stderr, "rat01-e has two configs and none is named: fk asks which")
        a = fk("list", "morpho", cwd=d)
        check(a.returncode == 0 and "rat01-e.fk.morpho.yaml" in a.stdout and "fiber-morpho-pack" in a.stdout, "fk list morpho shows that config's plan")
        a = fk("run", "7", "--profile", "rounds", "--dry-run", cwd=d)
        check(a.returncode == 0 and "fiber-rounds rat01 7" in a.stdout, "--profile with no such config here: the shipped profile, as before")
        os.remove(s + ".fk.cluster.yaml"); os.remove(s + "-e.fk.mine.yaml")
        a = fk("run", "7", "--dry-run", cwd=d)
        check(a.returncode == 0 and "fiber-morpho-localize rat01-e 7" in a.stdout and "(implied)" in a.stderr, "one config: fk run 7 needs no name, and runs on the recording the name says")

        # ── fiber-pipeline by itself ──
        env = dict(os.environ, PYTHONPATH=SRC, FK_DRYRUN="1")
        for k in [k for k in env if k.startswith("FK_") and k != "FK_DRYRUN"]:
            env.pop(k)
        p = subprocess.run(["bash", PIPE, "7", "--dry-run"], cwd=d, env=env, capture_output=True, text=True)
        check(p.returncode == 0 and "rat01-e.fk.morpho.yaml (implied)" in p.stderr and "fiber-morpho-localize rat01-e 7" in p.stdout, "fiber-pipeline 7 finds the same config and the same recording" + ("" if p.returncode == 0 else ": " + p.stderr[-300:]))
        ic.set_profile("cluster", os.path.join(d, "rat01.fk.cluster.yaml"), err=io.StringIO(), out=io.StringIO())
        p = subprocess.run(["bash", PIPE, "7", "--profile", "cluster", "--lineage", "e", "--dry-run"], cwd=d, env=env, capture_output=True, text=True)
        check(p.returncode == 0 and "rat01.fk.cluster.yaml (session)" in p.stderr and "fiber-cluster rat01-e 7" in p.stdout, "fiber-pipeline --profile cluster --lineage e")
        p = subprocess.run(["bash", PIPE, "7", "--profile", "nope", "--dry-run"], cwd=d, env=env, capture_output=True, text=True)
        check(p.returncode != 0 and "no config rat01.fk.nope.yaml" in p.stderr, "fiber-pipeline --profile with no such config is refused")

        # ── legacy folder: nothing changes ──
        leg = os.path.join(tmp, "rat02"); os.makedirs(leg)
        with open(os.path.join(leg, "rat02.yaml"), "w") as fh:
            fh.write("x: 1\n")
        ic.set_profile("cluster", os.path.join(leg, "fiber-kit.yaml"), err=io.StringIO(), out=io.StringIO())
        a = fk("run", "7", "--dry-run", cwd=leg); b = fk("run", "7", "cluster", "--dry-run", cwd=leg)
        check(a.returncode == 0 and "fiber-cluster rat02 7" in a.stdout and "config " not in a.stderr and "signal base" not in a.stderr, "a folder with ./fiber-kit.yaml alone runs as before, without a word")
        nsteps = re.search(r"step 1/(\d+) · cluster", b.stdout)          # the cluster plan's length is the profile's business
        check(b.returncode == 0 and nsteps is not None and f"step 2/{nsteps.group(1)}" not in b.stdout,
              "and there `fk run 7 cluster` is still the plan step named cluster")
        check(cfgmod.load_global_config(os.path.join(leg, "fiber-kit.yaml")).get("FK_CLUSTER_REASSIGN") == "cnn", "load_global_config(path) is unchanged")

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
