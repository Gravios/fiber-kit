"""FK_AUTO_TUNE: the performance knobs from this machine's cores and memory.

Checked: the mode words (off by default; on, report, yes; anything else refused); the values for a few
machines (the memory caps bind on a small machine, the cores on a large one; a cgroup quota caps the
cores); off returns the yaml as it is, on overrides it, report changes nothing but says what on would set;
an exported FK_* variable is never overridden (NEGATIVE CONTROL: a knob outside the list -- a tuning knob --
is never touched); the machine record of THIS host is used, another host's is not; a stage reading the
config directly (config.load_global_config / knob_value) sees the tuned value; and the runner's export
block (the Python in scripts/fiber-pipeline) exports the tuned value and logs the change.
"""
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
TMP = tempfile.mkdtemp(prefix="fk-at-")
os.environ["FIBER_KIT_MACHINE_FILE"] = os.path.join(TMP, "machine.yaml")
for k in list(os.environ):
    if k.startswith("FK_"):
        del os.environ[k]
from fiber_kit import auto_tune as at       # noqa: E402
from fiber_kit import config as cfgmod      # noqa: E402
from fiber_kit import gpu_install as gi     # noqa: E402

ok = 0


def check(name, cond, extra=""):
    global ok
    if not cond:
        print(f"  FAIL {name} {extra}")
        sys.exit(1)
    ok += 1
    print(f"  ok  {name}")


check("mode: off by default; on / report / yes / 1 read; anything else refused",
      at.mode({}, {}) == "off" and at.mode({"FK_AUTO_TUNE": "on"}, {}) == "on"
      and at.mode({}, {"FK_AUTO_TUNE": "report"}) == "report" and at.mode({"FK_AUTO_TUNE": "yes"}, {}) == "on"
      and at.mode({"FK_AUTO_TUNE": "on"}, {"FK_AUTO_TUNE": "off"}) == "off")
try:
    at.mode({"FK_AUTO_TUNE": "maybe"}, {})
    check("an unknown mode is refused", False)
except SystemExit as e:
    check("an unknown mode is refused", "FK_AUTO_TUNE" in str(e))

v = at.values({}, 128, 32.0)
check("128 cores, 32 GiB: memory caps the chunk jobs (32 / 4 GiB = 8) and the workers (32)",
      v["FK_REFINE_CHUNK_JOBS"] == 8 and v["FK_POLISH_JOBS"] == 32 and v["FK_STOCH_JOBS"] == 32
      and v["FK_REFINE_AB_JOBS"] == 128 and v["FK_SESSION_JOBS"] == 1 and v["FK_CONSENSUS_JOBS"] == 1, v)
v = at.values({}, 16, 256.0)
check("16 cores, 256 GiB: the cores cap everything", v["FK_REFINE_CHUNK_JOBS"] == 16 and v["FK_POLISH_JOBS"] == 16, v)
v = at.values({"FK_SESSION_JOB_MEM_GIB": 8}, 64, 64.0)
check("the yaml's FK_SESSION_JOB_MEM_GIB sets the chunk budget (64 / 8 = 8)", v["FK_REFINE_CHUNK_JOBS"] == 8, v)

host = platform.node()
rec = dict(host=host, recorded="t0", cpus=dict(logical=64, physical=32, usable=64, quota=12.0),
           memory=dict(total_mib=262144, limit_mib=49152, usable_mib=49152))
cores, ram, src = at.machine(rec)
check("this host's record: cores capped by the cgroup quota (12), RAM the cgroup limit (48 GiB)",
      cores == 12 and ram == 48.0 and "record" in src, (cores, ram, src))
cores2, ram2, src2 = at.machine(dict(rec, host="another-host"))
check("another host's record is not used: a probe instead", "probe" in src2 and cores2 >= 1)

yaml_cfg = {"FK_AUTO_TUNE": "off", "FK_POLISH_JOBS": 1, "FK_REFINE_CHUNK_JOBS": 1, "FK_SPLIT_DIP_P": 0.05}
out, ch = at.apply(yaml_cfg, env={}, rec=rec)
check("off: the yaml as written (the same object), nothing changed", out is yaml_cfg and ch == {})
out, ch = at.apply(dict(yaml_cfg, FK_AUTO_TUNE="on"), env={}, rec=rec)
check("on: the performance knobs from the machine (12 cores, 48 GiB)",
      out["FK_POLISH_JOBS"] == 12 and out["FK_REFINE_CHUNK_JOBS"] == 12 and ch["FK_POLISH_JOBS"] == (1, 12))
check("NEGATIVE CONTROL: a knob outside the list is never touched", out["FK_SPLIT_DIP_P"] == 0.05
      and set(ch) <= set(at.KNOBS))
out, ch = at.apply(dict(yaml_cfg, FK_AUTO_TUNE="on"), env={"FK_POLISH_JOBS": "3"}, rec=rec)
check("an exported FK_* variable is the caller's choice: not overridden", out["FK_POLISH_JOBS"] == 1
      and "FK_POLISH_JOBS" not in ch)
logs = []
out, ch = at.apply(dict(yaml_cfg, FK_AUTO_TUNE="report"), env={}, rec=rec, log=logs.append)
check("report: nothing changed, the log says what on would set",
      out["FK_POLISH_JOBS"] == 1 and "would set" in logs[0] and "FK_POLISH_JOBS=12 (was 1)" in logs[0], logs)

# a stage reading the config directly
gi.write_record(dict(rec, checks={}, gpus=[], packages={}))
cfgp = os.path.join(TMP, "fiber-kit.yaml")
with open(cfgp, "w") as f:
    f.write("FK_AUTO_TUNE: on\nFK_POLISH_JOBS: 1\nFK_SPLIT_DIP_P: 0.05\n")
os.environ["FK_CONFIG"] = cfgp
g = cfgmod.load_global_config()
check("a stage's config read (load_global_config, knob_value) sees the tuned value",
      g["FK_POLISH_JOBS"] == 12 and cfgmod.knob_value("FK_POLISH_JOBS", int, 1) == 12
      and g["FK_SPLIT_DIP_P"] == 0.05)
os.environ["FK_POLISH_JOBS"] = "5"
check("... and an exported variable still wins there", cfgmod.knob_value("FK_POLISH_JOBS", int, 1) == 5)
del os.environ["FK_POLISH_JOBS"]

# the runner's export block
src = Path(os.path.join(ROOT, "scripts", "fiber-pipeline")).read_text()
block = src[src.index("<<'PYCFG'\n") + len("<<'PYCFG'\n"):src.index("\nPYCFG\n")]
env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
r = subprocess.run([sys.executable, "-c", block, cfgp], env=env, capture_output=True, text=True)
check("the runner exports the tuned value and logs the change",
      r.returncode == 0 and "FK_POLISH_JOBS=12;" in r.stdout and "FK_SPLIT_DIP_P=0.05;" in r.stdout
      and "FK_AUTO_TUNE=on" in r.stderr and "FK_POLISH_JOBS=12 (was 1)" in r.stderr, r.stdout + r.stderr)
with open(cfgp, "w") as f:
    f.write("FK_POLISH_JOBS: 1\n")
r = subprocess.run([sys.executable, "-c", block, cfgp], env=env, capture_output=True, text=True)
check("without FK_AUTO_TUNE the runner exports the yaml as written, no log",
      "FK_POLISH_JOBS=1;" in r.stdout and "FK_AUTO_TUNE" not in r.stderr, r.stdout + r.stderr)

print(f"\ntest_auto_tune: {ok} checks, 0 failed")
