"""fk install gpu: the GPU builds that match the driver.

Checked without installing anything: nvidia-smi's header is read (CUDA 13.0, 12.4, none, garbage); the
driver version maps to the CUDA 13 builds (13 and newer), the CUDA 12 builds (12.x) or the CPU JAX only
(older, none); a build for the other CUDA version that is installed is removed first, nothing else is;
`fk install gpu --dry-run` prints the pip commands for a fake nvidia-smi on PATH and installs nothing;
the install path runs uninstall, then install, then one check per part, and stops at a failing pip;
an unknown part and an unknown CUDA version are refused.  The machine record: nvidia-smi's GPU query, RAM
with and without a cgroup limit, physical cores and a CPU quota (fake /proc and /sys), the record written
and read back, what a re-check lists as changed, the per-host default path; `--check` records without
installing.  PyTorch: the CUDA a torch is built for, from its local tag or its requirements; one of
the other CUDA major (and torchvision with it) is moved to this CUDA's build in the same pip command as
the GPU builds, from PyTorch's index; NEGATIVE CONTROLS: a torch of this CUDA, a CPU torch and --no-torch
move nothing; --check names the mismatch and installs nothing.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from fiber_kit import gpu_install as gi      # noqa: E402

_TMP = tempfile.mkdtemp(prefix="fk-gpu-")
os.environ["FIBER_KIT_MACHINE_FILE"] = os.path.join(_TMP, "machine.yaml")     # never the user's own record

ok = 0


def check(name, cond, extra=""):
    global ok
    if not cond:
        print(f"  FAIL {name} {extra}")
        sys.exit(1)
    ok += 1
    print(f"  ok  {name}")


SMI13 = "| NVIDIA-SMI 580.95.05   Driver Version: 580.95.05   CUDA Version: 13.0     |"
SMI12 = "| NVIDIA-SMI 550.54.15   Driver Version: 550.54.15   CUDA Version: 12.4     |"
check("nvidia-smi's header is read", gi.parse_smi(SMI13) == (13, 0) and gi.parse_smi(SMI12) == (12, 4)
      and gi.parse_smi("No devices were found") is None and gi.parse_smi("") is None)
check("13 and newer -> the CUDA 13 builds; 12.x -> CUDA 12; older or no driver -> CPU",
      [gi.target(x) for x in [(13, 0), (14, 1), (12, 8), (11, 8), None]] == [13, 13, 12, 0, 0])

have = {"cupy-cuda12x": "13.6", "jax-cuda12-plugin": "0.6", "numpy": "2.3", "cuml-cu13": "26.10"}
req, rm, skip = gi.plan(13, list(gi.PARTS), have)
check("CUDA 13: cupy-cuda13x, jax[cuda13] + optax, cuml-cu13; the installed CUDA 12 builds removed",
      req == ["cupy-cuda13x>=14.0", "jax[cuda13]>=0.7", "optax>=0.1.7", "cuml-cu13>=25.10"]
      and rm == ["cupy-cuda12x", "jax-cuda12-plugin"] and skip == [], f"{req} {rm}")
req, rm, skip = gi.plan(12, ["cupy", "consensus"], have)
check("CUDA 12, --only cupy,consensus: those two; NEGATIVE CONTROL: a matching build is not removed, numpy never",
      req == ["cupy-cuda12x>=12.0", "cuml-cu12>=25.10"] and rm == ["cuml-cu13"], f"{req} {rm}")
req, rm, skip = gi.plan(0, list(gi.PARTS), have)
check("no GPU: the CPU JAX only, the CUDA JAX plugins removed, cupy and cuML skipped",
      req == ["jax>=0.4.20", "optax>=0.1.7"] and rm == ["jax-cuda12-plugin"] and skip == ["cupy", "consensus"])


check("holds: the installed major of pandas / numpy / packaging, nothing for what is not installed",
      gi.holds({"pandas": "2.2.3", "numpy": "2.3.1", "streamlit": "1.51"}) == ["pandas<3", "numpy<3"]
      and gi.holds({"pandas": "3.0.6", "packaging": "25.0"}) == ["pandas<4", "packaging<26"] and gi.holds({}) == [])


# the machine record
CSV = "0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887, 12.0, 580.95.05\n"
g = gi.parse_gpu_csv(CSV)
check("nvidia-smi --query-gpu is read (name, memory, compute capability, driver)",
      g == [dict(index=0, name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition", memory_mib=97887,
                 compute_cap="12.0", driver="580.95.05")] and gi.parse_gpu_csv("No devices were found") == [])


def fake_root(meminfo_kb, memmax=None, cpumax=None, cpuinfo=None):
    r = tempfile.mkdtemp()
    os.makedirs(os.path.join(r, "proc")); os.makedirs(os.path.join(r, "sys/fs/cgroup"))
    Path(os.path.join(r, "proc/meminfo")).write_text(f"MemTotal:       {meminfo_kb} kB\nMemFree: 1 kB\n")
    if memmax is not None:
        Path(os.path.join(r, "sys/fs/cgroup/memory.max")).write_text(memmax + "\n")
    if cpumax is not None:
        Path(os.path.join(r, "sys/fs/cgroup/cpu.max")).write_text(cpumax + "\n")
    if cpuinfo is not None:
        Path(os.path.join(r, "proc/cpuinfo")).write_text(cpuinfo)
    return r


m = gi.system_memory(fake_root(64 * 1024 * 1024, memmax=str(16 * 1024 ** 3)))
check("RAM: a cgroup limit below the installed RAM is recorded and is what is usable",
      m == dict(total_mib=65536, limit_mib=16384, usable_mib=16384), m)
m = gi.system_memory(fake_root(64 * 1024 * 1024, memmax="max"))
m2 = gi.system_memory(fake_root(64 * 1024 * 1024, memmax=str(2 ** 62)))
check("RAM: 'max' or a limit above the RAM is no limit", m["limit_mib"] is None and m2["limit_mib"] is None
      and m["usable_mib"] == 65536)
ci = "".join(f"processor\t: {i}\nphysical id\t: {i // 32}\ncore id\t\t: {(i % 32) // 2}\n\n" for i in range(64))
c = gi.system_cpus(fake_root(1024, cpumax="800000 100000", cpuinfo=ci))
check("cores: physical cores counted per socket (64 threads, 2 x 16 cores), a cgroup quota in cores",
      c["physical"] == 32 and c["quota"] == 8.0 and c["usable"] >= 1, c)
check("cores: no quota file, 'max' quota -> none",
      gi.system_cpus(fake_root(1024, cpumax="max 100000"))["quota"] is None)

rec = gi.gather((13, 0), 13, ["cnn"], {"cnn": (True, "jax 0.12.1: cuda:0")})
path = gi.write_record(rec)
back = gi.read_record()
check("the record is written to $FIBER_KIT_MACHINE_FILE and reads back the same",
      path == os.environ["FIBER_KIT_MACHINE_FILE"] and back == rec and back["builds"] == "cuda13"
      and back["memory"]["usable_mib"] and back["cpus"]["logical"])
new = dict(back, driver_cuda="13.1", recorded="later")
new["checks"] = {"cnn": dict(ok=True, line="something else")}
d = gi.changes(back, new)
check("changes: a new driver is listed; the date and the check's text are not", d == ["driver_cuda: 13.0 -> 13.1"], d)
os.environ["XDG_CONFIG_HOME"] = "/x"
saved = os.environ.pop("FIBER_KIT_MACHINE_FILE")
check("default path: one file per host under the XDG config dir",
      gi.record_path("srv1") == "/x/fiber-kit/machine-srv1.yaml")
os.environ["FIBER_KIT_MACHINE_FILE"] = saved
del os.environ["XDG_CONFIG_HOME"]


def fk(*args, smi=None):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))           # FIBER_KIT_MACHINE_FILE goes along
    if smi is not None:
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "nvidia-smi"), "w") as f:
            f.write("#!/bin/sh\ncase \"$1\" in --query-gpu*) echo '0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, "
                    f"97887, 12.0, 580.95.05';; *) echo '{smi}';; esac\n")
        os.chmod(os.path.join(d, "nvidia-smi"), 0o755)
        env["PATH"] = d + os.pathsep + env["PATH"]
    else:
        env["PATH"] = "/usr/bin:/bin"                    # no nvidia-smi
    return subprocess.run([sys.executable, "-c", "from fiber_kit.plan_steps import main; import sys; "
                           "sys.exit(main(sys.argv[1:]))", *args], env=env, capture_output=True, text=True)


r = fk("install", "gpu", "--dry-run", smi=SMI13)
check("fk install gpu -n, CUDA 13.0 driver: says so, prints the quoted pip line, installs nothing",
      r.returncode == 0 and "CUDA 13.0 -> the CUDA 13 builds" in r.stdout
      and "pip install --upgrade 'cupy-cuda13x>=14.0' 'jax[cuda13]>=0.7' 'optax>=0.1.7' 'cuml-cu13>=25.10'" in r.stdout and "nothing installed" in r.stdout,
      r.stdout + r.stderr)
r = fk("install", "gpu", "-n", "--only", "cnn", smi=SMI12)
check("CUDA 12.4 driver, --only cnn: jax[cuda12] + optax", r.returncode == 0 and "'jax[cuda12]>=0.4.20' 'optax>=0.1.7'" in r.stdout
      and "cupy" not in r.stdout.split("->", 1)[1], r.stdout)
r = fk("install", "gpu", "-n")
check("no nvidia-smi: the CPU JAX only", r.returncode == 0 and "no NVIDIA driver" in r.stdout
      and "pip install --upgrade 'jax>=0.4.20'" in r.stdout, r.stdout)
r = fk("install", "gpu", "-n", "--only", "cnn,torch", smi=SMI13)
check("an unknown part is refused", r.returncode != 0 and "unknown part(s) torch" in (r.stdout + r.stderr))
r = fk("install", "gpu", "-n", "--cuda", "11", smi=SMI13)
check("an unknown CUDA version is refused", r.returncode != 0 and "invalid choice" in r.stderr)

os.remove(os.environ["FIBER_KIT_MACHINE_FILE"])
r = fk("install", "gpu", "--check", "--only", "cnn", smi=SMI13)
rec = gi.read_record()
check("fk install gpu --check: checks, records the machine (GPU from nvidia-smi, RAM, cores) and installs nothing",
      "recorded" in r.stdout and "pip install" not in r.stdout and rec is not None and rec["driver_cuda"] == "13.0"
      and rec["gpus"][0]["memory_mib"] == 97887 and rec["memory"]["usable_mib"] > 0 and rec["cpus"]["usable"] >= 1
      and "cnn" in rec["checks"], r.stdout + r.stderr)
r = fk("install", "gpu", "--check", "--only", "cnn", smi=SMI12)
check("a second --check lists what changed (the driver's CUDA 13.0 -> 12.4)", "driver_cuda: 13.0 -> 12.4" in r.stdout, r.stdout)

# PyTorch: which CUDA a build is for, and what moves
check("torch_cuda: local tags (+cu128 12, +cu130 13, +cpu, +rocm)",
      [gi.torch_cuda(v) for v in ("2.10.0+cu128", "2.10.0+cu130", "2.10.0+cpu", "2.9.0+rocm6.4")] == [12, 13, "cpu", "rocm"])
check("torch_cuda: a PyPI torch (no tag) from its requirements; neither -> None",
      gi.torch_cuda("2.10.0", ["nvidia-cublas-cu12==12.8.4.1; platform_system == 'Linux'"]) == 12
      and gi.torch_cuda("2.11.0", ["cuda-toolkit[cublas,cudart]==13.0.2; platform_system == 'Linux'"]) == 13
      and gi.torch_cuda("2.10.0", ["filelock", "sympy>=1.13.3"]) is None)
check("torch_tag: cu130 for 13; cu128 for 12 (cu126 under a 12.4 driver); none for the CPU",
      (gi.torch_tag(13), gi.torch_tag(12), gi.torch_tag(12, (12, 4)), gi.torch_tag(12, (12, 9)), gi.torch_tag(0))
      == ("cu130", "cu128", "cu126", "cu128", None))
rq, idx, _ = gi.torch_plan(12, {"torch": "2.10.0+cu130"}, {"torch": []}, cuda=(12, 4))
check("torch_plan: a CUDA 13 torch under a CUDA 12.4 driver -> +cu126 from the cu126 index",
      rq == ["torch==2.10.0+cu126"] and idx.endswith("/cu126"))
check("NEGATIVE CONTROL torch_plan: a CPU torch, or no torch, moves nothing",
      gi.torch_plan(13, {"torch": "2.10.0+cpu"}, {"torch": []})[:2] == ([], None)
      and gi.torch_plan(13, {}, {})[:2] == ([], None))

# the install path, with subprocess.run recorded instead of run
calls = []


def fake_run(cmd, **kw):
    calls.append(list(cmd))
    rc = 1 if fail_on and fail_on in " ".join(cmd) else 0
    return subprocess.CompletedProcess(cmd, rc, stdout="cupy 14.2.0: 1 device(s)\n" if "-c" in cmd else "", stderr="")


real_run, real_have = gi.subprocess.run, gi.installed
gi.subprocess.run, gi.installed = fake_run, lambda: {"cupy-cuda12x": "13.6"}
try:
    fail_on, log = None, []
    gi.installed = lambda: {"cupy-cuda12x": "13.6", "pandas": "2.2.3"}
    rc = gi.main(cuda="13", only="cupy,cnn", log=log.append)
    kinds = [("uninstall" if "uninstall" in c else "install" if "install" in c else "check") for c in calls]
    check("install path: uninstall the clash, install, then a check per part; exit 0",
          rc == 0 and kinds == ["uninstall", "install", "check", "check"] and "cupy-cuda12x" in calls[0]
          and all(c[0] == sys.executable for c in calls), f"{kinds} {log}")
    check("the pip install line holds pandas at its installed major (pandas<3 with pandas 2)",
          calls[1][-1] == "pandas<3" and any("holding" in s for s in log))
    calls.clear()
    rc = gi.main(cuda="13", only="cupy", log=log.append, hold=False)
    check("--no-hold: no hold on the pip line", rc == 0 and not any("pandas<" in x for x in calls[-2]))
    calls.clear()
    # PyTorch of the other CUDA major moves with the GPU builds, in the same pip command
    req12 = {"torch": ["nvidia-cublas-cu12==12.8.4.1; platform_system == 'Linux'", "cuda-bindings==12.9.4"],
             "torchvision": ["torch==2.10.0"]}
    gi.installed = lambda: {"torch": "2.10.0+cu128", "torchvision": "0.25.0+cu128", "pandas": "2.2.3"}
    calls.clear(); log = []
    rc = gi.main(cuda="13", only="consensus", log=log.append, requires=req12)
    ins = [c for c in calls if "install" in c and "-c" not in c][0]
    check("torch 2.10.0+cu128 under the CUDA 13 builds: torch and torchvision move to +cu130 in the SAME pip "
          "install as cuML, from PyTorch's cu130 index",
          rc == 0 and "cuml-cu13>=25.10" in ins and "torch==2.10.0+cu130" in ins and "torchvision==0.25.0+cu130" in ins
          and ins[ins.index("--extra-index-url") + 1] == "https://download.pytorch.org/whl/cu130"
          and any("is the CUDA 12 build" in x for x in log), f"{ins} {log}")
    calls.clear(); log = []
    rc = gi.main(cuda="13", only="consensus", log=log.append, requires=req12, torch=False)
    ins = [c for c in calls if "install" in c and "-c" not in c][0]
    check("NEGATIVE CONTROL: --no-torch leaves torch out of the pip line and says so",
          rc == 0 and not any(x.startswith("torch") for x in ins) and "--extra-index-url" not in ins
          and any("left alone (--no-torch)" in x for x in log), f"{ins} {log}")
    gi.installed = lambda: {"torch": "2.10.0+cu130", "pandas": "2.2.3"}
    calls.clear()
    gi.main(cuda="13", only="consensus", log=log.append, requires={"torch": []})
    ins = [c for c in calls if "install" in c and "-c" not in c][0]
    check("NEGATIVE CONTROL: a torch already built for CUDA 13 is not touched",
          not any(x.startswith("torch") for x in ins) and "--extra-index-url" not in ins)
    gi.installed = lambda: {"torch": "2.10.0+cu128", "pandas": "2.2.3"}
    calls.clear(); log = []
    rc = gi.main(cuda="13", only="consensus", log=log.append, requires=req12, check_only=True)
    check("--check names the CUDA 12 torch and installs nothing",
          not any("install" in c and "-c" not in c for c in calls)
          and any("would move it to its cu130 build" in x for x in log), f"{calls} {log}")
    gi.installed = lambda: {"cupy-cuda12x": "13.6", "pandas": "2.2.3"}
    calls.clear()
    fail_on = "install --upgrade"
    rc = gi.main(cuda="13", only="cupy", log=log.append)
    check("a failing pip install stops it: no checks run, its exit code returned",
          rc == 1 and len(calls) == 2 and not any("-c" in c for c in calls))
finally:
    gi.subprocess.run, gi.installed = real_run, real_have

print(f"\ntest_gpu_install: {ok} checks, 0 failed")
