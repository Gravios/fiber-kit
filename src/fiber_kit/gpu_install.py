"""`fk install gpu`: install the GPU builds that match this machine's NVIDIA driver.

pip extras are fixed lists and cannot look at the hardware, so `fiber-kit[gpu]` and friends name one CUDA
major version each.  This reads the highest CUDA version the driver supports from `nvidia-smi` and installs
the matching builds of the three GPU libraries fiber-kit uses:

    part        what for                                     CUDA 13               CUDA 12
    cupy        --gpu kernels (realign, whiten, merges)      cupy-cuda13x>=14.0    cupy-cuda12x>=12.0
    cnn         fiber-cnn (JAX + optax)                      jax[cuda13]>=0.7      jax[cuda12]>=0.4.20
    consensus   fiber-consensus t-SNE (RAPIDS cuML)          cuml-cu13>=25.10      cuml-cu12>=25.10

A driver newer than CUDA 13 takes the CUDA 13 builds (a driver runs every older CUDA).  With no driver, or
one older than CUDA 12, only the CPU JAX for fiber-cnn is installed.  Builds for the other CUDA version are
uninstalled first: two CuPy builds in one environment break each other, and a second JAX CUDA plugin makes
JAX pick one at random.

Afterwards the machine is RECORDED (for dispatch: how many cores and how much memory a run may use) in
<XDG config>/fiber-kit/machine-<host>.yaml ($FIBER_KIT_MACHINE_FILE overrides): the GPU(s) (name, memory,
compute capability, driver), the driver's CUDA version and the builds chosen, the GPU packages' versions
and the checks; system RAM (installed, and a cgroup memory limit below it) and cores (logical, physical,
this process's affinity, a cgroup CPU quota).  `fk install gpu --check` installs nothing: it checks,
records, and lists what changed since the last record (a new driver, a package another install moved).
read_record() gives the record to code.  The installed major versions of pandas, numpy and packaging are held (`pandas<3`
on the pip line when pandas 2 is installed): cuML 26.8 and newer pull a cuDF that wants pandas 3, which
pip would otherwise install under every package that needs pandas 2; held, pip takes cuML 26.6.  Then each library is imported in a fresh interpreter to check it sees the GPU.

PyTorch is not fiber-kit's, but it shares the environment: a torch built for the other CUDA major pins
cuda-bindings to it (torch 2.10.0+cu128: cuda-bindings==12.9.4), and the CUDA 13 cuML/cuDF need 13.x, so
pip leaves one side broken.  An installed torch (and torchvision, torchaudio) of the other CUDA major is
reinstalled at the same version from PyTorch's index for this CUDA (cu130; cu128 or cu126 for CUDA 12) in
the SAME pip command, so the resolver picks one cuda-bindings for both.  A CPU torch is left alone;
--no-torch leaves every torch alone.  `--check` says when torch is the other build.
"""
import datetime as _dt
import importlib.metadata as md
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys

PARTS = ("cupy", "cnn", "consensus")
REQ = {
    13: {"cupy": ["cupy-cuda13x>=14.0"], "cnn": ["jax[cuda13]>=0.7", "optax>=0.1.7"],
         "consensus": ["cuml-cu13>=25.10"]},
    12: {"cupy": ["cupy-cuda12x>=12.0"], "cnn": ["jax[cuda12]>=0.4.20", "optax>=0.1.7"],
         "consensus": ["cuml-cu12>=25.10"]},
    0: {"cnn": ["jax>=0.4.20", "optax>=0.1.7"]},           # no usable GPU: the CPU JAX only
}
# installed distributions that clash with a given CUDA major (removed before installing it)
CLASH = {
    13: {"cupy": ["cupy-cuda12x", "cupy-cuda11x", "cupy"],
         "cnn": ["jax-cuda12-plugin", "jax-cuda12-pjrt"],
         "consensus": ["cuml-cu12", "libcuml-cu12"]},
    12: {"cupy": ["cupy-cuda13x", "cupy-cuda11x", "cupy"],
         "cnn": ["jax-cuda13-plugin", "jax-cuda13-pjrt"],
         "consensus": ["cuml-cu13", "libcuml-cu13"]},
    0: {"cnn": ["jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt"]},
}
# shared packages whose installed MAJOR version is held: cuML 26.8+ pulls cuDF, which wants pandas 3, and pip
# would upgrade pandas under every other package in the environment that pins pandas < 3 (2026-12-04, an
# Anaconda base env with streamlit and mufasa); held, pip picks the newest cuML that fits (26.6 for pandas 2)
HOLD = ("pandas", "numpy", "packaging")
# PyTorch's packages, moved with the CUDA builds when built for the other CUDA major
TORCH = ("torch", "torchvision", "torchaudio")
TORCH_INDEX = "https://download.pytorch.org/whl/{tag}"
CHECK = {   # run in a fresh interpreter; prints one line, exits 0 when the library sees a GPU (or, for 0, imports)
    "cupy": "import cupy; n = cupy.cuda.runtime.getDeviceCount(); print(f'cupy {cupy.__version__}: {n} device(s)'); "
            "raise SystemExit(0 if n > 0 else 1)",
    "cnn": "import jax; d = jax.devices(); print(f'jax {jax.__version__}: ' + ', '.join(str(x) for x in d)); "
           "raise SystemExit(0 if any(x.platform == 'gpu' for x in d) else 1)",
    "cnn-cpu": "import jax, optax; print(f'jax {jax.__version__} (CPU): ' + ', '.join(str(x) for x in jax.devices()))",
    "consensus": "import cuml, cupy; n = cupy.cuda.runtime.getDeviceCount(); "
                 "print(f'cuml {cuml.__version__}: {n} device(s)'); raise SystemExit(0 if n > 0 else 1)",
}


# ─────────────────────────── the machine record ───────────────────────────

def record_path(host=None):
    """$FIBER_KIT_MACHINE_FILE, else <XDG config>/fiber-kit/machine-<host>.yaml: one file per host, so a home
    directory shared by two machines keeps both."""
    if os.environ.get("FIBER_KIT_MACHINE_FILE"):
        return os.environ["FIBER_KIT_MACHINE_FILE"]
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    host = host or platform.node().split(".")[0] or "localhost"
    return os.path.join(base, "fiber-kit", f"machine-{host}.yaml")


def query_gpus(smi="nvidia-smi"):
    """[{index, name, memory_mib, compute_cap, driver}] from nvidia-smi, [] when there is none."""
    exe = shutil.which(smi)
    if not exe:
        return []
    try:
        r = subprocess.run([exe, "--query-gpu=index,name,memory.total,compute_cap,driver_version",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_gpu_csv(r.stdout) if r.returncode == 0 else []


def parse_gpu_csv(text):
    out = []
    for line in (text or "").splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 5 or not f[0].isdigit():
            continue
        mem = int(float(f[2])) if re.match(r"^[\d.]+$", f[2]) else None
        out.append(dict(index=int(f[0]), name=f[1], memory_mib=mem, compute_cap=f[3], driver=f[4]))
    return out


def _read(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def system_memory(root="/"):
    """{total_mib, limit_mib (a cgroup memory limit below the total, else None), usable_mib}."""
    mt = _read(os.path.join(root, "proc/meminfo"))
    total = None
    if mt:
        m = re.search(r"^MemTotal:\s+(\d+)\s+kB", mt, re.M)
        total = int(m.group(1)) // 1024 if m else None
    lim = None
    for f in ("sys/fs/cgroup/memory.max", "sys/fs/cgroup/memory/memory.limit_in_bytes"):
        v = _read(os.path.join(root, f))
        if v and v.isdigit():
            lim = int(v) // (1024 * 1024)
            break
    if lim is not None and total is not None and lim >= total:
        lim = None                                   # 'no limit' written as a huge number
    usable = min(x for x in (total, lim) if x is not None) if (total or lim) else None
    return dict(total_mib=total, limit_mib=lim, usable_mib=usable)


def system_cpus(root="/"):
    """{logical, physical, usable (this process's affinity), quota (cgroup CPU quota in cores, else None)}."""
    logical = os.cpu_count()
    try:
        usable = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        usable = logical
    phys = None
    ci = _read(os.path.join(root, "proc/cpuinfo"))
    if ci:
        cores = set()
        pid = cid = None
        for line in ci.splitlines() + [""]:
            if line.startswith("physical id"):
                pid = line.split(":")[1].strip()
            elif line.startswith("core id"):
                cid = line.split(":")[1].strip()
            elif not line.strip():
                if cid is not None:
                    cores.add((pid, cid))
                pid = cid = None
        phys = len(cores) or None
    quota = None
    v = _read(os.path.join(root, "sys/fs/cgroup/cpu.max"))
    if v:
        q = v.split()
        if len(q) == 2 and q[0].isdigit() and q[1].isdigit() and int(q[1]) > 0:
            quota = round(int(q[0]) / int(q[1]), 2)
    return dict(logical=logical, physical=phys, usable=usable, quota=quota)


def gather(cuda, t, parts, checks, smi="nvidia-smi"):
    """The record: what this machine is and what was installed / checked on it."""
    have = installed()
    pkgs = {n: have[n] for n in sorted(have) if re.match(
        r"^(cupy(-cuda\d+x)?|jax|jaxlib|jax-cuda\d+-(plugin|pjrt)|optax|cuml-cu\d+|cudf-cu\d+|pandas|numpy)$", n)}
    return dict(
        host=platform.node(), recorded=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        python=sys.executable, python_version=platform.python_version(),
        driver_cuda=f"{cuda[0]}.{cuda[1]}" if cuda else None, builds={13: "cuda13", 12: "cuda12", 0: "cpu"}[t],
        gpus=query_gpus(smi), memory=system_memory(), cpus=system_cpus(), packages=pkgs,
        checks={p: dict(ok=ok, line=line) for p, (ok, line) in checks.items()}, parts=list(parts))


def write_record(rec, path=None):
    import yaml
    path = path or record_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write("# fiber-kit machine record, written by `fk install gpu` (read with fiber_kit.gpu_install.read_record)\n")
        yaml.safe_dump(rec, fh, sort_keys=False)
    os.replace(tmp, path)
    return path


def read_record(path=None):
    """The record of this host, or None.  For dispatch: rec['cpus']['usable'], rec['memory']['usable_mib'],
    rec['gpus'][0]['memory_mib'], rec['checks']['cnn']['ok'] ..."""
    import yaml
    path = path or record_path()
    try:
        with open(path) as fh:
            return yaml.safe_load(fh)
    except (OSError, ValueError):
        return None


def changes(old, new):
    """['what: before -> now'] for what a re-check finds different (the date and the check lines aside)."""
    out = []

    def walk(a, b, key):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b), key=str):
                if key == "" and k in ("recorded",):
                    continue
                if key.startswith("checks") and k == "line":
                    continue
                walk(a.get(k), b.get(k), f"{key}.{k}" if key else str(k))
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{key}[{i}]")
        elif a != b:
            out.append(f"{key}: {a} -> {b}")
    walk(old or {}, new, "")
    return out


def parse_smi(text):
    """(major, minor) of the 'CUDA Version: X.Y' in nvidia-smi's header, or None."""
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def driver_cuda(smi="nvidia-smi"):
    """(major, minor) the driver supports, or None when there is no nvidia-smi or it fails."""
    exe = shutil.which(smi)
    if not exe:
        return None
    try:
        r = subprocess.run([exe], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_smi(r.stdout) if r.returncode == 0 else None


def target(cuda):
    """The builds to install for a driver version: 13 for 13 and newer, 12 for 12.x, 0 (CPU) otherwise."""
    if cuda is None:
        return 0
    major = cuda[0] if isinstance(cuda, tuple) else int(cuda)
    return 13 if major >= 13 else 12 if major == 12 else 0


def installed():
    """{normalised distribution name: version} of this interpreter's environment."""
    out = {}
    for d in md.distributions():
        name = (d.metadata.get("Name") or "").lower().replace("_", "-")
        if name:
            out[name] = d.version
    return out


def holds(have, names=HOLD):
    """'<name><<major + 1>' for each held package installed: its major version stays as it is."""
    out = []
    for n in names:
        v = have.get(n)
        m = re.match(r"(\d+)", v or "")
        if m:
            out.append(f"{n}<{int(m.group(1)) + 1}")
    return out


def torch_cuda(version, requires=()):
    """The CUDA major a PyTorch distribution is built for: from the version's local tag (+cu130 -> 13,
    +cu128 -> 12, +cpu -> 'cpu'), else from its requirements (nvidia-*-cu12 -> 12, nvidia-*-cu13 or
    cuda-toolkit 13 -> 13; a PyPI torch has no tag); None when neither says."""
    m = re.search(r"\+(cu(\d+)|cpu|rocm[\d.]*)$", version or "")
    if m:
        if m.group(1) == "cpu":
            return "cpu"
        if m.group(1).startswith("rocm"):
            return "rocm"
        return int(m.group(2)[:2])
    for r in requires or ():
        r = r.lower()
        mm = re.match(r"nvidia-[a-z0-9-]+-cu(\d+)\b", r)
        if mm:
            return int(mm.group(1)[:2])
        mm = re.match(r"cuda-toolkit\b.*?==\s*(\d+)", r)
        if mm:
            return int(mm.group(1))
    return None


def torch_tag(t, cuda=None):
    """PyTorch's index tag for build target t: cu130 for 13; for 12, cu128 when the driver has 12.8 or
    newer (or is not known), else cu126."""
    if t == 13:
        return "cu130"
    if t == 12:
        return "cu126" if (isinstance(cuda, tuple) and cuda < (12, 8)) else "cu128"
    return None


def torch_plan(t, have, requires=None, cuda=None):
    """(requirements, extra index URL, [(name, installed version, its CUDA)]) to move an installed torch
    of the other CUDA major to t's build; ([], None, ...) when nothing moves.  requires: {name: [Requires-Dist]}
    (read from the environment when None)."""
    found = []
    for n in TORCH:
        v = have.get(n)
        if not v:
            continue
        if requires is not None:
            rq = requires.get(n) or []
        else:
            try:
                rq = md.requires(n) or []
            except md.PackageNotFoundError:
                rq = []
        found.append((n, v, torch_cuda(v, rq)))
    tag = torch_tag(t, cuda)
    if not tag or not any(isinstance(c, int) and c != t for _, _, c in found):
        return [], None, found
    req = [f"{n}=={v.split('+')[0]}+{tag}" for n, v, c in found if isinstance(c, int)]
    return req, TORCH_INDEX.format(tag=tag), found


def plan(t, parts, have):
    """(requirements to install, distributions to remove, parts skipped) for build target t."""
    req, rm, skipped = [], [], []
    for p in parts:
        if p not in REQ[t]:
            skipped.append(p)
            continue
        req += REQ[t][p]
        rm += [d for d in CLASH[t].get(p, []) if d in have]
    return req, sorted(set(rm)), skipped


def run_checks(parts, t, skipped, log):
    """{part: (ok, line)}, each library imported in a fresh interpreter."""
    out = {}
    for p in parts:
        if p in skipped:
            continue
        key = "cnn-cpu" if (p == "cnn" and t == 0) else p
        r = subprocess.run([sys.executable, "-c", CHECK[key]], capture_output=True, text=True)
        line = r.stdout.strip() or (r.stderr.strip().splitlines() or ["(no output)"])[-1]
        log(f"  check {p}: {'ok' if r.returncode == 0 else 'NO GPU'} -- {line}")
        out[p] = (r.returncode == 0, line)
    return out


def finish(drv, t, parts, checks, log, smi, record=True):
    rec = gather(drv, t, parts, checks, smi)
    m, c = rec["memory"], rec["cpus"]
    gp = "; ".join(f"{g['name']} {g['memory_mib']} MiB (cc {g['compute_cap']}, driver {g['driver']})" for g in rec["gpus"]) or "no GPU"
    log(f"  machine: {gp} | RAM {m['usable_mib']} MiB usable"
        + (f" (cgroup limit; {m['total_mib']} MiB installed)" if m["limit_mib"] else "")
        + f" | {c['usable']} of {c['logical']} logical cores usable, {c['physical']} physical"
        + (f", cgroup quota {c['quota']}" if c["quota"] else ""))
    if record:
        old = read_record()
        path = write_record(rec)
        diff = changes(old, rec) if old else []
        log(f"fk install gpu: recorded {path}" + (f"; changed since {old.get('recorded')}:" if diff else ""))
        for d in diff:
            log("    " + d)
    return rec


def main(cuda="auto", only="", dry_run=False, log=print, smi="nvidia-smi", hold=True, check_only=False,
         torch=True, requires=None):
    parts = [p.strip() for p in only.split(",") if p.strip()] if only else list(PARTS)
    bad = [p for p in parts if p not in PARTS]
    if bad:
        raise SystemExit(f"fk install gpu: unknown part(s) {', '.join(bad)} (choose from {', '.join(PARTS)})")
    drv = driver_cuda(smi)
    if cuda == "auto":
        t = target(drv)
        seen = f"the driver supports CUDA {drv[0]}.{drv[1]}" if drv else "no NVIDIA driver (nvidia-smi not found or failing)"
    elif cuda == "cpu":
        t, seen = 0, "--cuda cpu"
    else:
        t, seen = target(int(cuda)), f"--cuda {cuda}"
        if t == 0:
            raise SystemExit(f"fk install gpu: CUDA {cuda} has no GPU builds here (12 or 13, or cpu)")
    have = installed()
    req, rm, skipped = plan(t, parts, have)
    what = {13: "the CUDA 13 builds", 12: "the CUDA 12 builds", 0: "no GPU builds (the CPU JAX for fiber-cnn only)"}[t]
    log(f"fk install gpu: {seen} -> {what}")
    for p in skipped:
        log(f"  {p}: skipped (no CPU build of it is needed: fiber-kit runs it on the CPU without one)")
    treq, tidx, tfound = torch_plan(t, have, requires, drv if cuda == "auto" else None) if t else ([], None, [])
    tag = tidx.rsplit("/", 1)[1] if tidx else ""
    for n, v, c in tfound:
        if isinstance(c, int) and c != t:
            if not torch:
                what = "left alone (--no-torch)"
            elif check_only:
                what = f"`fk install gpu` would move it to its {tag} build"
            else:
                what = f"moved to its {tag} build in the same pip command"
            log(f"  {n} {v} is the CUDA {c} build (it pins cuda-bindings {c}.x): {what}")
    if not torch:
        treq, tidx = [], None
    if check_only:                                           # no install: check, record, compare
        checks = run_checks(parts, t, skipped, log)
        finish(drv, t, parts, checks, log, smi)
        return 0 if all(ok for ok, _ in checks.values()) else 1
    py = sys.executable
    cmds = []
    if rm:
        cmds.append([py, "-m", "pip", "uninstall", "-y", *rm])
    hd = holds(have) if (hold and req) else []
    if hd:
        log("  holding the installed major versions (--no-hold to let pip move them): " + ", ".join(hd))
    if req:
        cmds.append([py, "-m", "pip", "install", "--upgrade", *req, *treq, *hd]
                    + (["--extra-index-url", tidx] if tidx else []))
    for c in cmds:
        log("  python " + shlex.join(c[1:]))
    if dry_run or not cmds:
        if dry_run:
            log("fk install gpu: --dry-run, nothing installed")
        return 0
    for c in cmds:
        r = subprocess.run(c)
        if r.returncode != 0:
            log(f"fk install gpu: `python {shlex.join(c[1:])}` failed (exit {r.returncode}); stopped")
            return r.returncode
    checks = run_checks(parts, t, skipped, log)
    finish(drv, t, parts, checks, log, smi)
    return 0 if all(ok for ok, _ in checks.values()) else 1
