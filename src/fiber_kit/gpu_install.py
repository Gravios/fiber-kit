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
JAX pick one at random.  The installed major versions of pandas, numpy and packaging are held (`pandas<3`
on the pip line when pandas 2 is installed): cuML 26.8 and newer pull a cuDF that wants pandas 3, which
pip would otherwise install under every package that needs pandas 2; held, pip takes cuML 26.6.  Then each library is imported in a fresh interpreter to check it sees the GPU.
"""
import importlib.metadata as md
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
CHECK = {   # run in a fresh interpreter; prints one line, exits 0 when the library sees a GPU (or, for 0, imports)
    "cupy": "import cupy; n = cupy.cuda.runtime.getDeviceCount(); print(f'cupy {cupy.__version__}: {n} device(s)'); "
            "raise SystemExit(0 if n > 0 else 1)",
    "cnn": "import jax; d = jax.devices(); print(f'jax {jax.__version__}: ' + ', '.join(str(x) for x in d)); "
           "raise SystemExit(0 if any(x.platform == 'gpu' for x in d) else 1)",
    "cnn-cpu": "import jax, optax; print(f'jax {jax.__version__} (CPU): ' + ', '.join(str(x) for x in jax.devices()))",
    "consensus": "import cuml, cupy; n = cupy.cuda.runtime.getDeviceCount(); "
                 "print(f'cuml {cuml.__version__}: {n} device(s)'); raise SystemExit(0 if n > 0 else 1)",
}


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


def main(cuda="auto", only="", dry_run=False, log=print, smi="nvidia-smi", hold=True):
    parts = [p.strip() for p in only.split(",") if p.strip()] if only else list(PARTS)
    bad = [p for p in parts if p not in PARTS]
    if bad:
        raise SystemExit(f"fk install gpu: unknown part(s) {', '.join(bad)} (choose from {', '.join(PARTS)})")
    if cuda == "auto":
        drv = driver_cuda(smi)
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
    py = sys.executable
    cmds = []
    if rm:
        cmds.append([py, "-m", "pip", "uninstall", "-y", *rm])
    hd = holds(have) if (hold and req) else []
    if hd:
        log("  holding the installed major versions (--no-hold to let pip move them): " + ", ".join(hd))
    if req:
        cmds.append([py, "-m", "pip", "install", "--upgrade", *req, *hd])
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
    ok = True
    for p in parts:
        if p in skipped:
            continue
        key = "cnn-cpu" if (p == "cnn" and t == 0) else p
        r = subprocess.run([py, "-c", CHECK[key]], capture_output=True, text=True)
        line = r.stdout.strip() or (r.stderr.strip().splitlines() or ["(no output)"])[-1]
        log(f"  check {p}: {'ok' if r.returncode == 0 else 'NO GPU'} -- {line}")
        ok &= r.returncode == 0
    return 0 if ok else 1
