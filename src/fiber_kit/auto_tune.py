"""FK_AUTO_TUNE: the performance knobs of fiber-kit.yaml set from this machine's cores and memory.

A tuned fiber-kit.yaml travels between machines (a 128-core server, a desktop), but its worker counts suit
one of them.  With FK_AUTO_TUNE on, the knobs below are overridden from the machine: the record `fk install
gpu` wrote for this host (gpu_install.read_record), or, without one, the same probe run now.  Every knob
here only sets how much runs at once -- the stages give the same result for any value -- so the override
never changes a sort, only its speed and its memory.

    cores   the CPUs this process may use (affinity), capped by a cgroup CPU quota
    ram     usable memory in GiB (installed, capped by a cgroup limit)

    knob                    set to                                   why
    FK_SESSION_JOBS         1                                        the chunks one after another, BLAS threaded
                                                                     inside each (better on the lab's machines than
                                                                     a process per chunk; the profiles' value too)
    FK_REFINE_CHUNK_JOBS    min(cores, ram / FK_SESSION_JOB_MEM_GIB)  one chunk per process, a chunk's memory each
    FK_REFINE_AB_JOBS       cores                                    threads over clusters' templates
    FK_POLISH_JOBS          min(cores, ram / 1 GiB)                  island-pass workers (one BLAS thread each)
    FK_STOCH_JOBS           min(cores, ram / 1 GiB)                  independent resampling draws
    FK_CONSENSUS_WORKERS    0 (every core)                           independent t-SNE runs
    FK_CONSENSUS_JOBS       1                                        threads inside a run (workers x jobs)
    FK_MANIFOLD_JOBS        0 (one per CPU)

Precedence: a CLI flag or plan param > an exported FK_* variable > FK_AUTO_TUNE > fiber-kit.yaml > the
default.  FK_AUTO_TUNE: off (default: the yaml as written) | on | report (log what `on` would set, change
nothing).
"""
import os

MODES = ("off", "on", "report")
KNOBS = ("FK_SESSION_JOBS", "FK_REFINE_CHUNK_JOBS", "FK_REFINE_AB_JOBS", "FK_POLISH_JOBS", "FK_STOCH_JOBS",
         "FK_CONSENSUS_WORKERS", "FK_CONSENSUS_JOBS", "FK_MANIFOLD_JOBS")


def mode(cfg=None, env=None):
    env = os.environ if env is None else env
    v = env.get("FK_AUTO_TUNE")
    if v is None or str(v).strip() == "":
        v = (cfg or {}).get("FK_AUTO_TUNE")
    v = "off" if v is None or v is False or str(v).strip() == "" else str(v).strip().lower()
    v = {"0": "off", "false": "off", "no": "off", "1": "on", "true": "on", "yes": "on"}.get(v, v)
    if v not in MODES:
        raise SystemExit(f"fiber-kit: FK_AUTO_TUNE={v!r}: one of {', '.join(MODES)}")
    return v


def machine(rec=None):
    """(cores, ram GiB, where from): the host's record when there is one for this host, else a probe now."""
    try:
        from . import gpu_install as gi
    except ImportError:                                  # pragma: no cover
        import gpu_install as gi
    import platform
    rec = gi.read_record() if rec is None else rec
    if rec and rec.get("host") == platform.node() and rec.get("cpus") and rec.get("memory"):
        cpus, mem, src = rec["cpus"], rec["memory"], f"the machine record ({rec.get('recorded', '?')})"
    else:
        cpus, mem, src = gi.system_cpus(), gi.system_memory(), "a probe (no machine record for this host: fk install gpu --check)"
    cores = cpus.get("usable") or cpus.get("logical") or 1
    if cpus.get("quota"):
        cores = max(1, min(cores, int(cpus["quota"])))
    ram = (mem.get("usable_mib") or 0) / 1024.0
    return int(cores), ram, src


def values(cfg, cores, ram):
    """{knob: value} for this machine."""
    def num(k, d):
        try:
            return float((cfg or {}).get(k) or os.environ.get(k) or d)
        except (TypeError, ValueError):
            return d
    job_mem = num("FK_SESSION_JOB_MEM_GIB", 4.0) or 4.0
    def by_mem(per):
        return (max(1, int(ram // per)) if ram > 0 else cores)
    return {
        "FK_SESSION_JOBS": 1,
        "FK_REFINE_CHUNK_JOBS": max(1, min(cores, by_mem(job_mem))),
        "FK_REFINE_AB_JOBS": max(1, cores),
        "FK_POLISH_JOBS": max(1, min(cores, by_mem(1.0))),
        "FK_STOCH_JOBS": max(1, min(cores, by_mem(1.0))),
        "FK_CONSENSUS_WORKERS": 0,
        "FK_CONSENSUS_JOBS": 1,
        "FK_MANIFOLD_JOBS": 0,
    }


def apply(cfg, env=None, log=None, rec=None):
    """cfg with the performance knobs overridden for this machine when FK_AUTO_TUNE is on (a copy; cfg as
    given when off).  Knobs exported in `env` are left to the environment.  Returns (cfg, {knob: (yaml
    value, new value)})."""
    env = os.environ if env is None else env
    m = mode(cfg, env)
    if m == "off":
        return cfg, {}
    cores, ram, src = machine(rec)
    want = values(cfg, cores, ram)
    out, changed = dict(cfg or {}), {}
    for k, v in want.items():
        if str(env.get(k, "")).strip() != "":
            continue                                     # exported: the caller's choice
        old = (cfg or {}).get(k)
        if str(old) != str(v):
            changed[k] = (old, v)
        if m == "on":
            out[k] = v
    if log:
        what = ", ".join(f"{k}={v}" + (f" (was {o})" if o is not None else "") for k, (o, v) in changed.items()) \
            or "nothing to change"
        log(f"FK_AUTO_TUNE={m}: {cores} cores, {ram:.0f} GiB from {src} -> "
            + ("would set " if m == "report" else "") + what)
    return (out if m == "on" else cfg), changed
