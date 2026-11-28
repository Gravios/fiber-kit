"""neuro_io's path functions in a units databank session (neurosuite-3 databank.md).

A tool passes the SESSION base (<dir>/<session>); in a session whose YAML says
``databank: {layout: units, version: 1}`` the path functions put and find a group's files in
units/probe_<id+1>/spk_group_<g>/.  The same calls on a flat copy (no key) use the top.

  * write_res / write_clu / write_fet / write_spk with the session base: each file in its
    group's directory (group 2, probeId 1, in probe_0002), the directory made by the writer;
    nothing at the top;
  * read_res / read_clu_at / read_fet_at / open_spk / resolve / resolve_any / resolve_input /
    sibling_variants / spk_variant / supersampled_res with the session base find them;
  * the flat copy: the same calls, every file at the top, byte for byte the units copy's;
  * a group's base, or a base with no YAML beside it, is used as it is (a sub-session);
  * the session's own types (.evt, the EMG files) stay at the top;
  * NEGATIVE CONTROL: with the layout key removed from the units YAML, read_res misses the
    group's file (the session is flat again) -- the lookup is what finds it;
  * a layout version not known: ValueError, nothing written;
  * a real stage, fiber_clean, given the session base of a flat and a units copy of one
    synthetic group 2: its .clu and .tsv report in probe_0002/spk_group_0002/ of the units
    copy, byte for byte the flat run's at the top;
  * the same through scripts/fiber-pipeline (a one-step plan, fiber-clean): the runner names the
    group's files under the group's directory too (its banner, its clu path);
  * fiber_subsession export from a units session reads the group's files from its directory, and
    its YAML copy says flat, so a stage on the sub-session finds the sub-session's files.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import neuro_io as nio  # noqa: E402

fails = 0


def check(ok, what, detail=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what + ("" if ok else f"\n        {detail}"))
    fails += not ok


YAML = """{key}acquisitionSystem: {{nBits: 16, nChannels: 8, samplingRate: 20000}}
spikeDetection:
  channelGroups:
    - channels: [0, 1, 2, 3]
      nSamples: 8
    - channels: [4, 5, 6, 7]
      nSamples: 8
      probeId: 1
"""
UNITS = "databank: {layout: units, version: 1}\n"


def make(d, key):
    os.makedirs(d)
    with open(os.path.join(d, "s.yaml"), "w") as fh:
        fh.write(YAML.format(key=key))
    return os.path.join(d, "s")


def write_all(base):
    for g in (1, 2):
        n = 5 + g
        nio.write_res(base, g, np.arange(n) * 100, variant="standard")
        nio.write_clu(base, g, np.arange(n) % 3, variant="standard", tag="refine")
        nio.write_fet(base, g, np.ones((n, 4), np.int64) * g, variant="stderiv")
        nio.write_spk(base, g, np.full((n, 8, 4), g, np.int16), variant="stderiv")


def tree(d):
    out = {}
    for root, _, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, d)] = fh.read()
    return out


def synth_session(d, key, rng):
    ns, nc, n = 52, 4, 900
    t = np.arange(ns) - 26
    lab = rng.integers(2, 5, n)
    lab[:60] = 1
    shape = np.exp(-0.5 * (t / 2.0) ** 2)[:, None]
    gain = {1: (0, 0, 0, 0), 2: (300, 150, 60, 20), 3: (40, 280, 160, 30), 4: (20, 60, 150, 320)}
    wav = np.stack([-shape * np.array(gain[k]) for k in lab]) + rng.normal(0, 12, (n, ns, nc))
    yaml = YAML.replace("nSamples: 8", "nSamples: 52\n      peakSampleIndex: 26")
    os.makedirs(d)
    with open(os.path.join(d, "s.yaml"), "w") as fh:
        fh.write(yaml.format(key=key).replace("samplingRate: 20000", "samplingRate: 32552"))
    base = os.path.join(d, "s")
    nio.write_res(base, 2, np.arange(n, dtype=np.int64) * 200 + 1000)
    nio.write_spk(base, 2, np.clip(np.rint(wav), -32768, 32767).astype(np.int16), variant="standard")
    nio.write_clu(base, 2, lab, variant="standard", tag="in")
    return base, lab


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return env


def runner(td):
    """A one-step plan (fiber-clean) through scripts/fiber-pipeline on a flat and a units copy."""
    out = {}
    for name, key in (("pf", ""), ("pu", UNITS)):
        d = os.path.join(td, name)
        synth_session(d, key, np.random.default_rng(5))
        plan = os.path.join(td, name + ".plan.yaml")
        with open(plan, "w") as fh:
            fh.write("pipeline:\n  - {stage: fiber-clean, name: clean, in: in, out: cl}\n")
        bind = os.path.join(td, "bin")
        if not os.path.isdir(bind):                      # the stage command, as an installed fiber-kit has it
            os.makedirs(bind)
            with open(os.path.join(bind, "fiber-clean"), "w") as fh:
                fh.write(f"#!/bin/sh\nexec {sys.executable} -m fiber_kit.fiber_clean \"$@\"\n")
            os.chmod(os.path.join(bind, "fiber-clean"), 0o755)
        env = dict(_env(), FK_DIR=d, FK_SESS="s", FK_REALIGN_VARIANT="standard")
        env["PATH"] = os.pathsep.join([bind, env.get("PATH", "")])
        r = subprocess.run(["bash", os.path.join(HERE, "..", "scripts", "fiber-pipeline"), "2", "--plan", plan],
                           cwd=d, env=env, capture_output=True, text=True, timeout=900)
        out[name] = (r.returncode, r.stdout + r.stderr, tree(d))
    (rf, _, tf), (ru, lu, tu) = out["pf"], out["pu"]
    g2 = "units/probe_0002/spk_group_0002/"
    mine = [n for n in tf if n.startswith("s.") and n != "s.yaml" and (".cl" in n)]
    check(rf == 0 and ru == 0 and "s.clu.standard.2.cl" in mine
          and all(tu.get(g2 + n) == tf[n] for n in mine)
          and not any(n.startswith(("s.clu.", "s.clean.")) for n in tu),
          "fiber-pipeline (fiber-clean) on the units copy: the step's .clu and report in group 2's directory, "
          "the flat run's bytes", (rf, ru, sorted(tu)[:20], lu[-1200:]))


def subsession(td):
    """fiber_subsession export from a units session."""
    from fiber_kit import fiber_subsession as fss
    base, lab = synth_session(os.path.join(td, "ss"), UNITS, np.random.default_rng(7))
    rows = np.flatnonzero(lab == 3)
    out = base + "--3--sub"
    written = fss.export(base, 2, rows, out, seed_ids=lab[rows], seed_variant="standard", seed_tag="in")
    names = sorted(os.path.basename(p) for p in written)
    y = out + ".yaml"
    check(os.path.isfile(out + ".res.2") and os.path.isfile(out + ".spk.standard.2") and "s--3--sub.yaml" in names
          and nio.read_databank(y).layout == "flat" and len(nio.read_res(out, 2)) == rows.size,
          "fiber_subsession export: the group's files read from its directory; the sub-session flat, beside its YAML",
          names)
    r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_clean", out, "2", "--clu-method", "standard",
                        "--clu-stage", "in"], capture_output=True, text=True, env=_env(), timeout=900)
    check(r.returncode == 0 and os.path.isfile(out + ".clu.standard.2.in_clean"),
          "a stage on the sub-session finds and writes its files beside its YAML", (r.stdout + r.stderr)[-800:])


def clean_stage(td):
    """fiber_clean on group 2 of a flat and a units copy of one synthetic session."""
    rng = np.random.default_rng(3)
    ns, nc, n = 52, 4, 900
    t = np.arange(ns) - 26
    lab = rng.integers(2, 5, n)
    lab[:60] = 1
    shape = np.exp(-0.5 * (t / 2.0) ** 2)[:, None]
    gain = {1: (0, 0, 0, 0), 2: (300, 150, 60, 20), 3: (40, 280, 160, 30), 4: (20, 60, 150, 320)}
    wav = np.stack([-shape * np.array(gain[k]) for k in lab]) + rng.normal(0, 12, (n, ns, nc))
    out = {}
    yaml = YAML.replace("nSamples: 8", "nSamples: 52\n      peakSampleIndex: 26")
    for name, key in (("cf", ""), ("cu", UNITS)):
        d = os.path.join(td, name)
        os.makedirs(d)
        with open(os.path.join(d, "s.yaml"), "w") as fh:
            fh.write(yaml.format(key=key).replace("samplingRate: 20000", "samplingRate: 32552"))
        base = os.path.join(d, "s")
        nio.write_res(base, 2, np.arange(n, dtype=np.int64) * 200 + 1000)
        nio.write_spk(base, 2, np.clip(np.rint(wav), -32768, 32767).astype(np.int16), variant="standard")
        nio.write_clu(base, 2, lab, variant="standard", tag="in")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_clean", base, "2", "--clu-method", "standard",
                            "--clu-stage", "in"], capture_output=True, text=True, env=env, timeout=900)
        out[name] = (r.returncode, (r.stdout + r.stderr)[-1500:], tree(d))
    (rf, lf, tf), (ru, lu, tu) = out["cf"], out["cu"]
    g2 = "units/probe_0002/spk_group_0002/"
    made = sorted(n for n in tf if n not in ("s.yaml",) and ".in" in n and n.endswith(("in_clean", ".tsv")))
    check(rf == 0 and ru == 0 and made and sorted(n for n in tu if "/" not in n) == ["s.yaml"]
          and all(tu.get(g2 + n) == tf[n] for n in tf if n != "s.yaml"),
          "fiber_clean given the session base: every file of group 2 in its directory, the flat run's bytes (%s)"
          % ", ".join(made), (rf, ru, sorted(tu), lu[-800:], lf[-400:]))


def main():
    td = tempfile.mkdtemp()
    try:
        ub = make(os.path.join(td, "u"), UNITS)
        fb = make(os.path.join(td, "f"), "")
        write_all(ub)
        write_all(fb)
        tu, tf = tree(os.path.join(td, "u")), tree(os.path.join(td, "f"))
        g1 = "units/probe_0001/spk_group_0001/"
        g2 = "units/probe_0002/spk_group_0002/"
        top = sorted(n for n in tu if "/" not in n)       # (the YAML is popped below)
        check(top == ["s.yaml"] and all(n.startswith(g1) and n.endswith(".1") or n.startswith(g1) and ".1." in n
                                        for n in tu if n.startswith(g1))
              and sum(n.startswith(g1) for n in tu) == 4 and sum(n.startswith(g2) for n in tu) == 4,
              "the writers, given the session base, put each group's files in its directory (group 2 in probe_0002)",
              sorted(tu))
        tu.pop("s.yaml"), tf.pop("s.yaml")                     # the key: the one difference
        check(sorted(n for n in tf) == sorted(n.split("/")[-1] for n in tu)
              and all(tf[n.split("/")[-1]] == v for n, v in tu.items()),
              "the flat copy: the same files at the top, byte for byte", sorted(tf))

        gb2 = os.path.join(td, "u", g2, "s")
        r = nio.read_res(ub, 2)
        check(len(r) == 7 and r[-1] == 600, "read_res with the session base reads group 2's .res", r)
        _, ids = nio.read_clu_at(ub, 2, variant="standard", tag="refine")
        check(list(ids) == [0, 1, 2, 0, 1, 2, 0], "read_clu_at finds the staged .clu", ids)
        fet = nio.read_fet_at(ub, 1, variant="stderiv")
        check(fet.ok and fet.values.shape == (6, 4) and int(fet.values[0, 0]) == 1, "read_fet_at", fet)
        mm, ri = nio.open_spk(ub, 2, 8, 4)
        check(mm.shape == (7, 8, 4) and int(mm[0, 0, 0]) == 2 and ri.path == gb2 + ".spk.stderiv.2",
              "open_spk (prefer_derived) opens group 2's .spk.stderiv in its directory", ri)
        check(nio.spk_variant(ri.path, ub, 2) == "stderiv", "spk_variant takes the session base")
        check(nio.resolve(ub, "res", 2, "stderiv").path == gb2 + ".res.standard.2"
              and nio.resolve_any(ub, "res", 2).found
              and nio.resolve_input(ub, "fet", 2, ["stderiv"]).path == gb2 + ".fet.stderiv.2"
              and nio.sibling_variants(ub, "clu", 2, tag="refine") == ["standard"],
              "resolve / resolve_any / resolve_input / sibling_variants find group 2's files")
        check(nio.supersampled_res(ub, 2, 4).path == gb2 + ".res.standard_U4.2",
              "supersampled_res names the tick res in the group's directory")
        check(nio.session_path(gb2, "res", 2, "standard") == gb2 + ".res.standard.2"
              and nio.session_path(os.path.join(td, "nowhere", "s"), "res", 2) == os.path.join(td, "nowhere", "s") + ".res.2",
              "a group's base, or a base without a YAML beside it, is used as it is")
        check(nio.session_path(ub, "evt", 1) == ub + ".evt.1" and nio.session_path(ub, "res", 1, "emg") == ub + ".res.emg.1"
              and nio.session_path(ub, "clu", "N") == ub + ".clu.N",
              "the session's own types (.evt, the EMG files) and a group that is not a number: at the top")

        # NEGATIVE CONTROL: without the key the session is flat, and group 2's .res is not at the top
        yu = ub + ".yaml"
        with open(yu) as fh:
            text = fh.read()
        with open(yu, "w") as fh:
            fh.write(text.replace(UNITS, ""))
        os.utime(yu, ns=(1, 1))                                   # a new stamp: the lookup is not cached
        check(not nio.resolve_any(ub, "res", 2).found, "NEGATIVE CONTROL: the key removed, the group's .res is not found")
        with open(yu, "w") as fh:
            fh.write(text.replace("version: 1", "version: 9"))
        os.utime(yu, ns=(2, 2))
        before = tree(os.path.join(td, "u"))
        try:
            nio.write_res(ub, 1, np.arange(3), variant="standard")
            raised = False
        except ValueError as e:
            raised = "version 9" in str(e)
        check(raised and tree(os.path.join(td, "u")) == before, "a layout version not known: ValueError, nothing written")
        clean_stage(td)
        runner(td)
        subsession(td)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print("test_neuro_io_units_layout: " + ("FAILED" if fails else "PASS") + f" ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
