#!/usr/bin/env python3
"""The shipped Klusters plugin descriptors against the Klusters side of the contract
(neurosuite-3 src/klusters/docs/PLUGIN_API.md, PluginRegistry::parseDescriptor / buildArgv):

  * every src/fiber_kit/klusters/*.yaml is valid YAML (Klusters lists a descriptor that is not as "not
    loaded"), and none is XML (Klusters reads YAML descriptors only, since neurosuite-3 2026-11-30);
  * the schema Klusters reads, every value as its text: a program name, every parameter a mapping with
    name and value (scalars), a declared type among bool|int|real|path|choice|text, a `choice` with
    choices, min <= default <= max for int/real; the klusters block with kind recluster, input
    subsession, a command that places %params and %final;
  * every FK_* parameter of the manifold descriptor is a knob the stage reads (fiber_manifold._KNOBS) and
    the choices of FK_MANIFOLD_CHANNELS are the stage's;
  * `fk install klusters-plugin --dir` writes the YAML descriptors with `config` pointing at the installed
    profiles (read back as the path, a Windows-style path with backslashes included), and removes the
    XML descriptors an older fiber-kit installed there; NEGATIVE CONTROL: a file of another name is kept;
  * the argv Klusters assembles (its paramArgs rule: "--name value", %tokens from the context, the
    installed profile as `config`), run as `fk run ... --dry-run`, is accepted: exit 0, the stage in the
    plan, the FK_* parameters exported for the run.
"""
import json
import os
import subprocess
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fiber_kit import fiber_manifold as fm   # noqa: E402

DESC_DIR = os.path.join(ROOT, "src", "fiber_kit", "klusters")
TYPES = {"bool", "int", "real", "path", "choice", "text"}
fails = 0


def check(ok, what, out=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    if not ok and out:
        print(out[-3000:])
    fails += not ok


def load(path):
    """The descriptor as Klusters reads it: every scalar as its text (yaml-cpp's Scalar())."""
    with open(path, encoding="utf-8") as fh:
        return yaml.load(fh, Loader=yaml.BaseLoader)


def autoclean_plugin(doc, td, env):
    """The fiber-autoclean descriptor: its parameters are flags of the stage, and the argv Klusters builds
    runs the stage on a sub-session (a seed .clu without a stage tag) and delivers %final."""
    import numpy as np
    import test_autoclean as TA
    from fiber_kit import fiber_autoclean as fac, neuro_io as nio
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()) as hlp, contextlib.suppress(SystemExit):
        fac.main(["--help"])
    names = [p["name"] for p in doc["program"]["parameters"]]
    check(all(("--" + n) in hlp.getvalue() for n in names),
          "fiber-autoclean.yaml: every parameter is a flag of the stage: " + str([n for n in names if ("--" + n) not in hlp.getvalue()]))
    check(doc["klusters"].get("integration") == "recluster-integrate" and "config" not in names,
          "fiber-autoclean.yaml integrates as a recluster and needs no config file")
    sub = os.path.join(td, "sub"); os.makedirs(sub)
    base, wav, clu, clc, intr, blank, resv = TA.build(sub, hierarchy=False)
    sel = (clu == 5) | (clu == 6)                                 # the selection: two clusters, as a sub-session
    sbase = os.path.join(sub, "syn--5-6--t")
    np.fromfile(f"{base}.res.1", np.int64)[sel].tofile(f"{sbase}.res.1")
    wav[sel].tofile(f"{sbase}.spk.standard.1")
    nio.write_clu(sbase, 1, clu[sel], variant="standard", tag="")
    with open(f"{base}.yaml") as fi, open(f"{sbase}.yaml", "w") as fo:
        fo.write(fi.read())
    final = f"{sbase}.clu.klusters.1"
    ctx = {"group": "1", "base": os.path.basename(sbase), "final": final, "variant": "standard", "tag": "", "dir": sub}
    argv = klusters_argv(doc, {"q-dirty": "0.15"}, ctx)
    check(argv[0] == "fiber-autoclean" and "--final-clu" in argv and "--q-dirty" in argv and "--clu-method" in argv,
          "fiber-autoclean.yaml: the command is the stage with --final-clu and the dialog's parameters (" + " ".join(argv[:5]) + ")")
    r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autoclean"] + argv[1:], cwd=sub, env=env,
                       capture_output=True, text=True, timeout=300)
    ok = r.returncode == 0 and os.path.exists(final)
    check(ok, "fiber-autoclean.yaml: Klusters' argv runs the stage on the sub-session and writes %final", r.stdout + r.stderr)
    if not ok:
        return
    lab = np.asarray(nio.read_clu_file(final)[1], np.int64)
    c, b, i5 = clu[sel], blank[sel], intr[sel]
    check(len(lab) == int(sel.sum()) and (lab >= 2).all(),
          "... one id per sub-session spike, none of them 0 or 1 (Klusters makes a cluster of every id)")
    a = np.unique(lab[b])
    check(len(a) == 1 and (lab == a[0]).sum() == int(b.sum()), "... the spikes with a zero channel are one cluster of their own")
    five, six = (c == 5) & ~b, (c == 6) & ~b
    kept5 = np.bincount(lab[five]).argmax()
    check(len(np.unique(lab[five])) >= 2 and i5[five][lab[five] != kept5].mean() > 0.6
          and not (set(lab[five]) & set(lab[six])),
          "... the messy cluster comes back as its kept part and pieces, mostly the intruder; no id is shared between the two selected clusters")
    check(len(np.unique(lab[six])) == 1, "NEGATIVE CONTROL: the clean cluster comes back whole")


def autosort_plugin(doc, td, env):
    """The fiber-autosort descriptor: its parameters are flags of the stage, and the argv Klusters builds runs
    the stage on a sub-session (a seed .clu without a stage tag) and delivers %final with a .clc beside it."""
    import numpy as np
    import test_autosort as TS
    from fiber_kit import fiber_autosort as fas, neuro_io as nio
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()) as hlp, contextlib.suppress(SystemExit):
        fas.main(["--help"])
    names = [p["name"] for p in doc["program"]["parameters"]]
    check(all(("--" + n) in hlp.getvalue() for n in names),
          "fiber-autosort.yaml: every parameter is a flag of the stage: " + str([n for n in names if ("--" + n) not in hlp.getvalue()]))
    check(doc["klusters"].get("integration") == "recluster-integrate" and "config" not in names,
          "fiber-autosort.yaml integrates as a recluster and needs no config file")
    sub = os.path.join(td, "asub"); os.makedirs(sub)
    spk, clu, cell = TS.session(np.random.default_rng(5))
    sbase = os.path.join(sub, "syn--sel--t")
    with open(sbase + ".yaml", "w") as fh:
        fh.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                 "spikeDetection:\n  channelGroups:\n    - channels: [0, 1, 2, 3, 4, 5, 6, 7]\n"
                 f"      nSamples: {TS.NS}\n      peakSampleIndex: {TS.PEAK}\n")
    spk.tofile(nio.session_path(sbase, "spk", 1, variant="standard"))
    nio.write_clu(sbase, 1, clu, variant="stderiv", tag="")
    final = f"{sbase}.clu.klusters.1"
    ctx = {"group": "1", "base": os.path.basename(sbase), "final": final, "variant": "stderiv", "tag": "", "dir": sub}
    argv = klusters_argv(doc, {"thr": "0.12"}, ctx)
    check(argv[0] == "fiber-autosort" and "--final-clu" in argv and "--thr" in argv and "--clu-method" in argv
          and "--channels" not in argv,
          "fiber-autosort.yaml: the command is the stage with --final-clu and the dialog's parameters; an empty "
          "channels is left out (" + " ".join(argv[:5]) + ")")
    r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_autosort"] + argv[1:], cwd=sub, env=env,
                       capture_output=True, text=True, timeout=300)
    ok = r.returncode == 0 and os.path.exists(final) and os.path.exists(final.replace(".clu.", ".clc.", 1))
    check(ok, "fiber-autosort.yaml: Klusters' argv runs the stage on the sub-session and writes %final and its .clc", r.stdout + r.stderr)
    if ok:
        lab = np.asarray(nio.read_clu_file(final)[1], np.int64)
        check(len(lab) == len(clu) and (lab >= 2).all() and len(np.unique(lab)) < len(np.unique(clu)),
              "... one id per sub-session spike, none 0 or 1, fewer clusters than were selected")


def klusters_argv(doc, params, ctx):
    """PluginRegistry::buildArgv for a command template, with paramArgs' rules."""
    pargs = []
    for p in doc["program"]["parameters"]:
        name, typ = p["name"], (p.get("type") or "").strip().lower()
        v = params.get(name, p.get("value") or "").strip()
        for k, val in ctx.items():
            v = v.replace("%" + k, val)
        if typ == "bool":
            if v.lower() in ("true", "on", "yes", "1"):
                pargs.append("--" + name)
            continue
        if not v and (p.get("status") or "").strip().lower() != "mandatory":
            continue
        pargs += ["--" + name] + v.split()
    argv = []
    for w in doc["klusters"]["command"].split():
        if w == "%params":
            argv += pargs
        else:
            for k, val in ctx.items():
                w = w.replace("%" + k, val)
            argv.append(w)
    return argv


def main():
    files = sorted(f for f in os.listdir(DESC_DIR) if f.endswith(".yaml"))
    check(len(files) >= 2 and not [f for f in os.listdir(DESC_DIR) if f.endswith(".xml")],
          f"shipped descriptors, YAML only: {files}")
    progs = {}
    for f in files:
        try:
            doc = load(os.path.join(DESC_DIR, f))
        except yaml.YAMLError as e:
            check(False, f"{f} is valid YAML: {e}"); continue
        prog = doc.get("program") if isinstance(doc, dict) else None
        check(isinstance(prog, dict) and prog.get("name"), f"{f}: valid YAML, a program with its name ({prog and prog.get('name')})")
        if not isinstance(prog, dict):
            continue
        progs[f] = doc
        ok = True
        for p in prog.get("parameters") or []:
            if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not isinstance(p.get("value"), str):
                ok = False; print(f"    {f}: a parameter that is not a mapping with scalar name and value: {p}"); continue
            n, typ = p["name"], (p.get("type") or "").strip().lower()
            if typ and typ not in TYPES:
                ok = False; print(f"    {f}: {n}: unknown type {typ!r}")
            if typ == "choice" and not p.get("choices"):
                ok = False; print(f"    {f}: {n}: a choice without choices")
            if typ in ("int", "real"):
                v = float(p["value"])
                lo, hi = p.get("min"), p.get("max")
                if (lo and v < float(lo)) or (hi and v > float(hi)):
                    ok = False; print(f"    {f}: {n}: default {v} outside [{lo}, {hi}]")
        check(ok, f"{f}: every parameter has name/value, a known type, choices for a choice, the default within min/max")
        k = doc.get("klusters") or {}
        check(k.get("kind") == "recluster" and k.get("input") == "subsession"
              and "%params" in (k.get("command") or "") and "%final" in k.get("command", ""),
              f"{f}: a recluster plugin on the sub-session whose command places %params and %final")
    man = progs.get("fiber-kit-manifold.yaml")
    if man is not None:
        mparams = {p["name"]: p for p in man["program"]["parameters"]}
        fk_names = [n for n in mparams if n.startswith("FK_")]
        check(all(n in fm._KNOBS for n in fk_names), f"every FK_* parameter is a knob the stage reads ({[n for n in fk_names if n not in fm._KNOBS]})")
        ch = mparams["FK_MANIFOLD_CHANNELS"]
        check(ch.get("type") == "choice" and ch.get("choices") == ["off", "full"] and ch["value"] == "off",
              "FK_MANIFOLD_CHANNELS is a choice off|full, default off (a combo box in Preferences > Plugins and the run dialog)")
        check(mparams["FK_MANIFOLD_SPK"]["value"] == "%spk", "FK_MANIFOLD_SPK defaults to %spk: the waveform space Klusters shows (super-sample mode follows)")
        check("config" in mparams and "method" in mparams, "the descriptor carries config and method")
        check(man["klusters"].get("integration") == "refine",
              "the manifold plugin integrates as `refine` (children of the same parents; Klusters 0948)")

    # the argv Klusters would run, after fk install, as a dry run
    env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    env["FK_CONFIG"] = os.devnull
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src"), env.get("PYTHONPATH", "")])
    env["PATH"] = os.path.join(ROOT, "scripts") + os.pathsep + env.get("PATH", "")
    fk = [sys.executable, "-c", "from fiber_kit.plan_steps import main; import sys; sys.exit(main(sys.argv[1:]))"]
    with tempfile.TemporaryDirectory() as td:
        plug = os.path.join(td, "plug")
        os.makedirs(plug)
        for old in ("fiber-kit-recluster.xml", "fiber-kit-manifold.xml", "my-plugin.xml"):
            with open(os.path.join(plug, old), "w") as fh:
                fh.write("<program><n>x</n></program>\n")
        r = subprocess.run(fk + ["install", "klusters-plugin", "--dir", plug], cwd=td, env=env, capture_output=True, text=True)
        check(r.returncode == 0, "fk install klusters-plugin --dir", r.stdout + r.stderr)
        left = sorted(f for f in os.listdir(plug) if f.endswith(".xml"))
        check(left == ["my-plugin.xml"], "the XML descriptors of an older fiber-kit are removed; NEGATIVE CONTROL: another .xml is kept: " + str(left))
        inst = {f: load(os.path.join(plug, f)) for f in files}
        cfg = {f: next(p["value"] for p in d["program"]["parameters"] if p["name"] == "config") for f, d in inst.items()
               if any(p["name"] == "config" for p in d["program"]["parameters"])}
        cdir = os.path.join(td, "fiber-kit-configs")
        check(cfg == {"fiber-kit-manifold.yaml": os.path.join(cdir, "fiber-kit-klusters-manifold.yaml"),
                      "fiber-kit-recluster.yaml": os.path.join(cdir, "fiber-kit-klusters.yaml")},
              "the installed descriptors' config is the installed profile's path: " + str(cfg))
        win = r"C:\Users\a b\AppData\fiber-kit-klusters.yaml"
        text = 'value: "@KLUSTERS_CONFIG@"'.replace('"@KLUSTERS_CONFIG@"', json.dumps(win))
        check(yaml.load(text, Loader=yaml.BaseLoader)["value"] == win,
              "a Windows path substituted the way fk install does reads back as the path: " + text)
        sess = os.path.join(td, "rat"); os.makedirs(sess)
        ctx = {"group": "6", "base": os.path.join(sess, "rat--5--t"), "final": os.path.join(sess, "rat--5--t.clu.klusters.6"),
               "variant": "stderiv", "tag": "cur", "dir": sess, "spk": "standard_U4", "supersample": "4"}
        for f in files:
            root = inst[f]                                              # the INSTALLED copy: config points at the profile
            params = {}
            if f == "fiber-autoclean.yaml":
                autoclean_plugin(root, td, env)
                continue
            if f == "fiber-autosort.yaml":
                autosort_plugin(root, td, env)
                continue
            if f == "fiber-kit-manifold.yaml":
                params = {"FK_MANIFOLD_CHANNELS": "full", "FK_MANIFOLD_WINDOW_MIN": "30"}   # what the run dialog holds
            argv = klusters_argv(root, params, ctx)
            check(argv[:2] == ["fk", "run"], f"{f}: the command starts with fk run ({' '.join(argv[:6])})")
            r = subprocess.run(fk + argv[1:] + ["--dry-run"], cwd=sess, env=env, capture_output=True, text=True, timeout=300)
            o = r.stdout + r.stderr
            check(r.returncode == 0 and "step 1/" in r.stdout, f"{f}: Klusters' argv is accepted by fk run (dry run)", o)
            if f == "fiber-kit-manifold.yaml":
                check("fiber-manifold" in r.stdout and "FK_MANIFOLD_CHANNELS=full" in r.stderr and "FK_MANIFOLD_WINDOW_MIN=30" in r.stderr
                      and "FK_MANIFOLD_SPK=standard_U4" in r.stderr,
                      "... the manifold stage runs with the dialog's FK_MANIFOLD_CHANNELS=full, window and the shown space (%spk) exported", o)
    print(f"test_klusters_contract: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
