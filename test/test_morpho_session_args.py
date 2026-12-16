"""fiber-morpho localize / pack read the session's parameter file (0.123.0).

  * with --base and --group alone the channels of the group, nsamp, sr and the probe file come
    from <base>.yaml, and the sidecar is the one the explicit flags give;
  * a derived session (<root>-e) without a file of its own uses the root's;
  * flags on the command line win, and with all of them given nothing is taken;
  * pack takes the recording's high-pass from programs: ndm_hipass, and --lo overrides it;
  * negative controls: no parameter file and no flags is refused with what to give; a group the
    file does not have is refused.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
from fiber_kit import morpho_localize as mlz      # noqa: E402

fails = 0
SH = np.array([[-20.7, 0], [16.6, 20], [-16.6, 40], [12.7, 60], [-12.7, 80], [8.6, 100], [-8.6, 120], [0, 140]], float)
YAML = """parameters: {version: "1.1"}
acquisitionSystem: {nChannels: 16, samplingRate: 30000, nBits: 16}
spikeDetection:
  channelGroups:
    - {channels: [0,1,2,3,4,5,6,7], nSamples: 32, peakSampleIndex: 14, nFeatures: 3}
    - {channels: [8,9,10,11,12,13,14,15], nSamples: 32, peakSampleIndex: 14, nFeatures: 3}
probes:
  - {probeFile: two.probe, channelOffset: 0}
programs:
  - name: ndm_hipass
    parameters:
      - {name: highPassHz, value: 1200, status: Optional}
"""


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what); fails += not ok


def swc(path):
    rows = [(1, 1, 0, 0, 0, 7.0, -1)]
    k = 2; parent = 1
    for i in range(30):
        rows.append((k, 4, 0, 10.0 * (i + 1), 0, 1.6 - 0.035 * i, parent)); parent = k; k += 1
    parent = 1
    for i in range(8):
        rows.append((k, 2, 0, -10.0 * (i + 1), 0, 0.4, parent)); parent = k; k += 1
    with open(path, "w") as fh:
        for r in rows:
            fh.write(" ".join(str(v) for v in r) + "\n")


def body(path):
    with open(path) as fh:
        return [x for x in fh.read().splitlines() if not x.startswith("#")]


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        cell = os.path.join(tmp, "cell.swc"); swc(cell)
        ses = os.path.join(tmp, "ses"); os.makedirs(ses)
        with open(os.path.join(ses, "two.probe"), "w") as fh:
            fh.write("probeFile:\n  sites:\n    count_per_shank: 8\n    geometry:\n"
                     + "".join(f"    - [{x + 200 * s}, {y}]\n" for s in (0, 1) for x, y in SH))
        with open(os.path.join(ses, "r.yaml"), "w") as fh:
            fh.write(YAML)
        t = mlz.build_table([cell], SH, kinds={cell: "pyramidal"}, rotations=(0.0,), depths=np.arange(20, 121, 20.0), laterals=np.arange(10, 71, 20.0))
        pick = rng.choice(len(t), 4, replace=False); wave = -np.hanning(33)[:32]
        clu = np.repeat(np.arange(2, 6), 150).astype(np.int32)
        spk = np.clip(np.stack([np.outer(wave, t.profiles[pick[c - 2]]) * 3000 + rng.normal(0, 3, (32, 8)) for c in clu]), -32000, 32000).astype(np.int16)
        res = np.sort(rng.integers(100, 10_000_000, len(clu))).astype(np.int64)
        for b in ("r", "r-e"):
            spk.tofile(os.path.join(ses, f"{b}.spk.standard.2")); res.tofile(os.path.join(ses, f"{b}.res.2"))
            np.r_[np.int32(4), clu].astype(np.int32).tofile(os.path.join(ses, f"{b}.clu.stderiv.2.t"))
        env = dict(os.environ, PYTHONPATH=SRC); env.pop("FIBER_PROBE_FLIP_Y", None)
        grid = ["--min-spikes", "100", "--step", "20", "--depth-min", "20", "--depth-max", "120", "--lat-min", "10", "--lat-max", "70",
                "--rotations", "0", "--atoms", "0", "--morphologies", cell, "--allow-unmanifested", "--kind", "pyramidal"]

        def loc(base, extra, out, cwd=ses, tab="t.npz"):
            return subprocess.run([sys.executable, "-m", "fiber_kit.morpho_study", "localize", "--base", base, "--group", "2", "--variant", "stderiv",
                                   "--tag", "t", "--table", os.path.join(tmp, tab), "--out", os.path.join(tmp, out)] + grid + extra,
                                  cwd=cwd, env=env, capture_output=True, text=True)
        flags = ["--probe", os.path.join(ses, "two.probe"), "--channels", "8,9,10,11,12,13,14,15", "--nsamp", "32", "--nchan", "8", "--sr", "30000"]
        r1 = loc("r", flags, "explicit.tsv"); r2 = loc("r", [], "auto.tsv")
        check(r1.returncode == 0 and r2.returncode == 0, "localize runs with every flag, and with --base and --group alone" + ("" if r1.returncode == r2.returncode == 0 else ": " + (r1.stderr + r2.stderr)[-400:]))
        if r1.returncode == 0 and r2.returncode == 0:
            check(body(os.path.join(tmp, "explicit.tsv")) == body(os.path.join(tmp, "auto.tsv")) and len(body(os.path.join(tmp, "auto.tsv"))) == 5,
                  "the sidecar from the parameter file is the one the explicit flags give")
            check("r.yaml: channels 8,9,10,11,12,13,14,15; nsamp 32; sr 30000; probe two.probe" in r2.stdout, "the run says what it took and from which file")
            check("nothing taken, all given on the command line" in r1.stdout, "with every flag given nothing is taken from the file")
            got = sorted((float(x.split("\t")[6]), float(x.split("\t")[7])) for x in body(os.path.join(tmp, "auto.tsv"))[1:])
            check(got == sorted((t.grid[j, 1], t.grid[j, 2]) for j in pick), "and the units are found where they were made (the group's own sites were read)")
        r3 = loc("r-e", [], "derived.tsv")
        check(r3.returncode == 0 and "r.yaml" in r3.stdout and body(os.path.join(tmp, "derived.tsv")) == body(os.path.join(tmp, "explicit.tsv")),
              "a derived session without a file of its own uses the root's" + ("" if r3.returncode == 0 else ": " + r3.stderr[-300:]))
        r3b = loc("r", ["--lineage", "e"], "lineage.tsv")
        check(r3b.returncode == 0 and body(os.path.join(tmp, "lineage.tsv")) == body(os.path.join(tmp, "explicit.tsv")) and "waveforms: r-e.spk.standard.2" in r3b.stdout,
              "--base r --lineage e reads the signal base r-e" + ("" if r3b.returncode == 0 else ": " + r3b.stderr[-300:]))
        r4 = loc("r", ["--nsamp", "16"], "wrong.tsv")
        check(r4.returncode != 0 or body(os.path.join(tmp, "wrong.tsv")) != body(os.path.join(tmp, "explicit.tsv")), "a flag on the command line wins over the file (a wrong --nsamp is used, and shows)")
        bare = os.path.join(tmp, "bare"); os.makedirs(bare)
        for f in os.listdir(ses):
            if f.startswith("r.") and not f.endswith(".yaml"):
                shutil.copy(os.path.join(ses, f), bare)
        r5 = loc("r", [], "bare.tsv", cwd=bare)
        check(r5.returncode != 0 and "give --probe and --channels" in (r5.stderr + r5.stdout), "no parameter file and no flags: refused, with what to give (negative control)")
        r6 = loc("r", flags, "bare2.tsv", cwd=bare)
        check(r6.returncode == 0 and "no parameter file" in r6.stdout and body(os.path.join(tmp, "bare2.tsv")) == body(os.path.join(tmp, "explicit.tsv")), "no parameter file but every flag: as before")
        r7 = subprocess.run([sys.executable, "-m", "fiber_kit.morpho_study", "localize", "--base", "r", "--group", "5", "--variant", "stderiv", "--tag", "t",
                             "--out", os.path.join(tmp, "g5.tsv")] + grid, cwd=ses, env=env, capture_output=True, text=True)
        check(r7.returncode != 0 and "group 5 out of range" in (r7.stderr + r7.stdout), "a group the file does not have is refused (negative control)")

        pk = [sys.executable, "-m", "fiber_kit.morpho_study", "pack", "--base", "r", "--group", "2", "--morphologies", cell, "--density", "100000", "--thickness", "40",
              "--radius", "60", "--layer-depth", "60", "--seeds", "1", "--extra-sd", "5"]
        p1 = subprocess.run(pk, cwd=ses, env=env, capture_output=True, text=True)
        check(p1.returncode == 0 and "high-pass 1200 Hz" in p1.stdout and "filter 1200 Hz" in p1.stdout, "pack takes the group and the high-pass from the file" + ("" if p1.returncode == 0 else ": " + p1.stderr[-300:]))
        p2 = subprocess.run(pk + ["--lo", "800"], cwd=ses, env=env, capture_output=True, text=True)
        check(p2.returncode == 0 and "filter 800 Hz" in p2.stdout and "high-pass 1200" not in p2.stdout, "--lo on the command line wins")
        # the pipeline's parameters override the session file's plugin parameters
        pf = os.path.join(ses, "r.ndm.default.pipeline")
        def pipe(nodes):
            with open(pf, "w") as fh:
                fh.write("nodes:\n" + "".join(f"  - {{id: n{i}, type: {t}, enabled: {str(en).lower()}, params: {{{ps}}}}}\n" for i, (t, en, ps) in enumerate(nodes)) + "edges: []\n")
        pipe([("ndm_start", True, ""), ("ndm_hipass", True, "highPassHz: 1500")])
        q1 = subprocess.run(pk, cwd=ses, env=env, capture_output=True, text=True)
        check(q1.returncode == 0 and "filter 1500 Hz" in q1.stdout and "high-pass 1500 Hz (pipeline r.ndm.default.pipeline)" in q1.stdout,
              "a pipeline node's highPassHz overrides the session file's ndm_hipass entry, and the run says where it is from")
        pipe([("ndm_hipass", False, "highPassHz: 1500")])
        q2 = subprocess.run(pk, cwd=ses, env=env, capture_output=True, text=True)
        check(q2.returncode == 0 and "filter 1200 Hz" in q2.stdout and "(session file)" in q2.stdout, "a disabled node does not count: the session file's value (negative control)")
        pipe([("ndm_hipass", True, "highPassHz: 1500"), ("ndm_hipass", True, "highPassHz: 900")])
        q3 = subprocess.run(pk, cwd=ses, env=env, capture_output=True, text=True)
        check(q3.returncode == 0 and "disagree on highPassHz (1500, 900)" in q3.stdout and "filter 1200 Hz" in q3.stdout, "two nodes that disagree: said, and the session file's value is used")
        pipe([("ndm_hipass", True, "highPassHz: 1500"), ("ndm_hipass", True, "highPassHz: 1500, lowPassHz: ''")])
        q4 = subprocess.run(pk, cwd=ses, env=env, capture_output=True, text=True)
        check(q4.returncode == 0 and "filter 1500 Hz" in q4.stdout, "two nodes that agree count; an empty value does not override")
        up = os.path.join(tmp, "3.upstream")
        with open(up, "w") as fh:
            fh.write("program: ndm_detectspikes\nmethod\tstderiv\nprogram: ndm_hipass\nhighPassHz\t700\n")
        q5 = subprocess.run(pk, cwd=ses, env=dict(env, NDM_UPSTREAM_PARAMS=up), capture_output=True, text=True)
        check(q5.returncode == 0 and "filter 700 Hz" in q5.stdout and "the step before" in q5.stdout, "under ndm_start the step before this one wins over the pipeline file")
        q6 = subprocess.run(pk + ["--lo", "650"], cwd=ses, env=dict(env, NDM_UPSTREAM_PARAMS=up), capture_output=True, text=True)
        check(q6.returncode == 0 and "filter 650 Hz" in q6.stdout, "and the command line wins over all of them")
        os.remove(pf)
        q7 = subprocess.run([pk[0], pk[1], pk[2], "pack", "--base", "r-e", "--group", "2"] + pk[8:], cwd=ses, env=env, capture_output=True, text=True)
        pipe([("ndm_hipass", True, "highPassHz: 1500")])
        q8 = subprocess.run([pk[0], pk[1], pk[2], "pack", "--base", "r-e", "--group", "2"] + pk[8:], cwd=ses, env=env, capture_output=True, text=True)
        check(q7.returncode == 0 and "filter 1200 Hz" in q7.stdout and q8.returncode == 0 and "filter 1500 Hz" in q8.stdout, "a derived session takes the root session's pipeline file")
        os.remove(pf)
        p3 = subprocess.run(pk[:4] + pk[8:], cwd=ses, env=env, capture_output=True, text=True)
        check(p3.returncode != 0 and "give --probe and --channels" in (p3.stderr + p3.stdout), "pack without a session and without flags is refused (negative control)")

    print("\n%s" % ("ALL OK" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
