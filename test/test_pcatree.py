#!/usr/bin/env python3
"""test_pcatree.py -- fiber_pcatree: the tree of local PCA spaces (.pct) and a pipeline step's nodes.

The bytes and the fit against neurosuite-3's are test_golden_formats.py's (golden.pct.1,
pct_fit_case.*).  Checked here:

  * the file: write / read round trip, field for field; refused: another magic, a newer version, a
    file cut short, bytes after the last node, an alias with no parent, a basis that is not whole;
  * members_hash: the same for the rows in any order, another for one row more or another row;
  * record_stage on a session of three units (4 channels, records jittered by up to 2 samples):
      - step 1 (base -> s1): unit B's two clusters merged, unit A's split in two halves, unit C's
        renamed.  A ROOT (all spikes, not aligned); an OPEN node for each cluster a new one came
        from, from ROOT; the merged cluster's node from both B nodes (the bigger share first); each
        half's node from A's; the merged node aligned (a mean shift near the jitter, its largest
        eigenvalue on its biggest channel below the one as stored); its time span from the .res
        -- NEGATIVE CONTROLS: the renamed cluster and the noise bin make no node;
      - step 2 (s1 -> s2): the halves joined again and half of C moved into the merged B.  s1's
        tree is carried on (its nodes kept, s1's file left as it was); the joined cluster has the
        members of A's OPEN node, so it makes none; the grown B's node comes from the merged node
        (found in s1's tree) and an OPEN node of the renamed C, and what is left of C from that;
  * NEGATIVE CONTROLS: in == out, or two .clu of different spike counts: nothing written; an out
    .pct that cannot be read is left as it is; an in .pct of another space starts a new tree;
  * fiber-pipeline (stand-in stages and fiber-pcatree first on PATH): after each plan step it runs
    `fiber-pcatree record <session> <elec> --method <m> --in <in> --out <out> --action <stage>
    --step <n>`; a fiber-pcatree that fails is reported and the run goes on -- NEGATIVE CONTROLS:
    none after a fiber-rdr step, none with FK_PCT=0.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_pcatree as fpt   # noqa: E402
from fiber_kit import neuro_io as nio        # noqa: E402

fails = 0
NS, NC, M = 24, 4, "raw"
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PIPE = os.path.join(ROOT, "scripts", "fiber-pipeline")


def check(ok, what, extra=""):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what + (("\n        " + str(extra)) if (not ok and extra) else ""))
    fails += not ok


def rb(path):
    with open(path, "rb") as fh:
        return fh.read()


def wb(path, data):
    with open(path, "wb") as fh:
        fh.write(data)


def raises(fn):
    try:
        fn()
    except ValueError as e:
        return str(e)
    return ""


def session(d):
    """Units A (rows of cluster 2), B (clusters 3 and 4: a third of its rows), C (5); 20 noise rows (0)."""
    rng = np.random.default_rng(7)
    t = np.arange(NS) - 10
    shape = np.where(np.abs(t) <= 4, -(64 - 4 * t * t), np.where((t > 4) & (t <= 10), 2 * (t - 4) * (10 - t), 0))
    amps = {2: (14, 6, 2, 1), 3: (3, 12, 9, 2), 5: (1, 2, 8, 15)}
    lab = np.concatenate([np.full(300, 2), np.full(300, 3), np.full(300, 5), np.zeros(20, int)])
    rng.shuffle(lab)
    spk = np.zeros((lab.size, NS, NC), np.int16)
    for i, u in enumerate(lab):
        jit = int(rng.integers(-2, 3))
        a = amps.get(int(u), (1, 1, 1, 1))
        for ch in range(NC):
            spk[i, :, ch] = np.roll(shape, jit) * a[ch] + rng.integers(-6, 7, NS)
    clu = lab.copy()
    b = np.flatnonzero(lab == 3)
    clu[b[::3]] = 4
    base = os.path.join(d, "s")
    spk.tofile(f"{base}.spk.{M}.1")
    nio.write_res(base, 1, np.arange(lab.size, dtype=np.int64) * 100 + 1000)
    nio.write_clu_file(f"{base}.clu.{M}.1", clu)
    return base, clu


def runner():
    print("fiber-pipeline records each step's tree:")
    tmp = tempfile.mkdtemp()
    try:
        bindir, sess = os.path.join(tmp, "bin"), os.path.join(tmp, "sess")
        os.mkdir(bindir)
        os.mkdir(sess)
        calls = os.path.join(tmp, "calls")
        for name, body in (("fiber-clean", "exit 0"), ("fiber-rdr", "exit 0"),
                           ("fiber-pcatree", f'echo "$*" >> {calls}; exit "${{PCT_RC:-0}}"')):
            with open(os.path.join(bindir, name), "w") as fh:
                fh.write("#!/usr/bin/env bash\n" + body + "\n")
            os.chmod(os.path.join(bindir, name), 0o755)
        for method in ("stderiv", "standard"):
            with open(os.path.join(sess, f"sess.clu.{method}.1.t0"), "wb") as fh:
                fh.write(b"\0" * 8)
        with open(os.path.join(sess, "plan.yaml"), "w") as fh:
            fh.write("pipeline:\n  - {stage: fiber-clean, in: t0, out: t1}\n  - {stage: fiber-rdr, in: t1, out: t1}\n"
                     "  - {stage: fiber-clean, in: t1, out: t2}\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("FK_", "FIBER_"))}
        env.update(PYTHONPATH=os.path.join(ROOT, "src"), PATH=bindir + os.pathsep + os.environ["PATH"])

        def run(**extra):
            if os.path.exists(calls):
                os.remove(calls)
            r = subprocess.run(["bash", PIPE, "1", "--plan", "plan.yaml"], cwd=sess, env=dict(env, **extra),
                               capture_output=True, text=True)
            return r, (rb(calls).decode().splitlines() if os.path.exists(calls) else [])

        r, got = run()
        want = ["record sess 1 --method stderiv --in t0 --out t1 --action fiber-clean --step 1",
                "record sess 1 --method stderiv --in t1 --out t2 --action fiber-clean --step 3"]
        check(r.returncode == 0 and got == want, "after each step but fiber-rdr: fiber-pcatree record, the step's tags",
              (got, r.stderr[-400:]))
        r, got = run(PCT_RC="2")
        check(r.returncode == 0 and len(got) == 2 and "was not recorded" in r.stderr,
              "a fiber-pcatree that fails is reported, and the run goes on", r.stderr[-400:])
        r, got = run(FK_PCT="0")
        check(r.returncode == 0 and got == [], "NEGATIVE CONTROL: FK_PCT=0 records nothing")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    print("the file:")
    with tempfile.TemporaryDirectory() as d:
        base, clu = session(d)
        spk = nio.open_spk_file(f"{base}.spk.{M}.1", NS, NC)
        t = fpt.new_tree(M, 1, NC, NS)
        x = fpt.fit_node(spk, np.flatnonzero(clu == 2), n_comp=3, rec_shift=2, data2use=20)
        x.update(id=0, parents=[], source="fiber-kit", session="s", action="ROOT", step=-1, cluster=-1, layer=0, status=0)
        al = dict(id=1, parents=[0], source="klusters", session="ab", action="RENUMBER_PARTIAL", step=2, cluster=9,
                  layer=1, status=1, nSpikes=x["nSpikes"], members=x["members"], nFit=0, tFirst=0, tLast=0,
                  maxShift=0, meanAbsShift=0.0)
        t["nodes"] = [x, al]
        p = os.path.join(d, "t.pct")
        fpt.write(p, t)
        back = fpt.read(p)
        same = all(np.array_equal(np.asarray(back["nodes"][k][f], np.float32).ravel(), np.asarray(n[f], np.float32).ravel())
                   if isinstance(n[f], np.ndarray) else back["nodes"][k][f] == n[f]
                   for k, n in enumerate(t["nodes"]) for f in n)
        check(same and back["method"] == M and (back["nChannels"], back["nSamples"]) == (NC, NS),
              "a written tree reads back, field for field")
        raw = rb(p)
        bad = os.path.join(d, "bad.pct")
        for what, data, needle in (("another magic", b"XCTR" + raw[4:], "not a PCA tree"),
                                   ("a newer version", raw[:4] + (2).to_bytes(4, "little") + raw[8:], "version 2"),
                                   ("a file cut short", raw[:-3], "cut short"),
                                   ("bytes after the last node", raw + b"\0", "bytes after")):
            wb(bad, data)
            err = raises(lambda: fpt.read(bad))
            check(needle in err, f"refused: {what}", err)
        orphan = dict(al, parents=[])
        check("no parent" in raises(lambda: fpt.write(bad, dict(t, nodes=[orphan]))), "refused: an alias with no parent")
        part = dict(x, evalStored=x["evalStored"][:2])
        check("no whole basis" in raises(lambda: fpt.write(bad, dict(t, nodes=[part]))), "refused: a basis that is not whole")

        print("members_hash:")
        r = np.array([3, 17, 40, 41, 900])
        h = fpt.members_hash(r)
        check(h == fpt.members_hash(r[::-1]) == fpt.members_hash([41, 3, 900, 17, 40]), "the same in any order")
        check(len({h, fpt.members_hash(list(r) + [5]), fpt.members_hash([3, 17, 40, 42, 900])}) == 3,
              "another for one row more or another row")

        print("record_stage, step 1 (base -> s1): merge B, split A, rename C:")
        a2 = np.flatnonzero(clu == 2)
        s1 = clu.copy()
        s1[clu == 4] = 3
        s1[a2[1::2]] = 6
        s1[clu == 5] = 7
        nio.write_clu_file(f"{base}.clu.{M}.1.s1", s1)
        logs = []
        out = fpt.record_stage(base, 1, NC, method=M, in_tag="", out_tag="s1", action="fiber-merge", step=1, log=logs.append)
        check(out == f"{base}.pct.{M}.1.s1" and os.path.exists(out), "s1's tree is written beside its .clu", logs)
        T = fpt.read(out)
        N = T["nodes"]
        print("      " + ", ".join(f"{n['id']}:{n['action']}/{n['cluster']}<-{n['parents']}" for n in N))
        by = {(n["action"], n["cluster"]): n for n in N}
        root = by.get(("ROOT", -1))
        check(root is not None and root["nSpikes"] == clu.size and root["maxShift"] == 0 and root["meanAbsShift"] == 0
              and not root["parents"], "a ROOT: every spike, not aligned")
        opens = {c: by.get(("OPEN", c)) for c in (2, 3, 4)}
        check(all(o is not None and o["parents"] == [root["id"]] and o["members"] == fpt.members_hash(np.flatnonzero(clu == c))
                  and o["session"] == "" for c, o in opens.items()),
              "an OPEN node for 2, 3 and 4 from ROOT, their members the base clusters'")
        mb = by.get(("fiber-merge", 3))
        merged = np.flatnonzero(s1 == 3)
        check(mb is not None and mb["parents"] == [opens[3]["id"], opens[4]["id"]] and mb["members"] == fpt.members_hash(merged)
              and mb["session"] == "s1" and mb["step"] == 1 and mb["source"] == "fiber-kit",
              "the merged B's node: from both B nodes, the bigger share first", mb and mb["parents"])
        halves = [by.get(("fiber-merge", c)) for c in (2, 6)]
        check(all(h is not None and h["parents"] == [opens[2]["id"]] for h in halves), "each half of A: from A's node")
        check(("OPEN", 5) not in by and ("fiber-merge", 7) not in by and not [n for n in N if n["cluster"] == 0]
              and len(N) == 1 + 3 + 3, "NEGATIVE CONTROL: the renamed C and the noise bin make no node",
              [(n["action"], n["cluster"]) for n in N])
        if mb is not None:
            top = int(np.argmax([float(np.ptp(m)) for m in mb["means"]]))
            ratio = float(mb["evalAligned"][top][0] / mb["evalStored"][top][0])
            check(mb["maxShift"] == 4 and 0.5 < mb["meanAbsShift"] < 2.0 and ratio < 0.8,
                  f"the merged node is aligned: mean shift {mb['meanAbsShift']:.2f}, largest eigenvalue {ratio:.2f} of the stored one")
            check((mb["tFirst"], mb["tLast"]) == (int(merged[0]) * 100 + 1000, int(merged[-1]) * 100 + 1000),
                  "its time span is the .res's")

        print("record_stage, step 2 (s1 -> s2): join A's halves, half of C into B:")
        before = rb(out)
        s2 = s1.copy()
        s2[s1 == 6] = 2
        c7 = np.flatnonzero(s1 == 7)
        s2[c7[::2]] = 3
        nio.write_clu_file(f"{base}.clu.{M}.1.s2", s2)
        out2 = fpt.record_stage(base, 1, NC, method=M, in_tag="s1", out_tag="s2", action="fiber-polish", step=2, log=logs.append)
        T2 = fpt.read(out2)
        new = [n for n in T2["nodes"] if n["id"] not in {m["id"] for m in N}]
        print("      new: " + ", ".join(f"{n['id']}:{n['action']}/{n['cluster']}<-{n['parents']}" for n in new))
        check(rb(out) == before and [n["id"] for n in T2["nodes"][:len(N)]] == [n["id"] for n in N],
              "s1's nodes are carried on, and s1's file is left as it was")
        o7 = [n for n in new if n["action"] == "OPEN"]
        g = {n["cluster"]: n for n in new if n["action"] == "fiber-polish"}
        check(len(o7) == 1 and o7[0]["cluster"] == 7 and o7[0]["session"] == "s1" and sorted(g) == [3, 7]
              and g[3]["parents"] == [mb["id"], o7[0]["id"]] and g[7]["parents"] == [o7[0]["id"]] and len(new) == 3,
              "the grown B comes from the merged node (from s1's tree) and an OPEN node of the renamed C; "
              "what is left of C from that OPEN node", [(n["action"], n["cluster"], n["parents"]) for n in new])
        check(not [n for n in new if n["cluster"] == 2],
              "NEGATIVE CONTROL: A joined again has the members of its OPEN node, and makes none")

        print("NEGATIVE CONTROLS:")
        n_files = sorted(os.listdir(d))
        check(fpt.record_stage(base, 1, NC, method=M, in_tag="s1", out_tag="s1", action="fiber-cpos", log=logs.append) is None
              and "same stage" in logs[-1], "in == out: nothing recorded")
        nio.write_clu_file(f"{base}.clu.{M}.1.s3", s2[:-5])
        check(fpt.record_stage(base, 1, NC, method=M, in_tag="s2", out_tag="s3", action="x", log=logs.append) is None
              and "nothing recorded" in logs[-1] and not os.path.exists(f"{base}.pct.{M}.1.s3"),
              "two .clu of different spike counts: nothing written", logs[-1])
        nio.write_clu_file(f"{base}.clu.{M}.1.s4", s1)
        wb(f"{base}.pct.{M}.1.s4", b"not a tree")
        check(fpt.record_stage(base, 1, NC, method=M, in_tag="s2", out_tag="s4", action="x", log=logs.append) is None
              and rb(f"{base}.pct.{M}.1.s4") == b"not a tree", "an out .pct that cannot be read is left as it is")
        other = dict(fpt.read(out2), method="standard")
        fpt.write(out2, other)
        os.remove(f"{base}.pct.{M}.1.s4")
        fpt.record_stage(base, 1, NC, method=M, in_tag="s2", out_tag="s4", action="x", log=logs.append)
        t4 = fpt.read(f"{base}.pct.{M}.1.s4")
        check(t4["method"] == M and len(t4["nodes"]) < len(other["nodes"]) and "another space" in " ".join(logs[-3:]),
              "an in .pct of another space: a new tree is started", logs[-3:])
        check(set(os.listdir(d)) - set(n_files) == {"s.clu.raw.1.s3", "s.clu.raw.1.s4", "s.pct.raw.1.s4"},
              "nothing else written")

        print("the command line:")
        with open(f"{base}.yaml", "w") as f:
            f.write("acquisitionSystem: {nChannels: 4, samplingRate: 20000, nBits: 16}\n"
                    "spikeDetection:\n  channelGroups:\n"
                    "    - channels: [0,1,2,3]\n      nSamples: 24\n      peakSampleIndex: 10\n      nFeatures: 3\n")
        s5 = s2.copy()
        s5[np.flatnonzero(s2 == 3)[::4]] = 8
        nio.write_clu_file(f"{base}.clu.{M}.1.s5", s5)
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["PYTHONPATH"] = os.path.join(ROOT, "src")
        r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_pcatree", "record", base, "1", "--method", M, "--in", "s2",
                            "--out", "s5", "--action", "fiber-split", "--step", "5"], capture_output=True, text=True, env=env)
        t5 = fpt.read(f"{base}.pct.{M}.1.s5") if os.path.exists(f"{base}.pct.{M}.1.s5") else {"nodes": []}
        mine = [n for n in t5["nodes"] if n["action"] == "fiber-split"]
        check(r.returncode == 0 and sorted(n["cluster"] for n in mine) == [3, 8] and all(n["step"] == 5 for n in mine),
              "fiber-pcatree record: the session's channel count from its yaml, a node for each half of B",
              (r.stderr or r.stdout)[-400:])
        r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_pcatree", "show", f"{base}.pct.{M}.1.s5"],
                           capture_output=True, text=True, env=env)
        check(r.returncode == 0 and r.stdout.count("\n") == len(t5["nodes"]) + 1 and "fiber-split" in r.stdout,
              "fiber-pcatree show: a line per node", r.stdout[-300:])
    runner()
    print("PASSED" if not fails else f"FAILED ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
