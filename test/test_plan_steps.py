#!/usr/bin/env python3
# test_plan_steps.py -- unique plan step names (plan_steps), `fk list` / `fk run`, and
# fiber-pipeline's step selection (--step / --from / --to / positional step names).
#
#   * ids: <stage>-<k>, the k-th run of a stage in plan order (a plan below: fiber-realign-1..2);
#   * explicit `name:` aliases; malformed, duplicate, numeric names and a name that is another
#     step's id are refused (plan_steps and fiber-plan-lint);
#   * selectors: id, name, position, a stage that runs once, ranges A..B (open ends), comma lists;
#     a stage that runs several times is refused with the ids to choose from;
#   * fiber-pipeline --dry-run runs exactly the selected steps with their plan tags/params, keeps the
#     plan's units bookkeeping for a fiber-link selected alone, accepts step names as positionals,
#     refuses step names when there is no plan; a bare stage name keeps its stand-alone meaning;
#   * `fk run --dry-run` forwards to the same run; fiber-plan-edit's model round-trips `name:`;
#   * the shipped plans (fiber-kit.yaml, fiber-kit-exp.yaml, --emit-plan) name every step.
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fiber_kit import plan_steps as ps   # noqa: E402

EXP = os.path.join(ROOT, "src", "fiber_kit", "fiber-kit-exp.yaml")
PIPE = os.path.join(ROOT, "scripts", "fiber-pipeline")
fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += not ok


def raises(fn, needle=""):
    try:
        fn()
    except ps.PlanError as e:
        return needle in str(e)
    return False


def write(d, name, text):
    p = os.path.join(d, name)
    with open(p, "w") as fh:
        fh.write(text)
    return p


def env():
    e = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
    e["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src"), e.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    e["FK_LOG"] = "plain"          # the "== [plan n/N] id (name) ==" headers parsed below (test_fklog checks the look)
    return e


def pipe(cwd, *args, cfg=None):
    e = env()
    e["FK_CONFIG"] = cfg or os.path.join(cwd, "none.yaml")
    r = subprocess.run(["bash", PIPE] + list(args) + ["--dry-run"], cwd=cwd, capture_output=True,
                       text=True, env=e, timeout=300)
    return r.returncode, r.stdout + r.stderr


def headers(out):
    return [ln.split("] ", 1)[1].split(" ==")[0] for ln in out.splitlines() if ln.startswith("== [plan ")]


PLAN = """pipeline:
  - {stage: fiber-session,    out: s}
  - {stage: fiber-realign,    in: s}
  - {stage: fiber-intrachunk, in: s, out: chunkA}
  - {stage: fiber-realign,    in: chunkA, name: realign-after-chunk}
  - {stage: fiber-link,       in: s, out: linked}
  - {stage: fiber-consensus,  in: linked, out: cons, params: {quarantine-only: 1}}
"""


def main():
    print("ids and names:")
    steps = ps.load_steps(EXP)
    ids = [s["id"] for s in steps]
    check(ids == ["fiber-flag-artifacts-1", "fiber-flag-collisions-1", "fiber-session-1", "fiber-polish-1",
                   "fiber-clean-1", "fiber-xcorr-merge-1", "fiber-unmix-1",
                   "fiber-polish-pca-1", "fiber-clean-2", "fiber-xcorr-merge-2", "fiber-unmix-2"],
          "fiber-kit-exp.yaml: <stage>-<k> ids of the collision plan (" + ", ".join(ids[:3]) + ", ...)")
    check(len(set(ids)) == len(ids), "every id unique")
    dsteps = ps.load_steps(os.path.join(ROOT, "src", "fiber_kit", "fiber-kit.yaml"))
    dflt = [s["name"] for s in dsteps]
    check(dflt == ["flag", "flag-collisions", "session", "polish", "recluster", "merge-rc",
                   "polish-pca", "clean-pca", "merge-pca", "unmix-pca"],
          "fiber-kit.yaml: session, polish, then recluster and an xcorr merge (0.87.4: no clean, no first merge, "
          "no unmix), the polish-pca branch (0.79.1) last")
    tail = dsteps[4:6]
    check([(s["stage"], s["in"], s["out"]) for s in tail] == [("fiber-recluster", "fc_polish", "fc_rc"),
                                                            ("fiber-xcorr-merge", "fc_rc", "fc_rc_xcm")],
          "fiber-kit.yaml: recluster reads the polish output (fc_polish), merge-rc reads its output")
    check(tail[0]["params"].get("kk-max-iter") == 80 and tail[0]["params"].get("kk-chunk-min") == "classic",
          f"fiber-kit.yaml: recluster runs KiloKlustaKwik's classic pass with -MaxIter 80 ({tail[0]['params']})")
    for f, rname, rid in (("fiber-kit.yaml", "merge-rc", "fiber-xcorr-merge-1"),
                          ("fiber-kit-exp.yaml", "unmix", "fiber-unmix-1")):
        sh = ps.load_steps(os.path.join(ROOT, "src", "fiber_kit", f))
        nm = [s["name"] for s in sh]
        rc_ = ps.resolve(sh, [rname])
        check(all(nm) and len(set(nm)) == len(nm) and len(rc_) == 1 and sh[rc_[0]]["id"] == rid,
              f"{f}: every shipped step named, uniquely ({', '.join(nm[:3])}, ...); {rname} is {rid}")
    with tempfile.TemporaryDirectory() as d:
        em = subprocess.run(["bash", PIPE, "--emit-plan"], capture_output=True, text=True, env=env())
        sh = ps.load_steps(write(d, "emit.yaml", em.stdout))
        check(em.returncode == 0 and [s["name"] for s in sh][:3] == ["session", "refine", "cpos"],
              "--emit-plan template parses, with step names")
    with tempfile.TemporaryDirectory() as d:
        p = write(d, "p.yaml", PLAN)
        st = ps.load_steps(p)
        check(st[3]["id"] == "fiber-realign-2" and st[3]["name"] == "realign-after-chunk", "explicit name kept beside the id")
        for bad, needle in (("1fiber", None), ("a b", "letters"), ("7", "number"),
                            ("fiber-realign-1", "id"), ("realign-after-chunk", "already")):
            txt = PLAN.replace("  - {stage: fiber-session,    out: s}",
                               "  - {stage: fiber-session,    out: s, name: '%s'}" % bad)
            q = write(d, "bad.yaml", txt)
            if needle is None:
                check(ps.load_steps(q)[0]["name"] == bad, f"name {bad!r} accepted")
            else:
                check(raises(lambda q=q: ps.load_steps(q), needle), f"name {bad!r} refused ({needle})")

        print("selectors:")
        r = lambda *s: ps.resolve(st, list(s))              # noqa: E731
        check(r("fiber-realign-2") == [3] and r("realign-after-chunk") == [3], "by id and by name")
        check(r("3") == [2] and r("fiber-link") == [4], "by position; a stage that runs once by its bare name")
        check(raises(lambda: r("fiber-realign"), "fiber-realign-1, fiber-realign-2"),
              "a stage that runs twice is refused, naming its ids")
        check(r("fiber-realign-1..fiber-link-1") == [1, 2, 3, 4] and r("..2") == [0, 1] and r("5..") == [4, 5],
              "ranges, open at either end")
        check(r("fiber-link-1,1", "1") == [0, 4], "comma lists, de-duplicated, in plan order")
        check(raises(lambda: r("fiber-link-1..2"), "backwards") and raises(lambda: r("9"), "does not exist")
              and raises(lambda: r("nope"), "fk list"), "backwards range, missing position, unknown name refused")

        print("fk list / fk run:")
        o = subprocess.run([sys.executable, "-m", "fiber_kit.plan_steps"], capture_output=True, text=True,
                           env=env())
        check(o.returncode == 2, "python -m plan_steps without 'rows' prints usage")
        lst = subprocess.run([sys.executable, "-c", "import sys; from fiber_kit.plan_steps import main; "
                              "sys.exit(main(sys.argv[1:]))", "list", "--plan", p], capture_output=True,
                             text=True, env=env())
        check(lst.returncode == 0 and "fiber-realign-2" in lst.stdout and "realign-after-chunk" in lst.stdout
              and "--quarantine-only 1" in lst.stdout, "fk list shows ids, names and flags")
        nm = subprocess.run([sys.executable, "-c", "import sys; from fiber_kit.plan_steps import main; "
                             "sys.exit(main(sys.argv[1:]))", "list", "--plan", p, "--names"],
                            capture_output=True, text=True, env=env())
        check(nm.stdout.split() == ["fiber-session-1", "fiber-realign-1", "fiber-intrachunk-1",
                                    "realign-after-chunk", "fiber-link-1", "fiber-consensus-1"],
              "fk list --names: one name per step (its own name when it has one)")
        e2 = env(); e2["FK_CONFIG"] = os.path.join(d, "none.yaml")
        noplan = subprocess.run([sys.executable, "-c", "import sys; from fiber_kit.plan_steps import main; "
                                 "sys.exit(main(sys.argv[1:]))", "list"], capture_output=True, text=True,
                                env=e2, cwd=d)
        check(noplan.returncode == 2 and "no plan" in noplan.stderr, "fk list without a plan says so")

        print("fiber-pipeline:")
        sess = os.path.join(d, "mysess"); os.mkdir(sess)
        rc, out = pipe(sess, "5", "--plan", p, "--step", "realign-after-chunk")
        check(rc == 0 and headers(out) == ["fiber-realign-2 (realign-after-chunk)"]
              and "mysess.clu.stderiv.5.chunkA" in out, "--step <name>: that step only, with its plan 'in'")
        rc, out = pipe(sess, "5", "--plan", p, "fiber-link-1")
        check(rc == 0 and headers(out) == ["fiber-link-1"] and "mysess.clu.stderiv.5.chunkA.units.npz" in out,
              "positional step; a lone fiber-link still reads the units its plan intrachunk emitted")
        rc, out = pipe(sess, "5", "--plan", p, "--from", "fiber-realign-2", "--to", "fiber-link-1")
        check(rc == 0 and headers(out) == ["fiber-realign-2 (realign-after-chunk)", "fiber-link-1"],
              "--from / --to: the span")
        rc, out = pipe(sess, "5", "--plan", p, "--step", "fiber-consensus-1")
        check(rc == 0 and "--quarantine-only 1" in out, "the step's params are passed")
        rc, out = pipe(sess, "5", "--plan", p)
        check(rc == 0 and len(headers(out)) == 6, "no selector: the whole plan")
        rc, out = pipe(sess, "5", "--plan", p, "--step", "fiber-realign")
        check(rc != 0 and "fiber-realign-1, fiber-realign-2" in out, "ambiguous bare stage refused")
        rc, out = pipe(sess, "5", "fiber-realign-2")
        check(rc == 2 and "no plan" in out, "a step name without any plan is refused")
        rc, out = pipe(sess, "5", "fiber-realign-2", cfg=p)
        check(rc == 0 and headers(out) == ["fiber-realign-2 (realign-after-chunk)"],
              "positional step from the plan embedded in $FK_CONFIG")
        rc, out = pipe(sess, "5", "fiber-realign", cfg=p)
        check(rc == 0 and not headers(out) and "== fiber-realign" in out,
              "a bare stage name still runs that stage stand-alone (not a plan step)")
        e3 = env(); e3["FK_CONFIG"] = p; e3["PATH"] = os.path.join(ROOT, "scripts") + os.pathsep + e3["PATH"]
        fr = subprocess.run([sys.executable, "-c", "import sys; from fiber_kit.plan_steps import main; "
                             "sys.exit(main(sys.argv[1:]))", "run", "5", "fiber-intrachunk-1", "--dry-run"],
                            capture_output=True, text=True, env=e3, cwd=sess)
        check(fr.returncode == 0 and headers(fr.stdout) == ["fiber-intrachunk-1"], "fk run --dry-run forwards to fiber-pipeline")
        fkrun = lambda *x, cfg=p: subprocess.run(                      # noqa: E731
            [sys.executable, "-c", "import sys; from fiber_kit.plan_steps import main; sys.exit(main(sys.argv[1:]))",
             "run", *x, "--dry-run"], capture_output=True, text=True, cwd=sess,
            env=dict(e3, FK_CONFIG=cfg))
        fr = fkrun("5")
        check(fr.returncode == 0 and len(headers(fr.stdout)) == 6, "fk run 5: the whole plan")
        fr = fkrun("5", "--from", "fiber-realign-2", "--to", "fiber-link-1")
        check(fr.returncode == 0 and headers(fr.stdout) == ["fiber-realign-2 (realign-after-chunk)", "fiber-link-1"],
              "fk run 5 --from / --to: the span")
        fr = fkrun("5", cfg=os.path.join(d, "none.yaml"))
        check(fr.returncode == 0 and not headers(fr.stdout) and "== fiber-session" in fr.stdout,
              "fk run 5 without a plan: the canonical stages, as fiber-pipeline 5")
        fr = fkrun("5", "fiber-realign-2", cfg=os.path.join(d, "none.yaml"))
        check(fr.returncode == 2 and "no plan" in fr.stderr, "fk run 5 <step> without a plan is refused")

        print("fiber-pipeline preflight (a step's in: must exist before step 1 runs):")
        order = write(d, "order.yaml", "pipeline:\n"
                      "  - {stage: fiber-session,       name: session,  out: fs}\n"
                      "  - {stage: fiber-backbone-link, name: backbone, in: xcm, out: final}\n"
                      "  - {stage: fiber-xcorr-merge,   name: merge,    in: fs, out: xcm}\n")

        def real(*args):
            e = env()
            e["FK_CONFIG"] = os.path.join(d, "none.yaml")
            r = subprocess.run(["bash", PIPE, "5", *args], cwd=sess, capture_output=True, text=True, env=e,
                               timeout=300)
            return r.returncode, r.stdout + r.stderr
        rc, out = real("--plan", order)
        check(rc == 2 and "step 2 (fiber-backbone-link-1, backbone) reads in: xcm" in out
              and "step 3 (fiber-xcorr-merge-1, merge) writes it, but runs AFTER this one" in out
              and not headers(out),
              "a step whose input is written by a LATER step: the plan stops before step 1, naming both steps")
        rc, out = pipe(sess, "5", "--plan", order)
        check(rc == 0 and "a real run would stop here" in out and len(headers(out)) == 3,
              "... a dry run only warns and shows every step")
        fixed = write(d, "fixed.yaml", "pipeline:\n"
                      "  - {stage: fiber-session,       name: session,  out: fs}\n"
                      "  - {stage: fiber-xcorr-merge,   name: merge,    in: fs, out: xcm}\n"
                      "  - {stage: fiber-backbone-link, name: backbone, in: xcm, out: final}\n")
        rc, out = pipe(sess, "5", "--plan", fixed)
        check(rc == 0 and "no earlier step writes" not in out, "the same steps in order pass the preflight")
        rc, out = real("--plan", fixed, "--step", "backbone")
        check(rc == 2 and "step 2 (fiber-xcorr-merge-1, merge) writes it, but is not selected" in out,
              "only the reading step selected, its input not on disk: stops, naming the unselected writer")
        open(os.path.join(sess, "mysess.clu.stderiv_C5.5.xcm"), "wb").close()
        rc, out = pipe(sess, "5", "--plan", fixed, "--step", "backbone")
        check(rc == 0 and "no earlier step writes" not in out,
              "... and passes once a .clu with that tag is on disk (any variant)")
        drift = write(d, "drift.yaml", "pipeline:\n"
                      "  - {stage: fiber-session,       name: session,  out: fs}\n"
                      "  - {stage: fiber-backbone-link, name: backbone, in: fs, out: final, drift: xm}\n")
        rc, out = real("--plan", drift)
        check(rc == 2 and "reads drift: xm" in out and "no step of the plan writes it" in out and not headers(out),
              "a drift: no step writes and not on disk stops the plan too (backbone would only print "
              "'--drift ignored' and link without it)")

        print("fiber-plan-edit model / fiber-plan-lint:")
        try:
            from fiber_kit import fiber_pipeline_editor as ed
        except Exception as e:                                       # noqa: BLE001 - editor deps absent
            print(f"  skip: editor module not importable ({e})")
        else:
            steps2 = ed.load_plan(p)
            check(steps2[3].name == "realign-after-chunk", "load_plan reads name")
            check("name: realign-after-chunk" in ed.dump_plan(steps2, ordered=False), "dump_plan writes it back")
            steps2[0].name = "realign-after-chunk"
            errs, _ = ed.lint(steps2)
            check(any("already" in x for x in errs), "lint: a duplicate name is an error")

    print("--prefix:")
    import tempfile as _tf
    with _tf.TemporaryDirectory() as d:
        pf = os.path.join(d, "p.yaml")
        with open(pf, "w") as fh:
            fh.write("pipeline:\n"
                     "  - {stage: fiber-session, name: s, out: a}\n"
                     "  - {stage: fiber-xcorr-merge, name: m, in: a, out: b}\n"
                     "  - {stage: fiber-recluster, name: r, in: curated, out: c, spk: standard}\n"
                     "  - {stage: fiber-link, name: l, in: b, units: a, out: d}\n")
        st = ps.apply_prefix(ps.load_steps(pf), "t1_")
        check([(x["in"], x["out"]) for x in st] == [("", "t1_a"), ("t1_a", "t1_b"), ("curated", "t1_c"),
                                                    ("t1_b", "t1_d")] and st[3]["units"] == "t1_a"
              and st[2]["spk"] == "standard",
              "every out: and every in:/units: the plan writes take the prefix; an outside tag and spk: keep theirs")
        os.environ["FK_PREFIX"] = "t1_"
        try:
            rows = [r.split("\x1f") for r in ps.runner_rows(pf).split("\n")]
        finally:
            del os.environ["FK_PREFIX"]
        check([(r[4], r[5]) for r in rows] == [("", "t1_a"), ("t1_a", "t1_b"), ("curated", "t1_c"), ("t1_b", "t1_d")],
              "fiber-pipeline's plan rows carry the prefixed tags ($FK_PREFIX)")
        check([(r[4], r[5]) for r in (x.split("\x1f") for x in ps.runner_rows(pf).split("\n"))]
              == [("", "a"), ("a", "b"), ("curated", "c"), ("b", "d")], "without a prefix the tags are unchanged")
        with open(pf, "w") as fh:
            fh.write("pipeline:\n"
                     "  - {stage: fiber-cluster, out: fc_cluster}\n"
                     "  - {stage: fiber-overlap-merge, in: fc_cluster, out: j, params: {overlap_from: fc_cluster}}\n"
                     "  - {stage: fiber-overlap-merge, in: j, out: j2, args: [--overlap-from, fc_cluster]}\n"
                     "  - {stage: fiber-overlap-merge, in: j2, out: j3, args: [--overlap-from=elsewhere]}\n"
                     "  - {stage: fiber-overlap-merge, in: j3, out: j4, args: [--overlap-from=j]}\n")
        st = ps.apply_prefix(ps.load_steps(pf), "t1_")
        check([ps.step_args(x) for x in st] == [[], ["--overlap-from", "t1_fc_cluster"], ["--overlap-from", "t1_fc_cluster"],
                                                ["--overlap-from=elsewhere"], ["--overlap-from=t1_j"]],
              "a stage named in a step's own flags takes the prefix; NEGATIVE CONTROL: one no step writes keeps its name")
        kn = lambda env, p="t1_": ps.prefixed_knobs(pf, p, env)                      # noqa: E731
        check(kn({"FK_OVERLAP_FROM": "fc_cluster", "FK_AUTOSORT_DRIFT": "j"})
              == {"FK_OVERLAP_FROM": "t1_fc_cluster", "FK_AUTOSORT_DRIFT": "t1_j"} and kn({}) == {"FK_OVERLAP_FROM": "t1_fc_cluster"},
              "the settings that name a stage of the plan take the prefix, the built-in default too")
        check(kn({"FK_OVERLAP_FROM": "/x/rec.npz", "FK_AUTOSORT_DRIFT": "curated"}) == {}
              and kn({"FK_OVERLAP_FROM": "t1_fc_cluster", "FK_AUTOSORT_DRIFT": ""}) == {} and kn({"FK_AUTOSORT_DRIFT": "j"}, "") == {},
              "NEGATIVE CONTROLS: a path, an outside stage, a name that has the prefix, and a run without one stay as they are")
        try:
            ps.check_prefix("bad/prefix"); ok = False
        except ps.PlanError:
            ok = True
        check(ok, "a prefix that cannot be part of a file name is refused")
    print(f"\ntest_plan_steps: {'FAIL' if fails else 'PASS'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
