#!/usr/bin/env python3
"""Generate src/fiber_kit/fiber-kit-best.yaml -- the tuned profile -- from fiber-kit-exp.yaml.

fiber-kit-best.yaml is fiber-kit-exp.yaml with the fiber-tune exp-search winner applied (g6 0316,
2026-11-07: see the WINNER table below and docs/bench.md) and its knobs REORDERED BY RELEVANCE instead of
by plan position:

  [T1] TUNED     the knobs the search moved, at their tuned values (the exp value noted beside each)
  [T2] SEARCHED  the knobs the search tried that changed nothing at the winner (kept at the exp value)
  [T3] RUN       what is set per session or per machine: chunks, variant, resume, chunking, realign modes
  then the stages the plan RUNS, in plan order, each section's knobs in their exp order
  then the stages the plan does not run (kept for direct CLI runs and other plans)

The knob lines and their comments are copied verbatim from fiber-kit-exp.yaml (every knob exactly once),
so the two files document the same knobs; only the plan, the T1 values and the order differ.  Edit
fiber-kit-exp.yaml, then run this tool; run_all.py checks fiber-kit-best.yaml is current (--check).

    python3 tools/gen_best_profile.py           # rewrite fiber-kit-best.yaml and fiber-kit-klusters.yaml
    python3 tools/gen_best_profile.py --check   # exit 1 when either is stale

fiber-kit-klusters.yaml is the best profile made session-agnostic for Klusters' recluster sub-sessions
(KLUSTERS_OVERRIDES, KLUSTERS_DROP_STEPS below); `fk install klusters-plugin` installs it next to the
plugin descriptor folder and the descriptor passes it at run time.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
EXP = os.path.join(ROOT, "src", "fiber_kit", "fiber-kit-exp.yaml")
OUT = os.path.join(ROOT, "src", "fiber_kit", "fiber-kit-best.yaml")
OUT_KLUSTERS = os.path.join(ROOT, "src", "fiber_kit", "fiber-kit-klusters.yaml")

# ── the KLUSTERS profile: best, made session-agnostic for a recluster SUB-SESSION ──
# Klusters' Recluster with fiber-kit runs a plan on the selected clusters' spikes, exported as a
# session of their own, in ANY session folder.  So nothing in the profile may name a session: the
# three RUN knobs that do are neutralised, and the QC-report step that writes files nobody reads in a
# recluster is dropped.  Installed next to the plugin descriptor folder by `fk install klusters-plugin` and
# passed at run time (`--config`), so it is the one place to tune what Klusters runs.
KLUSTERS_OVERRIDES = {
    "FK_CHUNKS":              ('""', "every chunk of the sub-session: a selection is reclustered whole"),
    "FK_SESSION_SKIP_EXTANT": ("0",  "never resume: the sub-session is fresh every run"),
    "FK_REALIGN_VARIANT":     ('""', "no fixed variant: the plugin's `method` (the open clustering's) decides"),
}
KLUSTERS_DROP_STEPS = ("rdr",)      # QC table only (no rdr step in the collision plan: kept for a plan that has one)
# Steps of the exp plan the generated profiles carry commented out (an exp-only branch).  The collision
# plan (0.72.0) has none: both profiles run exp's plan as it is.
BRANCH_DROP_STEPS = ()
# Since 0.72.0 the profiles run the COLLISION plan (fiber-kit-exp.yaml's), which the winner below was
# NOT tuned on.  The plan it was tuned and confirmed on -- exp's main line up to 0.71.24 with the
# plan-level part of the winner applied -- is kept, commented, in place of exp's copy of that main line.
OLD_MAIN_LINE = "  # the plan up to 0.71.24 (consensus clean, per-chunk P(same), anchor-link, xcorr-merge, P(same), realigns, rdr; and two branches):"
TUNED_PLAN = [
    "  # the plan this profile's knobs were tuned and confirmed on (up to 0.71.24; the exp main line with the",
    "  # winner's plan part: no psame-chunk, psame at theta 0.9 / chunk-aware 1, the two exp branches out):",
    "  # - {stage: fiber-flag-artifacts, name: flag}",
    "  # - {stage: fiber-session,        name: session,         out: fiber_session}",
    "  # - {stage: fiber-realign,        name: realign-1,       in: fiber_session}",
    "  # - {stage: fiber-consensus,      name: clean,           in: fiber_session, out: fs_clean, params: {quarantine-only: 1}}",
    "  # - {stage: fiber-realign,        name: realign-2,       in: fs_clean}",
    "  # - {stage: fiber-cpos,           name: cpos-clean,      in: fs_clean, out: fs_clean, spk: standard}",
    "  # - {stage: fiber-anchor-link,    name: link,            in: fs_clean, out: exp_linked, params: {frag-layer: units}}",
    "  # - {stage: fiber-realign,        name: realign-3,       in: exp_linked}",
    "  # - {stage: fiber-xcorr-merge,    name: merge,           in: exp_linked, out: exp_xcm}",
    "  # - {stage: fiber-psame-merge,    name: psame,           in: exp_xcm, out: exp_psame, params: {theta: 0.9, chunk-aware: 1}}",
    "  # - {stage: fiber-realign,        name: realign-final,   in: exp_psame}",
    "  # - {stage: fiber-rdr,            name: rdr,             in: exp_psame}",
]
# exp values the profiles do NOT inherit: the winner was confirmed with these, and the exp file moved
# them for the fiber-polish route (finer splitting that only pays with a merge after it).
HELD = {
    "FK_SESSION_RKK_REALIGN_ITERS": ("2", "the confirmed profile's value; exp runs 5 for the fiber-polish route"),
    "FK_SESSION_RKK_REALIGN_MAXLAG": ("6", "the confirmed profile's value (the former literal); exp runs 12"),
    "FK_SESSION_RKK_DIMS": ("6", "the confirmed profile's value (the former default); exp runs 9"),
}

# ── the winner, in two rounds (g6 0316; objective all_acc - 0.005*merges) ──
#   round 1  exp-search,    2026-11-07, chunks 2-3, 109 trials, NOT confirmed at full scale
#   round 2  hybrid-search, 2026-11-15, chunks 2-7,  36 trials, CONFIRMED with --chunks all: the search
#            ranked winner > PASSES 1 > +RKK_MIN 20 > plain at 0.3777/0.3757/0.3752/0.3500 and the
#            full-plan confirm reproduced that order exactly at 0.4253/0.4180/0.4068/0.3724.  Round 2
#            became measurable only once the search ran the realign it is judged on (0.67.21).
# knob -> (tuned value, exp value, what it did).  `@plan` and the psame step params live in the plan.
WINNER = {
    "FK_SESSION_CFIBER_Q":     ("0.85", "0.90", "looser within-fiber shape veto: acc 0.328 -> 0.343 with psame-chunk theta 0.7"),
    "FK_SESSION_INCL_ASSIGN":  ("1",    "0",    "spikes beyond the inclusion radius are ASSIGNED, not stripped"),
    "FK_SESSION_DIP_ALPHA":    ("0.03", "0.02", "the dip test bisects more readily"),
    "FK_CONSENSUS_THETA_CELL": ("5.0",  "7.0",  "a lower consensus cell threshold: more clusters are cells, fewer go to quarantine"),
    "FK_XCM_COS_THR":          ("0.94", "0.96", "the roll-shift-cosine merge accepts slightly less similar pairs"),
    # round 2 (hybrid-search, 2026-11-15)
    "FK_REALIGN_MIN_SCORE":    ("0.70", "0.10", "Klusters' factory gate: a spike scoring below it against its own "
                                               "cluster's template is LEFT WHERE IT IS instead of rolled onto that "
                                               "template, so an upstream mis-assignment stops being written into the "
                                               "windows and the .res -- the round's largest single move, +0.028"),
    "FK_SESSION_FEAT_HYBRID":  ("1",    "0",    "hybrid fine-split features (raw block appended to the stderiv block): "
                                               "pyramidal accuracy 0.396 -> 0.449 against the plain space at the same "
                                               "gate and Block N"),
    "FK_SESSION_HYBRID_SCALE": ("2.0",  "1.0",  "raw block weight once both blocks are on equal total variance"),
    "FK_SESSION_HYBRID_PCS":   ("3",    "2",    "standard-basis components per channel in the raw block"),
    "FK_SESSION_NEIGH_COS":    ("0.6",  "0.7",  "wider Block N neighbourhoods: +0.010"),
    "FK_SESSION_NEIGH_PASSES": ("2",    "0",    "Block N on, two passes: pyramidal-pyramidal merges 5 -> 2 and "
                                               "frag80 4.43 -> 3.60 against one pass, at equal pyramidal accuracy"),
}
PLAN_WINNER = {   # step params of the plan (fiber-tune `<step>:<param>` knobs)
    "psame:theta": ("0.9", "the final P(same) merge threshold; the largest single gain: acc 0.343 -> 0.375"),
    "psame:chunk-aware": ("1", "chunk-aware history-conditioned cell models"),
    "@plan": ("no-psame-chunk", "the per-chunk P(same) merge before the linker is DROPPED (acc 0.375 -> 0.409 "
                                "once psame:theta was 0.9; the two P(same) merges interact)"),
}
# tried by the search, inert at the winner (kept at the exp value)
SEARCHED_INERT = ["FK_SESSION_INCLUSION_K", "FK_SESSION_DECONV_ASSIGN", "FK_ALINK_AMP_THR", "FK_ALINK_MAX_GAP"]
# what a user sets per session / machine, in the order worth reading
RUN_CONTROL = ["FK_CHUNKS", "FK_REALIGN_VARIANT", "FK_SESSION_SKIP_EXTANT", "FK_SESSION_CHUNK_MIN",
               "FK_SESSION_OVERLAP_MIN", "FK_SESSION_REALIGN", "FK_REALIGN_FINAL_MODE", "FK_REALIGN_AFTER_MODE",
               "FK_REALIGN_AFTER", "FK_SESSION_WHITEN_SOURCE", "FK_REFINE_CHUNK_JOBS"]
# the plan's stages, in plan order, as (section id, subsection name or None)
# (the collision plan: fiber-flag-collisions, fiber-clean and fiber-unmix read no FK_* knob)
IN_PLAN = [("B", "fiber-flag-artifacts"), ("1", None), ("6", None), ("2", None), ("H", None),
           ("B", "fiber-xcorr-merge")]
NOT_IN_PLAN = [("C", None), ("3", None), ("5", None), ("F", None), ("E", None), ("4", None), ("A", None),
               ("B", "fiber-refine"), ("B", "fiber-peel"), ("B", "fiber-backbone-link"), ("B", "fiber-stochastic"),
               ("D", None), ("G", None), ("I", None)]

BANNER_OPEN = re.compile(r"^# =+\s*$")
BANNER = re.compile(r"^#\s+\[([A-Z0-9])\]\s+(.*\S)\s*$")
SUB = re.compile(r"^#\s*-{3,}\s+(fiber-[a-z-]+|intrachunk|overlap-backbone)\b")
KNOB = re.compile(r"^([A-Z_][A-Z0-9_]*):(\s*)(\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^\s#]+)(\s*)(#.*)?$")
CONT = re.compile(r"^\s+#")


class Knob:
    def __init__(self, name, lines, preamble, section, sub, substage):
        self.name, self.lines, self.preamble, self.section = name, lines, preamble, section
        self.sub, self.substage = sub, substage        # the sub-rule line it sits under, and that rule's stage


def parse(path):
    """The exp file's header (up to and incl. the pipeline block), and its knobs with their section /
    subsection and the free comment paragraph that precedes each (section banners and subsection rules
    are kept as text keyed by (section, sub))."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    # the first section banner after `pipeline:` ends the header
    i_pipe = next(i for i, ln in enumerate(lines) if ln.startswith("pipeline:"))
    i_sec = next(i for i in range(i_pipe, len(lines)) if BANNER_OPEN.match(lines[i]) and BANNER.match(lines[i + 1]))
    header = lines[:i_pipe]
    plan = lines[i_pipe:i_sec]
    knobs, banners, subs = [], {}, {}
    section = sub = substage = None
    preamble = []
    i = i_sec
    while i < len(lines):
        ln = lines[i]
        if BANNER_OPEN.match(ln) and i + 1 < len(lines) and BANNER.match(lines[i + 1]):
            j = i + 1
            while j < len(lines) and not BANNER_OPEN.match(lines[j]):
                j += 1
            section, sub, substage = BANNER.match(lines[i + 1]).group(1), None, None
            banners[section] = lines[i:j + 1]
            preamble = []
            i = j + 1
            continue
        m = SUB.match(ln)
        if m:
            if m.group(1) in ("intrachunk", "overlap-backbone"):      # intrachunk's own sub-rules stay in [4]
                preamble.append(ln)
            else:
                sub, substage = ln, m.group(1)
                subs[(section, sub)] = [ln]
                preamble = []
            i += 1
            continue
        m = KNOB.match(ln)
        if m:
            block = [ln]
            j = i + 1
            while j < len(lines) and CONT.match(lines[j]):
                block.append(lines[j]); j += 1
            knobs.append(Knob(m.group(1), block, preamble, section, sub, substage))
            preamble = []
            i = j
            continue
        if ln.startswith("#"):
            preamble.append(ln)
        elif not ln.strip():
            if preamble and preamble[-1] != "":
                preamble.append("")
        else:
            raise SystemExit(f"{path}:{i + 1}: unexpected line: {ln!r}")
        i += 1
    names = [k.name for k in knobs]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise SystemExit(f"{path}: knob listed twice: {', '.join(dup)}")
    return header, plan, knobs, banners, subs


def retune(knob, value, exp_value, why):
    """The knob block with its value replaced, the comment column kept, and a TUNED line before it."""
    first = knob.lines[0]
    m = KNOB.match(first)
    name, pad, old, gap, comment = m.groups()
    comment = comment or ""
    width = len(pad) + len(old) + len(gap)
    body = f"{pad}{value}"
    body += " " * max(1, width - len(body)) if comment else ""
    note = f"# TUNED {exp_value or old} -> {value}: {why}"
    return [note, f"{name}:{body}{comment}"] + knob.lines[1:]


def plan_block(plan_lines, drop_steps=()):
    """The exp plan as the profiles run it: the steps of BRANCH_DROP_STEPS and (klusters) `drop_steps`
    commented out; exp's commented copy of its main line up to 0.71.24 replaced by TUNED_PLAN, the plan
    the winner was tuned on.  (Until 0.72.0 the winner's plan part -- psame-chunk dropped, the final
    psame step's params -- was applied to exp's ACTIVE steps here; the rules below still do that should
    exp's plan be that main line again.)"""
    out = []
    skipping = False
    for ln in plan_lines:
        if ln == OLD_MAIN_LINE:
            out += TUNED_PLAN
            skipping = True
            continue
        if skipping:
            if ln.startswith("  # - {"):
                continue
            skipping = False
        # exp's note on restoring psame-chunk: the tuned plan above already runs without it
        if ln.startswith("  # without the per-chunk P(same) merge (the 0.58.3 plan): drop psame-chunk and"):
            continue
        if ln.startswith("  # - {stage: fiber-anchor-link,    name: link,            in: fs_clean,"):
            continue
        if not ln.lstrip().startswith("- {"):                # a comment: as it is
            out.append(ln)
            continue
        if any(f"name: {d}," in ln for d in BRANCH_DROP_STEPS) and ln.lstrip().startswith("- {"):
            out.append("  # " + ln.split("#")[0].strip() + "   # NOT in this profile: an exp-only branch (untuned)")
            continue
        if any(f"name: {d}," in ln for d in drop_steps) and ln.lstrip().startswith("- {"):
            out.append("  # " + ln.strip() + "   # DROPPED in the klusters profile: a QC table nobody reads in a recluster")
            continue
        if "name: psame-chunk," in ln:
            out.append("  # psame-chunk (fiber-psame-merge per chunk before the linker) is DROPPED here: the exp-search's")
            out.append("  # second pass took it out once psame:theta was 0.9 (acc 0.375 -> 0.409; the two P(same) merges")
            out.append("  # interact).  To restore it, re-add the step and point `link` at fs_psc:")
            out.append("  # " + ln.strip())
            continue
        if "name: link," in ln and "in: fs_psc" in ln:
            out.append(ln.replace("in: fs_psc, ", "in: fs_clean, "))
            continue
        if "name: psame," in ln and "out: exp_psame}" in ln:
            ln = ln.replace("out: exp_psame}", "out: exp_psame, params: {theta: 0.9, chunk-aware: 1}}")
            out.append(ln.replace("# section [F]", "# section [F]; TUNED theta 0.9, chunk-aware 1 (exp: the stage's defaults)"))
            continue
        if ln.startswith("  # without the per-chunk P(same) merge (the 0.58.3 plan): drop psame-chunk and"):
            continue
        if ln.startswith("  # - {stage: fiber-anchor-link,    name: link,            in: fs_clean,"):
            continue
        out.append(ln)
    return out


HEADER = """# ============================================================================
#  fiber-kit-best.yaml  —  TUNED fiber-kit config: the fiber-tune exp-search winner.
#
#  GENERATED by tools/gen_best_profile.py from fiber-kit-exp.yaml: the same knobs, the same comments,
#  with the winner of `fiber-tune search` on sirotaA-jg-000005-20120316 group 6 applied, and the knobs
#  ordered by RELEVANCE rather than by plan position.  Two rounds: the exp-search (2026-11-07, chunks 2-3,
#  109 trials) and the hybrid-search (2026-11-15, chunks 2-7, 36 trials, the realign inside the search).
#  Objective all_acc - 0.005*merges, scored at the final psame step; truth = the curated
#  .clu.stderiv_C6_D34.6, 33 units, clean-core scoring in round 2.
#  Do not edit this file by hand: edit fiber-kit-exp.yaml (or this tool) and regenerate.
#
#  WINNER vs fiber-kit-exp.yaml (accuracy 0.328 -> 0.436, pyramidal 0.324 -> 0.437, purity 0.724 ->
#  0.780; interneuron accuracy 0.468 -> 0.389 and completeness 0.725 -> 0.675 -- the sort is cleaner and
#  less complete, see docs/bench.md "Clean-core metrics" for the objective that asks for cores):
#      @plan                    no-psame-chunk   the per-chunk P(same) step before the linker is dropped
#      psame:theta              0.9              (plan step `psame`, params)
#      psame:chunk-aware        1
#      FK_SESSION_CFIBER_Q      0.90 -> 0.85
#      FK_SESSION_INCL_ASSIGN   0    -> 1
#      FK_SESSION_DIP_ALPHA     0.02 -> 0.03
#      FK_CONSENSUS_THETA_CELL  7.0  -> 5.0
#      FK_XCM_COS_THR           0.96 -> 0.94
#    round 2 (hybrid-search), CONFIRMED with `fiber-tune confirm --chunks all` -- against the round-1
#    profile with the hybrid on: objective 0.3944 -> 0.4253, accuracy 0.434 -> 0.450, interneuron
#    0.220 -> 0.485, pyramidal 0.441 -> 0.449, ARI 0.270 -> 0.423, completeness 0.541 -> 0.651,
#    frag80 4.52 -> 3.60, merges 8 -> 5; purity 0.838 -> 0.816 is the only axis that gives ground:
#      FK_REALIGN_MIN_SCORE     0.10 -> 0.70
#      FK_SESSION_FEAT_HYBRID   0    -> 1
#      FK_SESSION_HYBRID_SCALE  1.0  -> 2.0
#      FK_SESSION_HYBRID_PCS    2    -> 3
#      FK_SESSION_NEIGH_COS     0.7  -> 0.6
#      FK_SESSION_NEIGH_PASSES  0    -> 2
#  Round 1 was tuned on two 18-min chunks (~36 min) and never confirmed at full scale; steps under
#  ~0.005 are within chunk noise.  Round 2 searched chunks 2-7 WITH the realign steps and its ranking
#  then reproduced exactly on the full plan -- the first search winner here to survive a confirm.
#
#  THE PLAN (0.72.0) is NOT the one the winner was found on.  The profile runs fiber-kit-exp.yaml's
#  COLLISION plan (flag -> flag-collisions -> session -> polish -> clean -> merge -> unmix), the chain that
#  sorted 20120312 group 8 for curation; the plan the knobs above were tuned and confirmed on is kept,
#  commented, under it.  The collision plan has not been tuned: plans/tune/collision-search.yaml.
#
#  USE.  In a session folder:   fk set config --profile best     (writes ./fiber-kit.yaml, this file)
#        then                   fiber-pipeline <elec>   or   fk run <elec>
#        fk list config         lists the shipped profiles and which one ./fiber-kit.yaml is.
#  Or point FK_CONFIG at this file.  PRECEDENCE (highest first):
#      explicit CLI flag  >  exported FK_* env var  >  THIS FILE  >  <session>.yaml
#      fiber_kit.<stage> section  >  built-in default
#
#  LAYOUT -- by relevance:
#    [T1] TUNED      the knobs the search moved (value, and the exp value it replaced)
#    [T2] SEARCHED   tried by the search, inert at the winner (exp values)
#    [T3] RUN        set per session / machine: chunks, variant, resume, chunking, realign modes
#    IN THE PLAN, in plan order:  flag [B] -> session [1] + in-stage curator [6] + its realign [2]
#        -> polish [H] -> xcorr-merge [B]   (flag-collisions, clean and unmix read no FK_* knob)
#    NOT IN THE PLAN (direct CLI runs, other plans; the plan the knobs were tuned on runs the first
#        five):  consensus [C], cpos [3], anchor-link [5], psame [F], rdr [E], intrachunk [4],
#        fiber-link [A], refine / peel / backbone-link / stochastic [B], lowmix [D], manifold [G],
#        residual-merge [I]
#  The section tags [1]..[F] are fiber-kit-exp.yaml's, so docs/config.md's sections apply to both files.
#  Each comment gives:  DEFAULT | useful RANGE | the reasoning.
# ============================================================================


# ============================================================================
#  PRIMARY PLAN (embedded) -- fiber-kit-exp.yaml's COLLISION plan (0.72.0).  `fiber-pipeline <elec>`
#  runs this by default when this file is the active config; `fk list` names the steps.
#    flag -> flag-collisions -> session -> polish (realign-topch 2) -> clean (junk residue)
#      -> merge (xcorr) -> unmix (children: fc_unmix_h for Klusters)
#  Under it, commented: the plan the knobs were tuned on (up to 0.71.24), and exp's older plans.
# ============================================================================
"""


def tier_banner(tag, title, body):
    rule = "# " + "=" * 76
    out = [rule, f"#  [{tag}] {title}"]
    out += ["#  " + b if b else "#" for b in body]
    out.append(rule)
    return out


KLUSTERS_HEADER = """# ============================================================================
#  fiber-kit-klusters.yaml  \u2014  the KLUSTERS RECLUSTER profile: best, made session-agnostic.
#
#  GENERATED by tools/gen_best_profile.py from fiber-kit-exp.yaml: fiber-kit-best.yaml (the fiber-tune
#  exp-search winner, knobs ordered by relevance -- see that file's header for the winner and the layout)
#  with three RUN knobs neutralised and the QC-report step dropped, because this profile runs on a
#  SUB-SESSION: the clusters Klusters' curator selected, exported as a session of their own, in ANY
#  session folder (Klusters' Recluster with fiber-kit / the fiber-kit-recluster plugin; fiber-kit's
#  docs/pipeline.md "Reclustering a selection").  Nothing here may name a session:
#      FK_CHUNKS               ""     every chunk of the sub-session (a selection is reclustered whole)
#      FK_SESSION_SKIP_EXTANT  0      never resume: the sub-session is fresh every run
#      FK_REALIGN_VARIANT      ""     the plugin's `method` (the open clustering's variant) decides
#      plan                    a fiber-rdr step dropped (a QC table nobody reads in a recluster; the
#                              collision plan has none)
#
#  WHERE IT LIVES.  `fk install klusters-plugin` copies this file next to the plugin descriptor in
#  Klusters' plugin directory (~/.local/share/neurosuite-3/klusters/plugins/descriptions/) and points the
#  descriptor's `config` parameter at that copy, so Klusters passes it at run time (`fk run --config`)
#  whatever session is open.  EDIT THAT COPY to change what Klusters runs on a selection; the session
#  folder's fiber-kit.yaml is not read by the plugin.  `fk set config --profile klusters` writes it as a
#  session config too, and `fk run --profile klusters` runs it directly.
#  PRECEDENCE (highest first):  explicit CLI flag / plan params  >  exported FK_* env var  >  THIS FILE
#      >  <session>.yaml  fiber_kit.<stage> section  >  built-in default
# ============================================================================


# ============================================================================
#  PRIMARY PLAN (embedded) -- the best profile's plan, the COLLISION plan (0.72.0):
#    flag -> flag-collisions -> session -> polish (realign-topch 2) -> clean (junk residue)
#      -> merge (xcorr) -> unmix
#  The final .clu (fc_unmix, the plan's last `out`) is what Klusters reads back (--final-clu).
# ============================================================================
"""


def render(target="best"):
    header, plan, knobs, banners, subs = parse(EXP)
    by_name = {k.name: k for k in knobs}
    for n in list(WINNER) + SEARCHED_INERT + RUN_CONTROL + list(KLUSTERS_OVERRIDES):
        if n not in by_name:
            raise SystemExit(f"gen_best_profile: {n} is not a knob of fiber-kit-exp.yaml")
    klusters = (target == "klusters")
    used = set()
    out = (KLUSTERS_HEADER if klusters else HEADER).rstrip("\n").split("\n")
    out += plan_block(plan, KLUSTERS_DROP_STEPS if klusters else ())
    while out and not out[-1].strip():                      # the plan, without its trailing blanks
        out.pop()
    out += ["", ""]

    def emit(knob, tuned=None):
        used.add(knob.name)
        block = []
        if knob.preamble:
            block += list(knob.preamble)
        if tuned:
            block += retune(knob, *tuned)
        else:
            block += knob.lines
        return block

    # T1
    out += tier_banner("T1", "TUNED -- the knobs the search moved (fiber-tune, g6 0316, 2026-11-07 + 2026-11-15)", [
        "Each line carries the exp value it replaced and what the move did to the accuracy objective.  The",
        "plan-level part of the winner (no psame-chunk step; psame theta 0.9, chunk-aware 1) belongs to the plan it",
        "was tuned on, commented under the plan above: the collision plan the profile runs has no psame step."])
    for n, (v, ev, why) in WINNER.items():
        k = by_name[n]
        out += retune(k, v, ev, why); used.add(n)
    out.append("")
    # T2
    out += tier_banner("T2", "SEARCHED -- tried by the exp-search, no effect at the winner (exp values kept)", [
        "FK_SESSION_INCLUSION_K and DECONV_ASSIGN are inert with INCL_ASSIGN 1 (nothing is stripped for them to",
        "act on); the anchor-link amplitude threshold and max gap did not move the objective.  The psame step's",
        "knn (4/8) and cannot-link (0.2/0.3) params were inert too; they are the stage's defaults in the plan."])
    for n in SEARCHED_INERT:
        out += emit(by_name[n])
    out.append("")
    # T3
    out += tier_banner("T3", "RUN -- set per session / machine", [
        "Which chunks run, the waveform variant the sort realigns and writes, whether an existing fiber-session",
        "output is resumed, the chunk grid the drift model assumes, and the realign modes.  Everything a run",
        "of THIS profile on a new session may need changed; nothing below this section usually does."])
    for n in RUN_CONTROL:
        if klusters and n in KLUSTERS_OVERRIDES:
            v, why = KLUSTERS_OVERRIDES[n]
            k = by_name[n]
            block = retune(k, v, None, why)
            m = KNOB.match(k.lines[0])
            block[0] = (f"# KLUSTERS kept {v}: {why}" if m.group(3) == v
                        else block[0].replace("# TUNED ", "# KLUSTERS ", 1))
            out += block; used.add(n)
        else:
            out += emit(by_name[n])
    out.append("")

    def section(sid, sub, title_note):
        """One output section: a whole exp section (sub None: every knob of it, its own sub-rules kept) or
        one named subsection of [B]."""
        whole = sub is None
        rows = [k for k in knobs if k.section == sid and (whole or k.substage == sub) and k.name not in used]
        if not rows and sid != "3":
            return []
        blk = ["", ""]
        if whole:
            ban = list(banners[sid])
            ban.insert(2, f"#  {title_note}")
            blk += ban
        else:
            blk += [f"# ----- [{sid}] {sub} : {title_note} " + "-" * max(3, 60 - len(sub) - len(title_note))]
        moved = [k.name for k in knobs if k.section == sid and (whole or k.substage == sub) and k.name in used]
        if moved:
            blk.append(f"# (listed above, in [T1]-[T3]: {', '.join(moved)})")
        last_sub = None
        for k in rows:
            if whole and k.sub != last_sub:
                if k.sub is not None:
                    blk += [""] + subs[(sid, k.sub)]
                last_sub = k.sub
            blk += emit(k)
        return blk

    out += ["", "# " + "#" * 76, "#  STAGES THE PLAN RUNS, in plan order", "# " + "#" * 76]
    notes = {("B", "fiber-flag-artifacts"): "plan step `flag` (FK_SESSION_EXCLUDE: `flag-collisions` too)",
             ("1", None): "plan step `session`", ("6", None): "in-stage curator of `session`",
             ("2", None): "the end-of-run realign of `session` (FK_SESSION_REALIGN); no fiber-realign step",
             ("H", None): "plan step `polish`; its params {realign-topch: 2} in the plan OVERRIDE FK_POLISH_REALIGN_TOPCH below",
             ("B", "fiber-xcorr-merge"): "plan step `merge`"}
    for sid, sub in IN_PLAN:
        out += section(sid, sub, "IN THE PLAN: " + notes[(sid, sub)])
    out += ["", "", "# " + "#" * 76, "#  STAGES NOT IN THE PLAN (direct CLI runs and other plans)", "# " + "#" * 76]
    for sid, sub in NOT_IN_PLAN:
        out += section(sid, sub, "NOT IN THE PLAN")
    # anything the two lists did not place (a new section in the exp file) goes last, verbatim
    rest = [k for k in knobs if k.name not in used]
    if rest:
        out += ["", "", "# ----- other knobs of fiber-kit-exp.yaml (not placed by tools/gen_best_profile.py) -----"]
        for k in rest:
            out += emit(k)
    for n, (v, why) in HELD.items():                        # exp values the profiles do not inherit
        if n not in by_name:
            raise SystemExit(f"gen_best_profile: {n} is not a knob of fiber-kit-exp.yaml")
        i = next(j for j, ln in enumerate(out) if ln.startswith(n + ":"))
        m = KNOB.match(out[i])
        name, pad, old, gap, comment = m.groups()
        if old != v:
            width = len(pad) + len(old) + len(gap)
            body = f"{pad}{v}"
            body += " " * max(1, width - len(body)) if comment else ""
            out[i:i + 1] = [f"# HELD at {v} (exp: {old}): {why}", f"{name}:{body}{comment or ''}"]
    text = "\n".join(out).rstrip("\n") + "\n"
    return text, knobs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gen_best_profile")
    ap.add_argument("--check", action="store_true", help="exit 1 when fiber-kit-best.yaml / -klusters.yaml are stale")
    a = ap.parse_args(argv)
    rc = 0
    for target, out_path in (("best", OUT), ("klusters", OUT_KLUSTERS)):
        text, knobs = render(target)
        name = os.path.relpath(out_path, ROOT)
        if a.check:
            cur = ""
            if os.path.exists(out_path):
                with open(out_path, encoding="utf-8") as fh:
                    cur = fh.read()
            if cur != text:
                print(f"DRIFT: {name} does not match fiber-kit-exp.yaml -- run tools/gen_best_profile.py")
                rc = 1
            else:
                print(f"OK: {name} is current ({len(knobs)} knobs)")
            continue
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {name} ({len(knobs)} knobs, {len(text.splitlines())} lines)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
