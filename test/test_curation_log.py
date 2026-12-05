"""fiber_kit.curation_log: Klusters' curation log, its .mat sidecar, and merge_shape (compute/mergeshape.h).

Checked:
  merge_shape == the C++ (a harness compiled from neurosuite-3's compute/mergeshape.h, 2026-12-05) on a
    seeded pair -- one cell, the second cluster 2 samples late and smaller, a hundred of its spikes 3-15 ms
    after the first's: aligned_cos 0.9995154077, spread 1.3550230871 / 1.6184305589, shifts 0 / 2, every
    matrix's sum and the 336 NaN of the one empty median; on 0316 group 7 (72 vs 343, 68 vs 67, 4 vs 595,
    56 vs 11, 55 vs 25) the two agreed to the last bit;
  pairs() reads a log and its sidecar: each pair record's matrices at its offset, by name; 'merged' for a
    GROUP that stayed good;
  a pair logged provisionally and again when final is one record, the final one;
  'role' filled in for an older log (GROUP -> merged, CONSIDERED -> considered), and 'together': a kept
    merge True, a pair left apart False, a kept split False, an undone split True, a spike move None;
  'spaces': the matrices of each feature space read at mat_offset + rel_offset; probe() returns the
    log's copy of the probe and the recording;
  NEGATIVE CONTROLS: an undone merge is not 'merged'; a record without mat_offset has no matrices; too
    few spikes -> merge_shape not ok.
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fiber_kit import curation_log as cl  # noqa: E402

ok = 0


def check(name, cond):
    global ok
    assert cond, name
    ok += 1
    print(f"  ok  {name}")


rng = np.random.default_rng(21)
t = np.arange(42)
a = -np.exp(-0.5 * ((t - 20) / 2.0) ** 2)[:, None] * np.array([300, 900, 500, 150, 80, 40, 20, 10])
A = (a[None] * rng.uniform(0.8, 1.2, (200, 1, 1)) + rng.normal(0, 20, (200, 42, 8))).astype(np.float32)
B = (np.roll(a, 2, axis=0)[None] * rng.uniform(0.5, 0.9, (150, 1, 1)) + rng.normal(0, 20, (150, 42, 8))).astype(np.float32)
tA = np.sort(rng.uniform(0, 600, 200))
tB = np.sort(np.r_[tA[:100] + rng.uniform(0.003, 0.015, 100), rng.uniform(0, 600, 50)])
allt = np.sort(np.r_[tA, tB])
R = cl.merge_shape(A, tA, B, tB, allt)
M = np.stack([R["matrices"][n] for n in cl.MAT_NAMES])
want = [-9970.258, -6997.177, -8700.94, -63.95, 190239.378, -54.522, 183161.55, -55.05, 274814.965,
        -9703.132, -9814.006, -6972.26, -7137.888, 0.0, -10009.572, -7071.629, -7038.211]
check("merge_shape == compute/mergeshape.h on the seeded pair: aligned_cos, both spreads, the shifts",
      R["ok"] and abs(R["aligned_cos"] - 0.9995154077) < 1e-9 and abs(R["spread_a"] - 1.3550230871) < 1e-9
      and abs(R["spread_b"] - 1.6184305589) < 1e-9 and R["shift_mean_a"] == 0 and R["shift_mean_b"] == 2)
check("... every matrix's sum, and the empty median's 336 NaN",
      np.allclose([np.nansum(m.astype(np.float64)) for m in M], want, atol=2e-3) and int(np.isnan(M).sum()) == 336
      and np.isnan(R["matrices"]["median_a_short_isi"]).all())
check("NEGATIVE CONTROL: fewer than 5 spikes in a cluster -> not ok", not cl.merge_shape(A[:4], tA[:4], B, tB, allt)["ok"])

with tempfile.TemporaryDirectory() as td:
    log = os.path.join(td, "rat.cur.stderiv.7.x")
    blk = M.astype(np.float32).tobytes()
    with open(log + ".mat", "wb") as f:
        f.write(blk + M[::-1].astype(np.float32).tobytes())
    base = dict(event="ACTION_DETAIL", detail="pair", mat_file="rat.cur.stderiv.7.x.mat", mat_dtype="float32",
                mat_shape=[17, 42, 8], mat_names=list(cl.MAT_NAMES))
    lines = [dict(action="GROUP", action_idx=0, status="good", phase="before"),
             dict(base, action="GROUP", action_idx=0, status="good", cluster_a=2, cluster_b=3, mat_offset=0),
             dict(action="GROUP", action_idx=1, status="bad", phase="before"),
             dict(base, action="GROUP", action_idx=1, status="bad", cluster_a=4, cluster_b=5, mat_offset=len(blk)),
             dict(event="ACTION_DETAIL", detail="pair", action="CONSIDERED", action_idx=2, status="good",
                  cluster_a=6, cluster_b=7, final=False, dwell_s=1.0),
             dict(event="ACTION_DETAIL", detail="pair", action="CONSIDERED", action_idx=2, status="good",
                  cluster_a=6, cluster_b=7, final=True, dwell_s=2.0)]
    with open(log, "w") as f:
        f.write("\n".join(json.dumps(x) for x in lines) + "\n")
    P = cl.pairs(log)
    check("pairs(): three pair records; each with a mat_offset gets its matrices by name from the sidecar",
          len(P) == 3 and np.array_equal(P[0]["matrices"]["resid_var_ab"], M[8])
          and np.array_equal(P[1]["matrices"]["median_a"], M[::-1][0]))
    check("an entry written provisionally (final: false) and again when it settles is one pair: the final one",
          sum(1 for x in P if x["action_idx"] == 2) == 1 and P[2]["dwell_s"] == 2.0)
    check("'merged' for the GROUP that stayed good; NEGATIVE CONTROLS: the undone one is not, and a record "
          "without mat_offset has no matrices", P[0]["merged"] and not P[1]["merged"] and not P[2]["merged"]
          and "matrices" not in P[2])
    with open(log, "a") as f:
        for x in [dict(action="SPLIT", action_idx=3, status="good", phase="before"),
                  dict(event="ACTION_DETAIL", detail="pair", action="SPLIT", action_idx=3, status="good",
                       cluster_a=9, cluster_b=8, role="split_off_vs_source", edit="residual_outlier_strip"),
                  dict(event="ACTION_DETAIL", detail="pair", action="WATERSHED", action_idx=4, status="bad",
                       cluster_a=10, cluster_b=11, role="split_parts", edit="watershed"),
                  dict(event="ACTION_DETAIL", detail="pair", action="MOVE_SPIKES", action_idx=5, status="good",
                       cluster_a=12, cluster_b=13, role="move_from_vs_to")]:
            f.write(json.dumps(x) + "\n")
    Q = {x["action_idx"]: x for x in cl.pairs(log, matrices=False)}
    check("'role' filled in for records without one: GROUP -> merged, CONSIDERED -> considered",
          Q[0]["role"] == "merged" and Q[2]["role"] == "considered" and Q[3]["role"] == "split_off_vs_source")
    check("'together': kept merge True, undone merge False, left apart False, kept strip False, undone "
          "watershed True; NEGATIVE CONTROL: a spike move says nothing (None)",
          Q[0]["together"] is True and Q[1]["together"] is False and Q[2]["together"] is False
          and Q[3]["together"] is False and Q[4]["together"] is True and Q[5]["together"] is None
          and not Q[3]["merged"])
    # ns-0244: the matrices of every feature space after the shown one, and the probe copy
    log2 = os.path.join(td, "rat.cur.stderiv.7.y")
    other = (M * 2).astype(np.float32)
    with open(log2 + ".mat", "wb") as f:
        f.write(blk + other.tobytes())
    sp = [dict(space="shown", rel_offset=0, shape=[17, 42, 8]),
          dict(space="standard", spk_method="standard", rel_offset=len(blk), shape=[17, 42, 8]),
          dict(space="gone", rel_offset=2 * len(blk), shape=[17, 42, 8])]
    with open(log2, "w") as f:
        f.write(json.dumps(dict(event="SESSION_CONTEXT", detail="probe", parameter_file="/x/rat.yaml",
                                probe=dict(channels=[3, 0], shank=[1, 0], x_um=[200.0, None], y_um=[40.0, None],
                                           probes=[dict(probe_id=0, content=dict(model="Two2"))]),
                                recording=dict(n_samples=42, uv_per_unit=0.195))) + "\n")
        f.write(json.dumps(dict(base, mat_file="rat.cur.stderiv.7.y.mat", action="GROUP", action_idx=0,
                                status="good", cluster_a=2, cluster_b=3, mat_offset=0, mat_spaces=sp)) + "\n")
    R2 = cl.pairs(log2)[0]
    check("'spaces': each feature space's matrices at mat_offset + rel_offset; 'shown' = 'matrices'; "
          "NEGATIVE CONTROL: a block past the end of the sidecar is left out",
          set(R2["spaces"]) == {"shown", "standard"}
          and np.array_equal(R2["spaces"]["standard"]["median_ab"], other[2])
          and np.array_equal(R2["spaces"]["shown"]["median_ab"], R2["matrices"]["median_ab"]))
    pr = cl.probe(log2)
    check("probe(): the copied geometry (null -> NaN) and the recording; NEGATIVE CONTROL: a log "
          "without one gives None",
          pr["channels"] == [3, 0] and pr["x_um"][0] == 200.0 and np.isnan(pr["x_um"][1])
          and pr["probes"][0]["content"]["model"] == "Two2" and pr["recording"]["uv_per_unit"] == 0.195
          and cl.probe(log) is None)
print(f"\ntest_curation_log: {ok} checks, 0 failed")
