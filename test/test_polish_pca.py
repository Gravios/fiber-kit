"""fiber-polish-pca: fiber-polish with the islands found by a local per-channel PCA + rkk.

  * local_pca: PCS components per channel, one block per channel, fitted on the windows given;
  * the finder: a foreign group inside a cluster comes out as an island (and a homogeneous cluster does not
    lose its core); leaves of at most PCA_LEAF; the result does not depend on the call order;
  * island_pass with the finder moves the foreign island to its own cell and keeps the homogeneous
    clusters' spikes;
  * the knob table is fiber-polish's plus FK_POLISH_PCA_*; signal_channels keeps the channels above the
    noise threshold; the t-SNE finder (PCA_FINDER tsne) finds the foreign island in the local space;
  * the CLI writes <base>.clu.<method>.<group>.<in>_polish_pca and its residue record, with the island
    pass on, and refuses an unknown --pca-space.
Takes ~2 s.
"""
import os
import sys
import tempfile

import numpy as np
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fiber_kit import fiber_clean as fcl                # noqa: E402
from fiber_kit import fiber_polish as fpo               # noqa: E402
from fiber_kit import fiber_polish_pca as fpp           # noqa: E402
from fiber_kit import neuro_io as nio                   # noqa: E402

fails = ran = 0


def check(ok, what):
    global fails, ran
    ran += 1
    print(("  ok:   " if ok else "  FAIL: ") + what)
    if not ok:
        fails += 1


S, C = 40, 8
t = np.arange(S)
bump = np.exp(-((t - 20) ** 2) / 8.0)
wide = np.exp(-((t - 21) ** 2) / 30.0)


def cell(n, chans, amps, shape, rng, noise=3.0, jitter=0.15):
    w = np.zeros((n, S, C))
    g = 1.0 + jitter * rng.standard_normal(n)
    for c, a in zip(chans, amps):
        w[:, :, c] = -a * g[:, None] * shape[None, :]
    return w + rng.normal(0, noise, w.shape)


rng = np.random.default_rng(3)
A = cell(600, (0, 1), (100, 60), bump, rng)
B = cell(300, (4, 5), (90, 70), bump, rng)
D = cell(300, (0, 1), (100, 60), wide, rng)              # cell D: A's channels, a different shape
W = np.concatenate([A, B, D]).astype(np.float32)
raw = lambda ix: np.asarray(W[np.asarray(ix)], float)    # noqa: E731

# ── local_pca ──
X = fpp.local_pca(W[:600], pcs=2)
check(X.shape == (600, 2 * C), f"local_pca: 2 components per channel -> {2 * C} features (got {X.shape})")
Wz = W[:600].copy(); Wz[:, :, 3] = 0
X0 = fpp.local_pca(Wz, pcs=2)
check(np.allclose(X0[:, 6:8], 0) and np.allclose(X0[:, :2], X[:, :2]),
      "local_pca: each channel's block is its own PCA (a flat channel scores 0, the others are unchanged)")

# ── the finder on one cluster ──
mix = np.concatenate([np.arange(600), np.arange(900, 950)])     # cell A + 50 spikes of cell D
task = (0, 2, W[mix], 60, 10, 7, 2, 8, 2000, 5000)
ci, leaves, isl = fpp._pca_island_cluster(task)
hit = max((np.isin(np.arange(600, 650), x).mean() for x in isl), default=0.0)
check(leaves == 1 and hit >= 0.8, f"finder: the 50 foreign spikes are one island ({hit:.0%} of them in one)")
core = np.setdiff1d(np.arange(mix.size), np.concatenate(isl) if isl else [])
check(core.size >= 200 and (core < 600).all(),
      f"finder: the leaf's largest rkk cluster stays, none of the foreign spikes in it (core {core.size} spikes)")
check(fpp._pca_island_cluster(task)[2].__len__() == len(isl) and
      all(np.array_equal(a, b) for a, b in zip(fpp._pca_island_cluster(task)[2], isl)),
      "finder: the same task gives the same islands (seeded by (seed, cluster))")
_, lv, _ = fpp._pca_island_cluster((0, 2, W[mix], 60, 10, 7, 2, 8, 300, 5000))
check(lv >= 2, f"finder: PCA_LEAF 300 cuts the 650-spike cluster into leaves ({lv})")

# ── island_pass with the finder ──
il = np.concatenate([np.full(600, 2), np.full(300, 4), np.full(300, 5)]).astype(np.int64)
il[900:950] = 2                                           # 50 spikes of cell D sit in cluster A
i_lab, st = fpo.island_pass(il, raw, None, min_clu=60, island_min=10, margin=0.5, rng=np.random.default_rng(2),
                            finder=fpp._pca_island_cluster, finder_args=(2, 8, 2000, 5000))
check((i_lab[900:950] == 5).mean() >= 0.8, f"islands: the foreign island moves to its own cell ({st})")
check((i_lab[:600] == 2).mean() >= 0.97 and (i_lab[600:900] == 4).all(),
      "islands: the homogeneous clusters keep their spikes (an island moves only on a better fit)")

# ── knobs ──
k = fpp._KNOBS
check({"FK_POLISH_PCA_PCS", "FK_POLISH_PCA_K", "FK_POLISH_PCA_LEAF", "FK_POLISH_PCA_SPACE",
       "FK_POLISH_PCA_FIT_CAP", "FK_POLISH_PCA_FINDER", "FK_POLISH_PCA_MIN_SNR"} <= set(k)
      and k["FK_POLISH_PCA_PCS"][2] == 2 and k["FK_POLISH_PCA_FINDER"][2] == "rkk" and k["FK_POLISH_PCA_MIN_SNR"][2] == 0,
      "knobs: FK_POLISH_PCA_* (2 per channel, rkk, every channel by default)")
check(set(fpo._KNOBS) <= set(k), "knobs: every FK_POLISH_* knob is read (LEAF / ISLAND_RUNS by the t-SNE finder)")

# ── the noise-channel filter ──
sig = fpp.signal_channels(W[:600], 3.0)
check(sig.tolist() == [0, 1], f"signal_channels: only cell A's two channels stand above 3 noise SD ({sig.tolist()})")
check(fpp.signal_channels(W[:600], 0).tolist() == list(range(C)), "signal_channels: 0 keeps every channel")
check(fpp.signal_channels(W[:600], 1e6).tolist() == [0], "signal_channels: the largest channel is always kept")

# ── the t-SNE finder on the local space (needs the [consensus] extra) ──
try:
    import networkx  # noqa: F401
    import openTSNE  # noqa: F401
    have = True
except ImportError:
    have = False
if have:
    hit = 0.0
    for sd in (2, 7, 11):                                 # t-SNE communities vary by seed; one of three must hold it
        _, lv, isl = fpp._pca_island_cluster((0, 2, W[mix], 60, 10, sd, 2, 8, 2000, 5000, "tsne", 4, 300, 3.0))
        hit = max([hit] + [np.isin(np.arange(600, 650), x).mean() for x in isl])
    check(lv >= 2 and hit >= 0.8, f"tsne finder: leaves of LEAF 300 ({lv}); the 50 foreign spikes are one island ({hit:.0%})")
else:
    print("  skip: t-SNE finder (openTSNE / networkx not installed)")

# ── the CLI ──
sp = np.concatenate([np.full(300, 2), np.full(300, 3), np.full(300, 4), np.full(300, 5)]).astype(np.int64)
sp[900:950] = 2
with tempfile.TemporaryDirectory() as d:
    base = os.path.join(d, "sess")
    Path(base + ".yaml").write_text("acquisitionSystem:\n  nChannels: 8\n  samplingRate: 32552\n  nBits: 16\n"
        "spikeDetection:\n  channelGroups:\n  - channels: [0, 1, 2, 3, 4, 5, 6, 7]\n"
        f"    nSamples: {S}\n    peakSampleIndex: 20\n    nFeatures: 3\n")
    nio.write_res_file(base + ".res.1", np.arange(len(W)) * 100)
    W.astype(np.int16).tofile(base + ".spk.standard.1")
    nio.write_clu(base, 1, sp, variant="standard", tag="in")
    old = os.getcwd()
    os.chdir(d)
    try:
        fpp.main(["sess", "1", "--clu-method", "standard", "--clu-stage", "in", "--loops", "1", "--rounds", "1"])
        fpp.main(["sess", "1", "--clu-method", "standard", "--clu-stage", "in", "--loops", "0", "--rounds", "1",
                  "--pca-finder", "tsne", "--island-runs", "2", "--pca-min-snr", "3", "--out-tag", "ts"]) if have else None
        bad = False
        try:
            fpp.main(["sess", "1", "--clu-method", "standard", "--clu-stage", "in", "--pca-space", "fet",
                      "--out-tag", "bad"])
        except SystemExit as e:
            bad = "pca-space" in str(e)
    finally:
        os.chdir(old)
    out = base + ".clu.standard.1.in_polish_pca"
    check(os.path.exists(out), "CLI: writes <base>.clu.<method>.<group>.<in>_polish_pca (island pass on)")
    check(bad, "CLI: an unknown --pca-space is refused")
    if have:
        check(os.path.exists(base + ".clu.standard.1.ts"), "CLI: --pca-finder tsne --pca-min-snr 3 runs and writes its .clu")
    if os.path.exists(out):
        o = np.asarray(nio.read_clu_file(out, n_spikes=len(W))[1])
        rid = fcl.read_residue_record(base, 1, "standard", "in_polish_pca")
        check(rid is not None and rid > 1, f"CLI: the residue cluster's id is recorded (id {rid})")
        check(not np.isin(o, (0, 1)).any() and o[100] == o[500] and (o[900:950] != o[100]).mean() >= 0.8,
              "CLI: nothing in 0 or 1, cell A's fragments are one cluster, the foreign spikes left it "
              "(the strip parks them before the islands)")

print(f"\n{ran} checks, {fails} failed")
sys.exit(1 if fails else 0)
