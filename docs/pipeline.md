<picture>
  <source media="(max-width: 600px)" srcset="images/doc-pipeline-banner-narrow.png">
  <img src="images/doc-pipeline-banner.png" width="100%" alt="">
</picture>

# fiber-kit — the pipeline

fiber-kit turns a raw extracellular recording (already spike-detected into per-group `.spk`/`.res`)
into a drift-stable spike sort by **deliberately over-splitting each recording chunk and then
re-uniting each neuron's fragments across chunks**.  Every stage is a `fiber-*` command that reads a
`.clu` and writes a new `.clu`; nothing is destructive.  See [stages.md](stages.md) for every stage's
parameters and [config.md](config.md) for the `FK_*` knobs.

## The unit of work

A recording group (e.g. an octrode) is cut into overlapping **chunks** of a few minutes.  Within a
chunk a neuron is drift-stable, so clustering is easy but a neuron may be *over-split* into several
fragments.  Across chunks the same neuron drifts, so its waveform changes shape and amplitude — the
linking stages reunite those fragments into one identity.

Files follow the dotted **variant** convention `<session>.<type>.<variant>.<group>[.<stage>]`:

- `<type>` — `spk` (waveforms, int16), `res` (spike times, int64), `clu`/`clc`/`clp` (labels /
  micro-fiber hierarchy), `fet`, `cpos` (per-cluster positions), …
- `<variant>` — the feature space: `standard` (raw waveforms, the curation/localization axis) or
  `stderiv` (the derivative-whitened space the sort is built in).
- `<stage>` — the pipeline stage tag (`fiber_session`, `refine`, `exp_chunk`, `backbone_linked`, …).

So `sirotaA-….clu.stderiv.5.fiber_session` is group 5's over-split labels in stderiv space.  A stage
selects its input with `--clu-method <variant> --clu-stage <stage>` (or `--in-clu <path>`) and writes
`--out-tag <stage>`.  Positions come from a `.cpos` table selected with `--cpos-stage` (defaults to
`--clu-stage`).

## Canonical order

| # | stage | does | in → out (tag) |
|---|---|---|---|
| 1 | `fiber-session` | over-cluster each chunk into clean fragments (deliberately split), then commit its own realign | → `fiber_session` (or the bare `.clu`) |
| 2 | `fiber-realign` | Klusters-style per-spike realignment (in place); skipped here when fiber-session committed its own | in-place |
| 3 | `fiber-refine` | per-chunk split + fold + merge-back | `fiber_session` → `refine` |
| 4 | `fiber-peel` | footprint + refractory consolidation, confidence-ordered | `refine` (in place) |
| 5 | `fiber-cpos` | per-cluster positions/templates from the standard `.spk` | `refine` → `refine` (+`.cpos`) |
| 6 | `fiber-intrachunk` | within-chunk precision merge + emit `.units.npz` | `refine` → `exp_chunk` |
| 7 | `fiber-link` | cross-chunk link across drift (union-find bundles) | `exp_chunk` (+units) → `exp_linked` |

`fiber-realign` and `fiber-cpos` are run again after `fiber-intrachunk` in the full plans (positions
must follow the merged labels).

### fiber-session's end-of-run realign

At the end of its run fiber-session aligns every spike to its fiber's template and commits the result
(`--realign`, `FK_SESSION_REALIGN`, default `auto`): the shifted spike times go to the shared `.res`
(and the sub-sample offsets to `<base>.offsets.<group>.npy`), and every waveform variant with a `.spk`
on disk -- `standard`, `stderiv*`, any other method -- is rebuilt at the shifted times, with a fresh
`.fet` from its `.pca` (`_D` alias `.fet` included; `--emit-fet` writes its own from the committed
set).  It is fiber-realign's own code with the flags of the plan step it replaces,
`fiber-realign --reextract --refeaturize --variants all` on the `.clu` the run just wrote, and gives
byte-identical files (test/test_session_realign_e2e.py).  `reextract` re-reads the `.fil`;
`shift-spk` rolls the existing `.spk`; `auto` re-extracts when the `.fil` exists and rolls otherwise.
A variant no `.fil` transform derives (fiber-adlp's `standard_ADLP`, say) is rolled by the offsets in
either mode rather than left stale.  `--realign-algo` (`FK_REALIGN_ALGO`) and the other
`FK_REALIGN_*` knobs tune the alignment as they do for fiber-realign.  So the shipped plans no longer
run a fiber-realign straight after fiber-session, and a stage-list run (`fiber-pipeline <elec>`
without a plan) skips its stage-2 fiber-realign; `--realign off` restores the old behavior.

The commit cuts at the group's `peakSampleIndex` from the YAML.  Without one, fiber-session measures
it rather than guessing: where the windows on disk hold the spike time, located in the `.fil` (their
own geometry, which the commit keeps), or without a `.fil` the median template peak of its 30 largest
units.  It parks the second of two spikes it stacks on one sample in cluster 0 (`--park-duplicates`,
see [methods](methods.md#the-commits-window-051)) in the sort and in its `--out-variant` copy, and
the deconvolution manifest is written afterwards, in the written cluster ids and the committed times.

Cluster and atom ids: fiber-session's fibers and atoms start at 2.  0 and 1 are Klusters' artifact and
noise bins, and every later stage keeps them as such (intrachunk, consensus, the linkers,
xcorr-merge); until 0.51 the first fiber was written as cluster 1 and the first atom as 1, and both were
lost to noise downstream.  The hierarchy save compacts ids, so a fiber's cluster is the `.fibers`'
`clu_id` (and `clu_a` / `clu_b` in the merge-candidate list), never `gid + 1`.

### Repairing a session committed before 0.51

Every `fiber-realign --reextract` commit from 0.38.1 to 0.50 (fiber-session's own, and the plans'
realign steps) cut its windows one sample after the alignment target.  Run `fiber-realign <elec>
--check --clu <stage clu>` per group first; with the `.fil` beside the session its `windows` line
says where the windows on disk hold the spike time:

* `the spike time at index 20, the group's geometry` (42/21): nothing to repair;
* `index 21, NOT the group's 20`: an old commit cut them.  `fiber-realign <elec> --recut --refeaturize
  --variants all` re-cuts every variant at the current `.res` and leaves the times and the labels
  alone.  The times are on the peaks after one old commit; after two or more they are one sample
  late, and `--check` then shows the templates one sample before the target and a realign moving them
  back -- run one.  A realign (or a re-sort) with the `.fil` does both in one pass instead: it aligns
  in the windows' own geometry and re-cuts at the group's;
* a session sorted under 0.50 is best re-sorted (fibers from 2, a manifest that matches its `.clu` and
  `.res`).

Without the `.fil` there is no `windows` line.  Templates one sample after the target mean one old
commit (`--recut` once the `.fil` is back); after two or more the windows look right -- the templates
on the target -- and only the `.fil` shows that they were cut one sample late.  A `--shift-spk` realign
keeps whatever geometry the windows have.

### Where `fiber-consensus` fits: clean before merging

Consensus cleans out contaminants, so it runs on the chunk-local fragments **before any merge**: every
later merge decision (intrachunk's shape / warp gates, the linkers' templates and bands) is made on
templates and spreads the contaminants would distort.  In that position it runs with
`--quarantine-only 1`: it still builds its consensus cells internally -- they define what "perimeter"
and "collision relative to the cell" mean -- but it does **not** merge: kept spikes keep their
fiber-session fragment labels, quarantined spikes go to noise (cluster 1), and the `.clc/.clp`
hierarchy is carried (fiber-intrachunk and the linkers consume the triple).  The island / rim
clusters are written to a separate `<out>_qreview` stage for review in Klusters, and the per-spike
record to `<sess>.qrn.<elec>.<out>`.

The embedded plan of every shipped profile since 0.72.0 (`fiber-kit.yaml`, `fiber-kit-exp.yaml`,
`fiber-kit-best.yaml`, `fiber-kit-klusters.yaml`; also `plans/12-collisions.yaml`) is the **collision plan**,
the chain that sorted sirotaA-jg-000005-20120312 group 8 for curation:

| # | step | stage | in -> out | what |
|---|---|---|---|---|
| 1 | flag | fiber-flag-artifacts | -> artifact mask | acquisition artifacts from the unwhitened derivative |
| 2 | flag-collisions | fiber-flag-collisions | -> the same mask (collisions as 2) | probable two-spike windows; with `FK_SESSION_EXCLUDE=1` they stay out of the sort as cluster 0 |
| 3 | session | fiber-session | -> fc_session | per-chunk over-clustering, linked across chunks; its end-of-run realign (`FK_SESSION_REALIGN`) |
| 4 | polish | fiber-polish `realign-topch: 2` | fc_session -> fc_polish | residual strip + pooled rkk, t-SNE islands, reverse-strip merge, each cluster realigned in memory on its two largest channels |
| 5 | clean | fiber-clean `junk: residue` | fc_polish -> fc_clean | core cut and quality value; cut-off spikes (a cluster per source), dirty and small clusters and the polish residue stay clusters, listed as doubtful (0.78.0) |
| 6 | merge | fiber-xcorr-merge | fc_clean -> fc_xcm | roll-shift cosine merge (after the clean); doubtful clusters are not merged |
| 7 | unmix | fiber-unmix `children: 1` | fc_xcm -> fc_unmix (+ fc_unmix_h `.clu/.clc/.clp`) | clusters 0 and 1 and the doubtful clusters explained on the `.fil` against the clean units; what nothing explains stays where it was; in the hierarchical copy each cut cluster is a child under the unit it was cut from |
| 8-11 | polish-pca, clean-pca, merge-pca, unmix-pca | fiber-polish-pca `realign-topch: 2`, then 5-7 | fc_session -> fc_ppca -> fc_ppca_clean -> fc_ppca_xcm -> fc_ppca_unmix (+ fc_ppca_unmix_h) | a BRANCH (0.79.1): steps 4-7 again with fiber-polish-pca `pca-finder: tsne, jobs: 0, island-margin: 0.7` (0.81.1/0.81.2: the t-SNE consensus on a local per-channel PCA space instead of the session features); compare fc_ppca_unmix_h with fc_unmix_h.  Last in the plan, so `--from polish-pca` runs it alone on a session whose main line has run.  Unmeasured |
| 12 | recluster | fiber-recluster (classic KiloKlustaKwik, `kk-max-iter: 80`) | fc_unmix -> fc_rc (`.clu/.clc/.clp`); fc_polish -> fc_rc in `fiber-kit.yaml` since 0.87.4 | **`fiber-kit.yaml` only** (0.87.1): Klusters' Recluster Against References on each cluster of 100-5,000 spikes (random overlapping references, unchanged by the sort); new clusters checked by windowed xcorr and folded into the good cluster they match; messy clusters grouped; collisions to a collision cluster; a child per recluster piece |
| 13 | merge-rc | fiber-xcorr-merge | fc_rc -> fc_rc_xcm (`.clu/.clc/.clp`) | **`fiber-kit.yaml` only** (0.87.1): a second xcorr merge; carries fc_rc's hierarchy |

**`fiber-kit.yaml` since 0.87.4 (a trial): session, polish, then recluster and an xcorr merge.**  Its plan runs
1-4, recluster on the polish output (fc_polish -> fc_rc), merge-rc (fc_rc -> fc_rc_xcm), then the PCA
branch 8-11 unchanged; there is no clean, no first merge and no unmix on the main line (0.87.3 had dropped
clean and unmix only).  `fk run <g> --from polish --to merge-rc` runs the main line without the branch.
The three steps are kept in the file, commented; to restore them, uncomment them and set recluster's
`in:` back to fc_unmix.  On 0312 g8 (stderiv_C5_D34) clean had left 473,219 spikes in doubtful clusters
(cut 220,101, dirty 127,545, the polish residue 123,555, small 2,018), and fiber-unmix (`--one-as
cluster`, the default) put every one-unit detection among them into one new cluster.  Now the polish
residue is an ordinary cluster: above recluster's `max-size`, a candidate of merge-rc.  Not measured
against a curation.  The other profiles keep the plan as in the table.

What is in the polish residue, and how much of it the clusters found could take back:
`python3 tools/residue_probe.py <base> <g> --method <m> --stage fc_polish` (read-only; per block,
spike-by-spike template matching against groups of equivalent clusters, with held-out kept spikes as
the positive control and the same spikes with their own group left out as the negative one).  On a
synthetic residue of the 0312 g8 slice it confidently assigned 73 % of kept spikes moved into it and
56 % of cluster 0's artifacts and flagged collisions, and 26-47 % of spikes whose own group was left
out: per-spike readmission cannot tell a spike of a cell without a cluster from a neighbor's.

No `fiber-realign` step: fiber-polish realigns each cluster in memory.  It needs the `.fil` (flag, unmix).
The knobs are each profile's own (the default profile takes fiber-kit-best.yaml's for these stages); the
plan as a whole has not been tuned: `plans/tune/collision-search.yaml`.  The plans below are kept,
commented, in the profiles.

The embedded plan of `fiber-kit-exp.yaml` from 0.60.0 to 0.71.24, in order:

| # | step | stage | in -> out | what |
|---|---|---|---|---|
| (opt) | flag-collisions | fiber-flag-collisions | -> the same mask (collisions as 2) | probable two-spike windows, from the off-spike energy of the `.spk` and from detections within half a window of each other; with `FK_SESSION_EXCLUDE=1` they stay out of every chunk and come out as cluster 0, where fiber-unmix explains them (docs/stages.md) |
| 1 | flag | fiber-flag-artifacts | -> artifact mask | acquisition artifacts from the unwhitened derivative, handed to fiber-session |
| 2 | session | fiber-session | -> fiber_session | per-chunk over-clustering (18-min chunks, 8-min overlap, method stderiv_C6_D34) |
| 3 | realign-1 | fiber-realign | fiber_session (in place) | |
| 4 | clean | **fiber-consensus** `quarantine-only: 1` | fiber_session -> fs_clean (+ fs_clean_qreview, .qrn) | quarantine contaminants to noise, hierarchy carried |
| 5 | realign-2 | fiber-realign | fs_clean (in place) | |
| 6 | cpos-clean | fiber-cpos | fs_clean | positions / templates from .spk.standard |
| 7 | psame-chunk | fiber-psame-merge `per-chunk: 1` | fs_clean -> fs_psc (+ .psame tsv) | P(same cell) merge **within each chunk** (no drift there), so the linker gets ~100 clusters per chunk instead of ~330 fragments (docs/methods.md "P(same cell)", Chunks) |
| 8 | link | fiber-anchor-link (`frag-layer: units`) | fs_psc -> exp_linked | cross-chunk link |
| 9 | realign-3 | fiber-realign | exp_linked (in place) | |
| 10 | merge | fiber-xcorr-merge | exp_linked -> exp_xcm | roll-shift cosine merge |
| 11 | psame | fiber-psame-merge | exp_xcm -> exp_psame (+ .psame tsv) | merge by a calibrated P(same cell) from history-conditioned cell models; + completeness at a purity cost; `FK_PSAME_CHUNK_AWARE: 1` for the purer chunk-local pair test |
| 12 | realign-final | fiber-realign | exp_psame (in place) | final re-extraction for curation |
| 13 | rdr | fiber-rdr | exp_psame -> `.rdr.<method>.<group>.exp_psame.tsv` | per-cluster contamination QC; flags only, no `.clu` |
| (opt) | fiber-lowmix | exp_final -> exp_lowmix (+ .lmx) | split low-amplitude mixture units; copies returned on a refractory allow, novel groups to noise (docs/methods.md "Low-amplitude mixtures") |
| (opt) | fiber-clean | any stage -> `<in>_clean` (flat `.clu` + `.clean.<method>.<g>.<out>.tsv`) | core cut per cluster (RAW `.spk.standard`) then the quality value of what is left: cut-off spikes (a cluster per source), dirty and too-small clusters stay clusters and are listed as doubtful (`--to-noise` for the old behavior); the step before fiber-unmix (docs/stages.md) |
| (opt) | fiber-autoclean | a sorted stage (+ `.clc/.clp`) -> `<in>_autoclean` (`.clu/.clc/.clp` + `.autoclean.<method>.<g>.<out>.tsv`) | the curator's clean-up of messy children: spikes with a zero channel to cluster 0; each child with a red quality value gets one core cut and one residual-outlier strip, the pieces as new children of the same cluster (`--pieces clusters`: new clusters, listed as doubtful); the second step of the cluster profile (docs/stages.md) |
| (opt) | fiber-sparse | a sorted stage (+ `.clc/.clp`) -> `<in>_sparse` (`.clu/.clc/.clp` + `.sparse.<method>.<g>.<out>.tsv`) | sparse high-amplitude units a sort swallowed: the large spikes unlike their cluster are grouped by shape alone, each group grows along a line in amplitude on its strongest channels, and each unit that passes the gates is a new cluster; besides sparse cells it splits off groups of odd spikes (docs/stages.md); in no profile |
| (opt) | fiber-autosort | a sorted stage (+ `.clc/.clp`) -> `<in>_autosort` (`.clu/.clc/.clp` + `.autosort.<method>.<g>.<out>.tsv`) | small fragments grouped by their median waveforms: each realigned to its own median and pruned, merged greedily while they agree on the deepest channels (relative difference < `FK_AUTOSORT_THR`), a channel outside that differs vetoes; each group under its smallest id, the .clc kept (docs/stages.md); the last step of the `cluster` profile, after fiber-lowmix (0.139.0) |
| (opt) | fiber-overlap-merge | a sorted stage that kept fiber-cluster's rows (+ `.clc/.clp`), fiber-cluster's band-overlap record (`--overlap-record 1`) and, when there are any, the sort's `fk-cpos` -> `<in>_overlap` (`.clu/.clc/.clp` + `.overlap_merge.<method>.<g>.<out>.tsv`) | fiber-cluster's time chunks joined, inside each and then one to one (0.165.0); without chunks, the clusters a cluster of a lower band held together, merged where they sit at one place, have one shape and no refractory conflict (docs/stages.md); in the `cluster-morpho` profile after fiber-lowmix, the record deleted after (0.159.0) |
| (opt) | fiber-place-collided | the final sort of a `fiber-cluster` run (+ `.clc/.clp`) and the raw waveforms -> `<in>_placed` (`.clu/.clc/.clp` + `.place_collided.<method>.<g>.<out>.tsv`; the stage's `.eap` with the group's `.tcl`, and its `.spkc` per waveform space) | the collided spikes `fiber-cluster` set aside in the reserved cluster 16777215 (`--collided 1`): each fitted as a unit plus a partner at a lag and given to the unit; those that fit none stay there.  The pairs are the stage's collision record: in the `.eap` a placed spike names its unit and its partner at the lag, and the `.spkc` holds it with the partner taken off |
| (opt) | fiber-cells | the sort of `fiber-place-collided` with its children (`.clc/.clp`), its `.eap`, the raw waveforms and the drift table `FK_CELLS_DRIFT` names -> `<in>_cells` (`.clu/.clc/.clp`, `.eap`, `.cells.<method>.<g>.<out>.tsv`) | the cells built from the children, the pure ones first: inside each cluster, then across clusters, by shape at the same time and drift position and by the spike timing; whole children only |
| (opt) | fiber-divide | the sort of `fiber-cells` with its children (`.clc/.clp`), its `.eap`, the `.spkc` `FK_DIVIDE_SPKC` names, the raw waveforms and the drift table `FK_DIVIDE_DRIFT` names -> `<in>_divided` (`.clu/.clc/.clp`, `.eap`, `.divide.<method>.<g>.<out>.tsv`) | the look-alike units inside each parent taken apart, by features made from that parent alone along the drift; then the children moved to the parent whose children they are linked to |
| (opt) | fiber-sift | the sort of `fiber-place-collided` (+ `.clc/.clp`), its `.eap`, and the raw waveforms -> `<in>_sifted` (`.clu/.clc/.clp` + the stage's `.eap` and `.spkc`, `.sift.<method>.<g>.<out>.tsv`) | the noisy spikes of the units (collided ones, small, wide or odd children) sorted one by one among a unit and its look-alikes, a second spike taken off first; the children tidied; in the `cluster-gates` profile between `fiber-place-collided` and `fiber-collide` (0.190.1) |
| (opt) | fiber-collide | the final sort (+ `.clc`), its `.eap` when there is one, and the raw waveforms -> `<in>_coll` (`.clu/.clc/.clp` + the stage's `.eap` and `.spkc`, `.collide.<method>.<g>.<out>.tsv`, `.mislabeled.<method>.<g>.<out>.tsv`) | the second spikes inside the units, down to a lag of 0: every spike fitted as its unit's children near in time plus another cell's spike; the pairs join the ones `fiber-place-collided` wrote; a cluster that is two units firing together goes to the larger one (0.188.0); the last sorting step of the `cluster-gates` profile (0.187.1) |
| (opt) | fiber-recluster | any stage -> `<in>_recluster` (`.clu/.clc/.clp` + `.recluster.<method>.<g>.<out>.tsv`) | Klusters' Recluster Against References per cluster, in rounds: KlustaKwik on the cluster pooled with random good clusters that overlap it (they come out unchanged); its largest piece stays, each new cluster is checked by a windowed waveform xcorr -- joins its own cluster, is folded into a good existing one after the checks (`--no-fold`: reported), or goes round again (docs/stages.md) |
| (opt) | fiber-morpho-localize | a sorted stage (+ `.clc`) and a morphology package -> `<base>.fk-cpos.<method>.<g>.<in>` (+ `.morpho-audit.<method>.<g>.<in>.tsv`, `.morpho-table.<g>.npz`); no `.clu` | a position per cluster and atom from a package of reconstructions held to its contract, shape and size together ([morphology.md](morphology.md)) |
| (opt) | fiber-morpho-pack | the same stage and its `fk-cpos` -> `.morpho-pack.<method>.<g>.<in>.tsv` (+ `.morpho-cells…tsv`, `.morpho-pack…npz`, `.morpho-src.<g>.*.npz`); no `.clu` | the layer packed with cells around the sorted units: how many cells are missing at each noise level |
| (opt) | fiber-morpho-drift | a sorted stage and its `fk-cpos` -> `.morpho-drift.<method>.<g>.<in>.tsv`; no `.clu` | the shank's drift along its axis from the placed units, several timescales combined (docs/morphology.md); `fiber-autosort --drift <in>` reads it; in the `cluster-morpho` profile (0.140.0) |
| (opt) | fiber-pursue | a sorted stage (+ `.clc/.clp`), the group's `.res` and the continuous `.fil` -> `<in>_pursue`, an added-rows stage (`.clu/.clc/.clp`, `.addrows.<g>.<out>`, `.resadd/.spkadd/.fetadd`, `.pursue.<method>.<g>.<out>.tsv`) | the spikes the detector missed: each cluster's median waveform in each time chunk searched in the `.fil`, a cut-off per cluster tested on reversed templates and the refractory period; Klusters opens the stage, no fiber-kit stage reads it (docs/stages.md); the last step of the `cluster-morpho` profile (0.163.0) |
| (opt) | fiber-partner-rows | a sorted stage with an `.eap` (its own rows or added ones) and the continuous `.fil` -> `<in>_rows`, an added-rows stage (`.clu/.clc/.clp`, `.addrows.<g>.<out>`, `.resadd/.spkadd/.fetadd`, `.eap`, `.spkc`, `.partner_rows.<method>.<g>.<out>.tsv`) | the collision rows' second spikes that stand apart from their row become rows: cut at their own peak, tested against the unit's clean spikes, to the named unit as one new child or to one cluster no unit explains; `fiber-cells`, `fiber-divide`, `fiber-sift` and `fiber-collide` read the stage |
| (opt) | fiber-unmix | a cleaned stage -> `<in>_unmix` (flat `.clu` + `.unmix.<method>.<g>.<out>.tsv` + `.eap` + sparse `.spkc`) | explain the NOISE cluster's detections on the `.fil` by the kept units of their time block: one unit / collision / shadow leave the noise, partial / unexplained stay for the next sort; needs the `.fil`; reserved clusters skipped by the stage (docs/stages.md) |
| (opt) | fiber-cnn | a cleaned stage -> `<in>_cnn` (flat `.clu` + `.cnn.<method>.<g>.<out>.*.tsv` tables) | the question of fiber-unmix answered by a small net trained per time block on the kept units' clean spikes, checked by the residual; needs `fiber-kit[cnn]` (JAX) |
| (opt) | fiber-rounds | round 2's signal base -> `.r1` (assign) or round 1's base `.rounds` (merge) | cleaning rounds with neurosuite-3: each spike round 2 found is given to one of round 1's curated units when the unit explains it (fiber-cnn's net or the nearest template, residual bound, refractory and cap guards); then both curated rounds as one sort. The `rounds` profile runs it alone (`FK_ROUNDS_*`; [stages.md](stages.md), `fiber-rounds`) |
| (exp) | fiber-polish | fiber_session -> fs_polish (flat `.clu`) | a BRANCH of the exp plan: residual strip + pooled full-dimensional rkk, small-leaf t-SNE islands, reverse-strip merge; compare with exp_psame (untuned, `FK_POLISH_*`) |
| (opt) | fiber-polish-pca | fiber_session -> fiber_session_polish_pca (flat `.clu`) | fiber-polish with the island pass found by a local per-channel PCA (2 per channel) + rkk per leaf instead of t-SNE; a drop-in for the `polish` step (`FK_POLISH_*`, `FK_POLISH_PCA_*`; unmeasured) |
| (opt) | fiber-cluster | (no input) -> fc_cluster (`.clu/.clc/.clp` + `.cluster_tree.<method>.<g>.<out>.tsv`) | an alternative to fiber-session and the steps after it: 4 overlapping energy bands sorted top-down, clean clusters locked, the last band assigned, incoherent leaves to the noise (`--dump-coh 0.6`); the merge history as children (0.103.0; claude/fiber-cluster-proto-2026-12-07); since 0.111.0 the artifacts (a channel at or near zero) are taken out before the sort and each band's messy components are cleaned before the joins (docs/stages.md); since 0.112.0 the mixture runs on hybrid features (standard + stderivex, the 24 with the highest residual variance) when the session has the stderiv `.spk` and both `.pca`, and the lowest band is realigned in the raw windows (`--realign all`: the bands above too, in the stderiv windows) |
| (opt) | fiber-manifold | exp_final -> exp_final_manifold (.clc/.clp + `.fet.manifold.<g>` + .mft) | refine a unit's children from the field manifold of its off-spike channels, in sliding windows; moves no spike between units ("Refining a unit", below) |

Run it with `FK_CONFIG=fiber-kit-exp.yaml fiber-pipeline <elec>`.  The yaml pins the method token
(`FK_REALIGN_VARIANT: stderiv_C5_D34`, the reference session's lag feature space -- inference never
picks a `_D` alias) and the consensus `.res` (`FK_CONSENSUS_RES_VARIANT: stderiv_S3`; the other stages
resolve the one shared `.res`, so that must be the only copy).  Needs `pip install fiber-kit[consensus]`.

Inside fiber-consensus, per chunk (`--chunk-min`, default the session's 12 min):

1. envelope per input unit (collision-robust, spike-free noise floor) -> envelope d' -> neighbourhoods
   by average linkage at d' < 12 (no size cap by default; neighbourhoods under 300 spikes skipped);
2. per neighborhood: 40 t-SNE runs of a random 70 % of its z-scored `.fet` rows (parallel workers)
   -> 15 nearest 2-D neighbors per run -> co-neighbour graph (P >= 0.1) -> Louvain communities;
3. envelope per community -> merge into cells at envelope d' < 7 with two cannot-links: merge
   inflation > 0.1, and refractory (trains coincide within (0.6, 1.5] ms at chance, >= 3 expected);
4. envelope refitted on the cells, with partners: collision flag, bump score, residual energy;
   within-cell robust z; perimeter rank over the runs; switch rate;
5. quarantine = collision OR (perimeter rank >= 0.8 AND residual or bump z >= 2) (switch opt-in);
6. watershed categories of the quarantine on 5 full maps: island / own-rim / other-cell;
7. output: quarantine-only -> input labels, quarantine to noise, review stage; merge mode -> each cell
   keeps the input id holding most of its kept spikes, island and rim clusters per neighborhood.

**Merge mode** (`quarantine-only: 0`, the stage default) stays available for a late review pass on
`.exp_final` (`fiber-pipeline <elec> fiber-consensus`): its cells become the units and both quarantine
clusters are kept in the `.clu`.

`fiber-envelope --merge 7` (envelope d' merge with the inflation and refractory cannot-links) is a
standalone alternative to intrachunk's merge; it is not in the plan.

## The cluster-gates plan

The plan of the `cluster-gates` profile (`src/fiber_kit/fiber-kit-cluster-gates.yaml`, whose comments
say what each knob was measured on) sorts a group from its waveforms without `fiber-session`: it
cuts tight first clusters in time chunks, joins them with each gate used once, and then works on
the finished units' children.  It is the plan of neurosuite-3's presets *Two cleaning rounds with
the cluster-gates sort* and *A new fiber-kit sort of the spikes already detected*.

| step | stage | writes | what it is for |
|---|---|---|---|
| cluster | `fiber-cluster` | `fc_cluster` | CUT: tight first clusters in energy bands, in 30-min chunks sharing 10; the collided spikes set aside in the reserved cluster |
| autoclean, sparse, lowmix | `fiber-autoclean`, `fiber-sparse`, `fiber-lowmix` | `fc_cluster_autoclean`, `_sparse`, `_lowmix` | CUT: the clean-up of messy children (core cut, residual-outlier strip); sparse large units a cluster swallowed split off; low-amplitude units that are mixtures of sources split (needs the continuous `.fil`) |
| overlap | `fiber-overlap-merge` | `fc_cluster_lowmix_overlap` | JOIN: the clusters of one cell inside a chunk, then chunk to chunk one to one |
| morpho, drift | `fiber-morpho-localize`, `fiber-morpho-drift` | tables, no `.clu` | the units' places and the shank's drift (skipped without a morphology package) |
| autosort | `fiber-autosort` | `fc_cluster_lowmix_overlap_autosort` | JOIN: small fragments whose medians agree |
| xcorr | `fiber-xcorr-merge` | `fc_cluster_merged` | JOIN: the near-identical at a shift |
| place | `fiber-place-collided` | `fc_cluster_placed` | PLACE: the collided spikes to finished units, each fitted as two cells |
| cells | `fiber-cells` | `fc_cluster_cells` | CELLS: the cells built from the children, the pure ones first, across clusters |
| divide | `fiber-divide` | `fc_cluster_divided` | PART: look-alike units inside a parent taken apart; children moved to the parent they follow |
| sift | `fiber-sift` | `fc_cluster_sifted` | SIFT: the noisy children sorted spike by spike; the children tidied |
| collide | `fiber-collide` | `fc_cluster_final` | MARK: the second spikes inside the units; clusters that are two units firing together; the reserved spikes given back |
| morpho_final, drift_final, pack | `fiber-morpho-*` | tables | the places and the drift once more, from the finished cells |
| pursue | `fiber-pursue` | `fc_cluster_pursued` | GROW: the spikes the detector missed become rows, each cluster's as one new child |
| rows | `fiber-partner-rows` | `fc_cluster_grown` | GROW: the collision rows' second spikes that stand apart become rows; a partner that is not there is no longer named |
| cells_2, divide_2, sift_2 | `fiber-cells`, `fiber-divide`, `fiber-sift` | `fc_cluster_grown_cells`, `_divided`, `_sifted` | the cells judged once more, with the new rows as children of their own |
| collide_2 | `fiber-collide` | `fc_cluster_grown_final` | MARK once more, on all rows |

`fc_cluster_grown_final` is the profile's sort and the stage to curate.  From `fc_cluster_pursued` on the stages
hold more rows than the group's files (added-rows stages, [files](files.md)): Klusters opens them, and of
fiber-kit's stages `fiber-partner-rows`, `fiber-cells`, `fiber-divide`, `fiber-sift` and `fiber-collide` read them.

`fc_cluster_final` is the sort before that, on the group's own rows.  It is the one every other stage reads, the
morphology steps included, and the one neurosuite-3's `ndm_stripdat` and `fiber-rounds` read: **in a cleaning round,
curate `fc_cluster_final`**.  The lineage record (`fiber-pcatree`) notes nothing for a step whose input and output
hold different rows.

```
fk run 6 --profile cluster-gates                       # the whole plan on group 6
fk run 6 --profile cluster-gates --prefix r2_ -n       # the commands of a second run beside the first (r2_fc_cluster_final), not run
fk run 6 --profile cluster-gates --lineage e           # on the session's -e recording
fk status 6                                            # each step: done / stale / missing
```

How each of these stages decides, as formulas and pseudocode: [research/appendix-algorithms.md](research/appendix-algorithms.md).
What its limits were tested on: [research/journal-2026-12.md](research/journal-2026-12.md).

## Alternative linkers

Instead of `intrachunk → link`, you can link the over-split `fiber_session` output directly:

- **`fiber-backbone-link`** — links fragments across chunks on the *invariant backbone* channels by
  the energy-scaled median±σ **band overlap** (`fiber_geometry.band_overlap`), mutual-NN across
  adjacent chunks, gated by the Omlor–Giese warp veto, **starting from the high-SNR clusters**.  It
  needs only the `fiber_session` `.clu` + the standard `.spk` (no refine / intrachunk / cpos).
- **`fiber-xcorr-merge`** — a confidence-ordered agglomeration that fuses near-identical clusters by
  the Klusters shift cosine -- since 0.87.6 under Klusters' Hamming correlation window (±`FK_XCM_WINDOW_MS`
  0.3 ms around the peak) over non-circular shifts of up to ±`FK_XCM_SHIFT` (6) samples; `FK_XCM_WINDOW_MS 0`
  is the former full-window cosine over circular `np.roll` shifts -- **re-aligning after each
  merge**, gated by the refractory cross-correlogram and (by default) the band-overlap co-gate.  Run
  it after `fiber-backbone-link`.

- **`fiber-residual-merge`** — the same agglomeration with a different score: a pair fuses when
  each cluster's **residual strip keeps the other's spikes** (the share of spikes inside the other
  cluster's gain-free on- / off-channel tails, the minimum of the two directions, judged under the
  cleaner cluster's tails), **re-templating after each merge**, gated by the same refractory
  cross-correlogram.  It reads and writes what `fiber-xcorr-merge` does (`.clu`, the `.clc`/`.clp`
  hierarchy, the drift table) and takes its place in a plan; it adds a `.rsm` table of every pair
  at or above the threshold.  It compares at the stored alignment, so run it after a
  `fiber-realign`.

A ready multi-pass plan chains them: `backbone-link → xcorr-merge → backbone-link → xcorr-merge`
(`plans/09-backbone-xcorr.yaml`).

## Matching methods (what "band matching" means)

The **default shape criterion** across the merge/link stages is the energy-scaled median±σ **band
overlap**: each cluster is summarized by a per-sample `[median ± zσ]` band on the compared channels;
two clusters match when the per-sample interval-IoU of their bands is high.  The band is normalized to
unit energy over the compared window because spike-to-spike variance scales with waveform energy, so a
big waveform does not get an unfairly wide band.  See [methods.md](methods.md).

- `fiber-backbone-link` uses it as its primary criterion, on the **invariant channels** (where it is
  strongest).
- `fiber-intrachunk` uses it as the shape gate (`--gate band`, the default) on the full footprint,
  alongside the inter-channel offset and depth gates.
- `fiber-xcorr-merge` uses it as a co-gate (`--band-thr`, default 0.5) on top of the roll-shift cosine.

Set `--gate cfiber` / `--band-thr 0` (or `FK_INTRA_GATE` / `FK_XCM_BAND_THR`) to fall back to the older
cosine/descriptor criteria.

## Running it

`fiber-pipeline` (a shell wrapper installed on PATH; also runnable as `scripts/fiber-pipeline`) drives
the stages.  `<elec>` is the group; `$FK_DIR`/`$FK_SESS` locate the session (default `$PWD` / basename).
The session may be flat or in the `units` databank layout (neurosuite-3 `databank.md`). Either
way the stages are given the session's base, and `neuro_io` finds the group's directory
(`layout_base`). A layout this fiber-kit does not know stops the run before anything is written.

```
fiber-pipeline 5                       # whole pipeline (embedded plan if $FK_CONFIG has one, else canonical stages)
fiber-pipeline 5 all                   # same as bare
fiber-pipeline 5 fiber-session         # ONE stage (overrides the embedded plan)
fiber-pipeline 5 fiber-intrachunk --gate cfiber   # one stage with argument overrides
fiber-pipeline 5 --plan plans/09-backbone-xcorr.yaml   # a custom, reorderable, repeatable step plan
fiber-pipeline 5 --dry-run …           # print the stage commands instead of running them
fiber-pipeline -l                      # list stages
fk set config --profile best           # write the tuned profile as ./fiber-kit.yaml (base | exp | best, or a path)
fk list profiles                       # the shipped profiles, their descriptions, and which one ./fiber-kit.yaml is (= fk list config)
fk list                                # list the plan's steps by their unique names
fk run 5                               # the whole plan (same as fiber-pipeline 5)
fk run 5 --session <sub> --final-clu <sub>.clu.5   # the plan on a sub-session (see "Reclustering a selection")
fk run 5 --prefix test1_               # the plan with test1_ before every tag it writes: test1_fc_session ... test1_fc_rc_xcm
fk list --prefix test1_                # the steps with the tags such a run uses
fk ls                                  # the stages of each group: spikes, clusters, tree, age, the curated one (*)
fk copy fc_cluster fc_mine -g 7        # the fc_cluster triplet (its per-row files and collision record) as stage fc_mine
fk diff fc_cluster fc_cluster_lowmix -g 7   # kept / merged / split / to noise, ARI
fk clean fc_test -g 7                  # delete a stage's files, reports included (asks first)
fk upgrade -n                          # .npz files from before 0.156.0 that hold pickles; without -n: rewritten
fk autosort <session> 7 --in fc_cluster_lowmix   # any stage as fk <stage> (= fiber-autosort ...)
fk help [topic]                        # fk's subcommands and the stages; the help of one
fk status 7                            # each plan step of group 7: done / stale / missing, and where to go on
fk knob autosort_thr                   # what a knob does, its value in each profile and here, who reads it
fk version                             # fiber-kit, the runner, the contract with neurosuite-3, the CLI lexicon
fk list stages -g 7 --json             # every listing, status and doctor takes --json
fk doctor                              # versions, runner, packages, KlustaKwik, GPU, Klusters plugin, completion
fk install completion                  # tab completion for fk and every fiber-* command (bash, zsh, PowerShell; see below)
fiber-pipeline 5 fiber-realign-2       # run ONE plan step (its plan in/out/params)
fiber-pipeline 5 --from fiber-cpos-2   # the plan from that step on (--to <step> ends a span)
```

**Exit status and messages** (0.151.0): every command exits 0 when it is done, 1 when it fails while
running, and 2 for a wrong command line (argparse's own errors, `ap.error`, and `fiber_kit.usage.UsageError`
for a combination of options the parser cannot see), as the shared command-line lexicon says. A message
that stops a command starts with its name: `fiber-realign: --recut writes, --check does not: pick one`,
`fiber-morpho pack: --match is N@K` (test_usage_errors checks the source for the older `[tag]`,
`▸ fiber-x ·` and `fiber-x …` forms).

**Tab completion** (0.141.0; `fk install completion` since 0.147.0, before it `fk completion install`,
which still works with a note): `fk install completion` writes a script for the login shell (bash:
`~/.local/share/bash-completion/completions/fk` and a link per command; zsh: `~/.zfunc/_fk` and the
`fpath` line in `~/.zshrc` before compinit; macOS: bash 3.2 (a line in `~/.bash_profile`) or zsh;
PowerShell (Windows 5.1 and 7, pwsh elsewhere, since 0.146.0): `%LOCALAPPDATA%\cli-lexicon\completions\fk.ps1`
and a line loading it in the profile PowerShell names); `fk completion bash|zsh|powershell` prints it
instead (`eval "$(fk completion bash)"`). The script is generated from the commands' own parsers, so it
knows every command, subcommand, option and choice of the fiber-kit that made it: run
`fk install completion` again after an update. In bash and zsh a tab runs no Python; PowerShell's script
runs cli-lexicon's lookup in the Python that made it, with the values from `completion_values.py` (the
same rules in Python, loaded without the fiber_kit package). The values come from the
session folder (the folder of `--session`, `--base` or the session argument on the line, else the
current one): electrode groups (from `.res` / `.clu` names and `units/probe_*/spk_group_*`), session
bases (`<base>.yaml`), methods before the group and stage tags after it (from the `.clu` names;
backups and tables left out), the plan's step ids, names and once-run stages (from `--plan`,
`--config`, `$FK_CONFIG`, the config named on the line, `./fiber-kit.yaml`, else the folder's only
`<session>.fk.<name>.yaml`), the profiles and the folder's configs, and for `fk run` every `--FK_` knob.

**Keeping runs apart: `--prefix P`** (`fk run`, `fiber-pipeline`; plans only) puts P before every stage tag
the plan writes -- each step's `out:`, and each `in:` / `units:` / `cpos:` / `drift:` that names one -- so
`fk run 8 --prefix test1_` writes `test1_fc_session`, `test1_fc_polish`, ... `test1_fc_rc_xcm`: their `.clu/.clc/.clp`,
reports, doubtful lists and `.eap` stay apart from an unprefixed run's.  A tag no step of the plan writes (a curated
stage, an earlier run's output) keeps its name, so a prefixed run can start from it.  Shared between runs
still: the artifact mask (the flag steps) and the `.res` / `.spk` / `.fet` that fiber-session's end-of-run realign
(`FK_SESSION_REALIGN`, on by default) rewrites in place -- for runs that must not see each other's realign, use
separate session folders or `FK_SESSION_REALIGN=off`.
The settings that name a stage of the plan (`FK_OVERLAP_FROM`, `FK_AUTOSORT_DRIFT`) follow the prefix too (0.190.2), and the run says so.

**Dispatch precedence:** `--plan <file>` wins; otherwise a `pipeline:` section embedded in
`$FK_CONFIG` runs **only when no stage is named** (bare or `all`); naming stage(s) runs exactly those.

A **plan** is a yaml list of steps, each `{stage, in, out, units?, spk?, params?}`; a stage may repeat
with different tags.  `params:` map to that stage's CLI flags (`key: val` → `--key val`,
`key: true` → bare `--flag`).  Edit plans by hand, from `plans/TEMPLATE-all-stages.yaml` (a menu of
every stage and its parameters), or with the GUI editor `fiber-plan-edit` (the knobs have their own form editor, `fiber-config-edit`: see config.md); lint them with
`fiber-plan-lint`.

**Preflight.**  Before step 1, fiber-pipeline checks that every selected step's inputs -- `in:`, `units:`,
`cpos:`, `drift:` -- are written by an earlier selected step or are already on disk (any method token).
For each one that is not, it names the step, the tag and where its writer is: a later step ("move it
before step N"), a step that is not selected, or none.  Then it stops without running anything (exit 2),
instead of failing at that step after hours of the steps before it.  `--dry-run` prints the same and
carries on.

### Step names

A plan may run a stage several times (`fiber-kit-exp.yaml` runs `fiber-realign` and `fiber-cpos` twice
each), so every step has a unique id, `<stage>-<k>` -- its k-th run of that stage in plan order:
`fiber-realign-1`, `fiber-realign-2`.  A step may also carry its own `name:` (letters, digits, `.`, `_`,
`-`; unique; not another step's id), a stable alias that survives reordering, which the positional id
does not.  `fk list` prints them:

```
$ fk list                       # the plan fiber-pipeline would run ($FK_CONFIG's, or --plan <file>)
#   step                   name           in             out            flags
1   fiber-session-1        session        -              fiber_session
2   fiber-consensus-1      clean          fiber_session  fs_clean       --quarantine-only 1
3   fiber-cpos-1           cpos-clean     fs_clean       fs_clean       spk=standard
4   fiber-intrachunk-1     chunk          fs_clean       exp_chunk
5   fiber-realign-1        realign-chunk  exp_chunk      -
...
10  fiber-realign-2        realign-final  exp_final      -
```

A step is selected by its id, its name, its 1-based position, or -- when the stage runs once -- the bare
stage name; ranges `A..B` (either end open) and comma lists work too:

```
fiber-pipeline 5 realign-chunk                       # positional step names (plan mode)
fiber-pipeline 5 --step fiber-consensus-1 --step 7   # --step, repeatable
fiber-pipeline 5 --from fiber-anchor-link-1          # to the end of the plan
fk run 5 fiber-cpos-1..fiber-realign-2 --dry-run     # the same through fk
fk run 5                                             # the whole plan, as fiber-pipeline 5
fk run 5 --from fiber-cpos-2 --to fiber-realign-2    # a span
```

Selected steps run in plan order with their plan tags and params; the plan's bookkeeping still sees every
step, so a `fiber-link` run alone reads the units its plan's `fiber-intrachunk` emitted.  The steps come
from `--plan`, else from the `pipeline:` section of `$FK_CONFIG`.  A bare stage name that runs more than
once is refused with its ids; on the command line a bare KNOWN stage name (`fiber-pipeline 5
fiber-realign`) keeps its old meaning -- that stage stand-alone with the pipeline defaults, not a plan step.

## Chunk runs

`FK_CHUNKS` (in `$FK_CONFIG`, the environment, or `--chunks` on a stage) runs the pipeline on
some chunks only, e.g. `FK_CHUNKS: "14-16"`.  Chunks are fiber-session's own:
`FK_SESSION_CHUNK_MIN` minutes long, counted from the first spike, numbered from 0.  fiber-session's
log numbers them from 1.

* Each stage still writes one label per spike of the shared `.res`.  Every spike of a chunk it did
  not run goes to that chunk's **reserved cluster**, `16777116 + chunk`.  These are the top 100 ids
  (2^24-100 .. 2^24-1), the highest Klusters holds exactly.  So the output opens in Klusters, and the
  reserved clusters show what was left out.
* The int32 header of a `.clu`/`.clc` is its number of distinct ids (of a `.clp`, its number of entries),
  as Klusters writes it.  Klusters refuses a header above 65536.  0.56.0-0.57.2 wrote the highest id + 1,
  about 16.8 million once a reserved id is in the file, so Klusters refused every output of a chunk run
  ("Invalid or missing .clu header (nClusters=16777136)").  `fiber-clu-header FILE...` repairs such files
  in place: it rewrites the 4 header bytes and leaves the ids alone; `--check` only reports.
* Reserved clusters are not sorted.  They are never merged, split, realigned, scored or flagged, and
  `fiber-rounds` gives them no spike of the next cleaning round (0.186.1).  Every
  id allocator skips the block: `fiber_chunks.next_free_id` here, and `highestClusterId()` in
  Klusters (neurosuite-3 0889).  So new clusters are always numbered below it.  The two sides'
  constants are checked by `test_shared_contract` when `NS3_ROOT` is set.
* Stages that support it natively (`--chunks`): fiber-flag-artifacts, fiber-session, fiber-xcorr-merge, fiber-residual-merge,
  fiber-realign, fiber-rdr.
* Stages that only relabel spikes run **shielded** by fiber-pipeline: fiber-cpos, fiber-intrachunk,
  fiber-link, fiber-anchor-link, fiber-backbone-link, fiber-consensus, fiber-lowmix, fiber-manifold,
  fiber-polish, fiber-polish-pca, fiber-peel, fiber-refit.  Before the stage, `fiber_chunks shield` sets the not-computed chunks' spikes to 0 in the
  step's input `.clu` (their atoms to 0 in the `.clc`), the artifact bin every stage leaves out of its units,
  and saves the input beside it (`<file>.chunkshield`).  After the stage, `unshield` puts those spikes back
  into their reserved clusters in the `.clu` the stage wrote (in the `.clc`/`.clp`, as one atom per chunk
  under the reserved id), and restores the input byte for byte.  A stage that fails still has its input
  restored (an EXIT trap), and a run killed in between is undone by the next shield.  The step's in/out tags
  are the plan's `in:`/`out:`; a `--clu-stage`/`--out-stage` override in `params:` is not followed.
* fiber-refine (its dedup changes the spike set) and fiber-stochastic (its own chunking) refuse to run while
  `FK_CHUNKS` is set.
* fiber-session's hierarchy (`.clp`) gives each left-out chunk one atom, whose parent is the reserved id.
* At most 99 chunks can be reserved (0-98).  For a longer session, lengthen `FK_SESSION_CHUNK_MIN`.
* The last id of the block, 16777215 (R99 in Klusters), is no chunk's: `fiber-cluster` puts its collided
  spikes there until `fiber-place-collided` gives them to their units.

## Reclustering a selection (sub-sessions)

A plan runs on the spikes of chosen clusters -- what Klusters' *Recluster with fiber-kit* does on the
selected clusters or atoms -- by running on a **sub-session**: those spikes as a session of their own,
in the session's directory, under a base of its own (`<base>--<ids>--<date>`).  Nothing in the stages
changes; the files are a row subset.

```bash
fk subsession export <base> <group> --clu <base>.clu.<v>.<g>.<tag> --clusters 12 15 33 --out <sub>
fk run <group> --session <sub> --final-clu <sub>.clu.<group>      # the plan of ./fiber-kit.yaml
fk subsession clean <sub>                                        # remove it and everything it wrote
```

| file | what |
|---|---|
| `<sub>.res[.<v>].<g>` | the selected spikes' times, a row subset of every `.res` of the group; ABSOLUTE times, so the real recording stays valid for them |
| `<sub>.spk.<v>.<g>`, `<sub>.fet.<v>.<g>` | row subsets of every waveform / feature variant on disk |
| `<sub>.clu.<v>.<g>[.<tag>]` | the SEED: the selected spikes' current ids (a plan step with `in:` can start from the curation) |
| `<sub>.yaml` / `.yml` | copies of the parameter files (geometry, rate, `sdiffPairs`) |
| `<sub>.fil`, `.dat`, `.nst.<v>.<g>`, `.pca.<v>.<g>`, `.eap.*`, `.tcl.*` | **symlinks** to the session's: `fiber-realign --reextract`, deconv, the consensus envelope and refeaturize read the real recording; nothing large is copied |

In a session whose YAML names the `units` databank layout (neurosuite-3
`doc/ndmanager-plugins/formats/databank.md`: each group's files in
`units/probe_<id+1>/spk_group_<g>/`), the export reads the group's files from its directory. The
sub-session is still flat, all its files beside its YAML, so the YAML copy says
`databank: {layout: flat, version: 1}`.

**From Klusters** this is *Recluster → Recluster with fiber-kit* (`Shift+Q`), or `Shift+R`
with fiber-kit as the active engine, through the `fiber-kit-recluster` plugin.  `fk install
klusters-plugin` installs two files in Klusters' plugin directory
(`~/.local/share/neurosuite-3/klusters/plugins/descriptions/`):

- `fiber-kit-recluster.yaml` -- the descriptor (YAML; Klusters reads no XML descriptor since
  neurosuite-3 2026-11-30, and `fk install` removes the `.xml` an older fiber-kit installed): a
  Klusters `recluster` plugin whose `command` is
  `fk run %group --session %base --final-clu %final %params`, with the parameters `profile`,
  `config`, `plan`, `method` (default `%variant`: the open clustering's), edited in Klusters'
  *Preferences → Plugins* and the run dialog;
- `fiber-kit-klusters.yaml` -- **the configuration the plugin runs with, whatever session is open**: the
  `klusters` profile (the `best` profile made session-agnostic for a sub-session: every chunk, no
  resume, no fixed variant, no QC report), which the descriptor's `config` parameter points at.  A
  recluster runs on a subset of spikes in any session, so its configuration cannot be the session
  folder's `fiber-kit.yaml`; **edit this installed copy** to change what Klusters runs (a later
  `fk install` keeps an edited copy; `--force` restores the shipped one).

Any other sorter plugs in the same way: a descriptor of kind `recluster` receives the sub-session and
delivers the `.clu` named by `%final` (neurosuite-3 `src/klusters/docs/PLUGIN_API.md`).  `fk run
--profile <name>` / `--config <file>` run with that config instead of the session folder's.

The rows are in time order (ascending spike index), the same in every file, so the sub-session's `.res`
is sorted and the final `.clu` maps back to the selection by position.  Stages relabel spikes and never
drop one, so `--final-clu` delivers exactly one id per selected spike; `--final-clu` copies the run's
last `.clu` (the plan's last step with an `out:`, or the last canonical stage) -- and its `.clc`/`.clp`
when the stage wrote a hierarchy -- to the given path, which is how a caller that does not know the plan's
tags reads the result back.  `--session <base>` is the CLI spelling of `FK_DIR`/`FK_SESS`.  The realigned
`.res` of the sub-session is not written back to the session (Klusters realigns the new clusters itself);
`fiber_subsession.export()` is the reference implementation of the files Klusters writes.

## Refining a unit: the field manifold of its off-spike channels

A unit's own template explains its strong channels; the channels it has little power on still carry
the fields of neighboring cells that fired within the window (before, with or after the spike) and
its own far field -- small, phasic, oscillatory events the per-channel PCA features give no budget to,
yet frequent enough to make clear structure in a dense cluster.  `fiber-manifold` fits that structure
per spike, A·g((t−τ)/w)·exp(−|ch−p|/λ) on the off-spike channels (a noise-whitened matched filter;
docs/stages.md), in **sliding windows** (`FK_MANIFOLD_WINDOW_MIN` every `FK_MANIFOLD_STEP_MIN`), each
window with its own template so the unit's drift is followed, and writes

- `.clc`/`.clp` at `<stage>_manifold`: the unit's children = time bin × class (plain | position bin ×
  before / coincident / after), at most `FK_MANIFOLD_MAX_CHILDREN`; every other unit keeps its atoms;
  the `.clu` is unchanged -- **no spike moves between units**;
- `.fet.manifold.<g>`: snr×100 | lag_µs | position×100 | decay×100 | amplitude | window | class |
  isi_flag | amp_dom | time -- a feature space Klusters lists under *Space*, so the manifold can be
  looked at (lag against position, amplitude against window) and lassoed like any other;
- `.mft.<method>.<g>.<tag>.tsv`: the children and the per-window table.

```bash
fk run 6 --profile klusters-manifold --FK_MANIFOLD_WINDOW_MIN 30     # alone, on the session's final clu
fiber-pipeline 6 fiber-manifold --units 5 --off-channels 3,4,5,6,7    # one unit, pinned off channels
FIBER_KIT_GPU=1 fiber-manifold <base> 6 --clu-stage exp_final         # the matched filter on the GPU
```

`FK_MANIFOLD_SPK` chooses the waveform space: any `.spk.<variant>.<g>` the session holds (`standard`,
the raw waveforms, by default; `stderiv`; a whitened space; a **super-sampled** space Klusters built,
`standard_U4` -- the token's `_U<factor>` sets the geometry, factor × nSamples ticks per waveform,
lags are searched in ticks and reported in µs as before, and with no `.nst` of its own the base
space's covariance is super-sampled by the same spline) -- the model is the same in any space, the
unit's own dominant-channel shape in that space times a spatial decay, and the noise covariance comes
from the matching `.nst.<variant>` (else `--signal`, else white).  Every `.spk` variant of the group
goes into the Klusters sub-session, so the plugin can take any of them.
`FK_MANIFOLD_CHANNELS` chooses the channels the field is fitted on: `off` (default) -- the unit's
off-spike channels, so the unit's own template stays out of the fit and what is found is the
neighbors' fields; `full` -- every channel of the group, the unit's own included, so the residual on its
strong channels (shape and amplitude misfit, a collision on its own channels) is fitted with the same
model and the position spans the whole group.  Sub-modes of the unit's own waveform show in `full` as
coincident fields near the dominant channel (g6 0312 unit 5: 22% at SNR ≥ 4 against 19% on the off
channels, 63% of them coincident); look at `off` first.
Units run in parallel (`FK_MANIFOLD_JOBS`, one process each; the BLAS threads are split between them);
With the GPU backend on (the default where CuPy sees a device, 0.87.5) the matched-filter products run on the GPU instead and the units serially (CuPy, `fiber_kit.backend`); `FIBER_KIT_GPU=0` for the processes.
`fk run --FK_<knob> value` (or `--FK_<knob>=value`) sets any knob for one run, over the config.

**From Klusters**: the plugin fits in the waveform space Klusters shows (`FK_MANIFOLD_SPK` defaults to the
`%spk` context token: `standard`, `stderiv_C5`, `standard_U4` in super-sample mode).  Select the unit(s) (or their children), choose **Refine** in the wheel's
*Recluster ▸ Plugin* ring (or *Recluster ▸ Engine ▸ Refine: fiber-kit manifold*) and press
`Shift+R`; or run *Plugins ▸ fiber-kit-manifold* with the dialog.  `fk install klusters-plugin`
installs its descriptor and the `klusters-manifold` profile (`fiber-kit-klusters-manifold.yaml`, the
one step `fiber-manifold` with `in: ""`) beside the recluster plugin's, the profiles in
`plugins/fiber-kit-configs/` next to the descriptor folder (Klusters reads every `*.yaml` in that folder as a descriptor).  The descriptor declares
`<integration>refine</integration>` (neurosuite-3 0948): Klusters runs it on the ATOMS of the selected
units -- the sub-session's seed `.clu` carries the parent ids, so the stage sees each unit whole, and a
seed `.clc`/`.clp` beside it the atoms, which the stage keeps for the units it does not examine -- and
reads the final `.clc` back as the new atoms of the same parents: the parents keep their ids, only
their children change, one child-layer undo step.  The sub-session's `.fet.manifold.<g>` is carried
back as a session-level feature space (zeros for the other spikes; a second unit's run adds its rows
to the same file), listed under *Space* (neurosuite-3 0946).

**Cleaning a messy cluster** (0.110.1) is a third plugin, `fiber-autoclean`
(`klusters/fiber-autoclean.yaml`, installed by the same command; no profile): select the cluster(s) or
child(ren) and run *Plugins ▸ fiber-autoclean*.  It runs the `fiber-autoclean` stage on the selection
(`fiber-autoclean %base %group --final-clu %final %params`) and each selected unit comes back as its kept
part plus the spikes the core cut and the residual strip took out, as clusters of their own
(docs/stages.md, `fiber-autoclean`).

## Configuration

### Which config a run reads (0.128.0)

A config is named for the recording and for what it runs, and lives beside the session's parameter
file: `<session>[-<lineage>].fk.<profile>.yaml`.

```
rat01.fk.cluster.yaml        # the cluster plan, on the raw recording
rat01-e.fk.morpho.yaml       # the morpho plan, on the EMG-cleaned recording rat01-e
fk set config --profile morpho --lineage e     # writes the second one (--name N for a name of your own)
fk run 7 morpho                                # runs it, on rat01-e
fk run 7 cluster --lineage es1                 # the session's cluster config, on rat01-es1
fk run 7                                       # the recording's one config; several -> fk asks which
```

The order, for `fk`, `fiber-pipeline` and a stage called by hand alike: `$FK_CONFIG`; with a profile
named, the signal base's file, then the session's, then the one cleaned recording that has it (its
lineage is then implied); with none named, the recording's single config, and `./fiber-kit.yaml` when
there is no named config at all.  A folder holding only `./fiber-kit.yaml` runs as it always did.
`ndm_fiber-kit` still reads `fiber-kit.yaml` (its `profileFile` parameter).


Point `$FK_CONFIG` at a `fiber-kit.yaml` (or use the shipped `fiber-kit-exp.yaml`).  It holds flat
`FK_*` knobs (see [config.md](config.md)) and optionally an embedded `pipeline:` plan.  Knob precedence
is **CLI/plan-param > `FK_*` env > `$FK_CONFIG` > default**; stages print their resolved knobs at
startup so you can confirm what took effect.

A stage started by hand (`fiber-session <base> 8`) reads the same profile as one started by
`fiber-pipeline`: the knobs the runner passes as flags are the stage's defaults too (0.71.14;
`config.RUNNER_KNOBS`).  With no profile and no `FK_*` variable a stage falls back to its own
defaults, which for fiber-session, fiber-refine, fiber-link and fiber-stochastic are not the
runner's in 23 settings (the list is in `test/test_runner_knobs.py`); run them through
`fiber-pipeline`, or beside a profile.

Up to 0.71.24 the two shipped templates embedded different plans (since 0.72.0 both run the collision
plan, above).  `fiber-kit-exp.yaml` linked with fiber-anchor-link (see its "SINCE 0.60.0" notes).
`fiber-kit.yaml` linked with fiber-link off intrachunk's units, and from 0.60.1 it carried the same two
P(same) merges:

```
session -> psame-chunk (per-chunk: 1) -> cpos-session -> chunk -> realign-chunk -> cpos-chunk -> link
        -> psame -> realign-final
```

`psame-chunk` runs before intrachunk there, not just before the linker, because fiber-link reads
intrachunk's `units.npz`, which a relabel after intrachunk would leave stale.  That combination has not
been scored on a ground truth; the plan without the merges is kept commented out in the template.

### Timing in the log

Every step's header is followed by `started <date time>`; when the step ends the log says
`<step> took <time>`, and the run ends with a `== timing ==` list of all steps and the total.  A
step that fails says `<step> stopped after <time>`.  The times are wall time, to the second.

### The tree of local PCA spaces (`.pct`)

After every plan step but `fiber-rdr` and `fiber-realign`, the runner runs `fiber-pcatree record`
for it.  This writes `<base>.pct.<method>.<elec>.<out>` beside the step's `.clu`: the tree of local
per-channel PCA spaces of the clustering, in neurosuite-3's format (its
`doc/ndmanager-plugins/formats/pct.md`).  Klusters records the same tree as it curates and moves
through it (View > Local PCA: Up / Down the Tree, Next Sibling).

- **Nodes.** Each `out:` cluster whose members no node has gets a node, fitted on its spikes in the
  `.clu`'s own space.  The `.spk` is the `.clu` method's, and the window and components come from
  its `.pca` (else the whole record and 3).  A node uses at most 3,000 spikes, each aligned within
  ±4 samples to the cluster's mean on its two largest channels first.  Its action is the stage
  (`fiber-polish`), its session the `out:` tag, its step the plan step's number.
- **Parents.** A node's parents are the nodes of the `in:` clusters it took spikes from, the
  largest share first.  An `in:` cluster no node has gets an `OPEN` node from `ROOT` (all spikes, not
  aligned) first.
- **No node.** An `out:` cluster that is an `in:` cluster as it was (renamed or not) makes none, nor
  do the noise and artifact clusters 0 and 1.
- **Chaining.** The `in:` stage's `.pct`, when it is of the same space, is carried on, so a plan's
  trees chain from step to step, and a Klusters curation of a stage carries on from it.
- **A step with no `in:`** (fiber-session) starts from no clustering: its clusters are nodes from
  `ROOT`, so the next steps chain from them instead of opening `OPEN` nodes.
- **Nothing recorded.** A step whose `out:` is its `in:` (fiber-cpos), two `.clu` of different
  spike counts (a stage that adds rows), or an `out:` `.pct` that cannot be read (left as it is)
  are reported and recorded nothing.

The record never stops the run.  `FK_PCT=0` turns it off.  `fiber-pcatree show <file.pct>` lists a
tree's nodes.

### The run log

fiber-pipeline (and `fk run`) writes each plan step as a banner, then the stage's lines as compact
blocks, then a ✓ with the step's time (✗ and "stopped after" when it fails), and the timing table at
the end:

    ── step 2/12 · flag-collisions ─────────────────────── fiber-flag-collisions ──
        started 2026-12-05 15:40:12
        fiber-flag-collisions  (-> units/probe_0001/.../sirotaA-jg-000005-20120316.clu.standard.8.artifact)
    ▸ flag-collisions
        sirotaA-jg-000005-20120316 group 8: 64,173 spikes,
          sirotaA-jg-000005-20120316.spk.standard.8 | score > 12.0
        flagged 3,537 (5.5%): 3,441 by the score,
          196 with another detection within 21 samples
          (100 both; the score alone flags 51% of those)
    ▸ fiber-pcatree
        fiber-flag-collisions: in and out are the same stage (base); nothing recorded
    ✓ flag-collisions took 4s

On a terminal the step's title line is a banner, white on blue, the log's width wide.  The width is
`FK_LOG_WIDTH` (default 80) and the indent of a block's lines `FK_LOG_INDENT` (default 4): a line
longer than the width is broken after ` · `, ` | `, `; `, ` -- `, `, ` or `: ` (outside brackets),
its continuation 2 further in or under a `key   value` line's value.  The width is preferred, not a
limit: a path too long for it stays on one line.

Every stage's stdout and stderr go through `fiber_kit/fklog.py` (stdout to stdout, stderr to
stderr; the stage's exit status is kept).  It writes all three styles the stages use as one:
`[tag] text`, `fiber-x: text` and native `▸ name · text` lines become a head `▸ name` on its own
line with the text under it (a head of the block already open is not repeated); the lines that
follow, indented, stay in the block; anything else is left as it is, carriage-return progress
lines included.  The stages are not changed: run alone, they print what they always did.

Color (names, ✓ / ✗, warnings, errors, the rules) only on a terminal: a log file or a pipe
(`fk run 8 | tee run.log`) is plain text.  `NO_COLOR` or `FK_COLOR=0` turns color off,
`FK_COLOR=1` forces it.  `FK_LOG=plain` gives the log as before 0.83.0: `== [plan n/N] id (name) ==`
headers, each stage's own `== stage (...) ==` line, the stages' lines untouched, no color.

### Environment variables that are not knobs

The `FK_*` knobs of [config.md](config.md) can be set in a profile.  These cannot; they are read
from the environment only.

| Variable | Read by | Meaning |
|---|---|---|
| `FK_CONFIG` | runner, stages | the `fiber-kit.yaml` in force (default: the one in the working directory) |
| `FK_DIR`, `FK_SESS` | runner | session directory and session name (default: `$PWD` and its basename); `--session <base>` sets both |
| `FK_ELEC` | runner | the group, when no leading `<elec>` argument is given (older invocations) |
| `FK_LOG` | runner | `plain` = the run log as before 0.83.0 (no block formatting, rules or color; see "The run log") |
| `FK_COLOR` | runner | `1` = color the run log even when it is not a terminal, `0` = never (`NO_COLOR` also turns it off) |
| `FK_LOG_WIDTH` | runner | the run log's preferred width: banners, and where long lines are broken (default 80) |
| `FK_LOG_INDENT` | runner | spaces a block's lines are indented by (default 4) |
| `FK_PCT` | runner | `0` = do not record the tree of local PCA spaces after each step (default `1`; see above) |
| `FK_DRYRUN` | runner | set by `--dry-run`: print each command instead of running it |
| `FK_PYTHON` | runner | the python the runner's own helpers use (default `python3`) |
| `FK_RUNNER_ANY_VERSION` | runner | `1` = start even when the runner and the fiber_kit package differ in version |
| `FK_SPK_VARIANT` | `neuro_io` | names the exact `.spk` when a method family has more than one on disk and the caller gave no token |
| `FIBER_KIT_GPU` | `backend` | unset / `auto` (the default since 0.87.5) = use CuPy where a stage supports it when CuPy imports and sees a device, numpy otherwise; `0` = numpy; `1` = ask for the GPU.  A worker forked from a process that opened CUDA stays on numpy |
| `FIBER_ALIGN` | `fiber_lib` | feature alignment `xcorr` / `centroid` / `off`; `--feature-align` of fiber-session and fiber-refine sets it so pool workers see it |
| `FIBER_ALIGN_CHANNELS` | `fiber_lib` | only the first N channels of a window vote in the alignment (0 = all); fiber-session sets it for the hybrid feature space |
| `FIBER_SUBSAMPLE` | `fiber_lib` | `0` = realign on the integer grid (default: sub-sample) |
| `FIBER_PROBE_FLIP_Y` | `fiber_localize` | probe indices whose shanks are mirrored top to bottom, e.g. `0` or `0,2` |
