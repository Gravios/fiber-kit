<picture>
  <source media="(max-width: 600px)" srcset="images/doc-stages-banner-narrow.png">
  <img src="images/doc-stages-banner.png" width="100%" alt="">
</picture>

# fiber-kit — stage & parameter reference

Every `fiber-*` command is a pipeline stage or tool.  This file is generated from each stage's
argument parser, so the parameters and defaults below match the code.  A stage's *input* is a `.clu`
(selected by `--clu-method`/`--clu-stage`, or `--in-clu`) plus the session's `.res` and `.spk`; its
*output* is a new `.clu` under `--out-stage` (`--out-tag`).  Session geometry (channels, samples, peak,
sampling rate) is read from `<session>.yaml`.  Positionals are `<session> <elec>` unless noted.

Run any stage with `-h` for the live help, or `fiber-pipeline <elec> <stage> [args…]` to run it in the
pipeline (see [pipeline.md](pipeline.md)).

---

## Flag vocabulary

Three words, one meaning each, across every stage.

| word | means | where it lands in a filename |
|---|---|---|
| **method** | the operation the clusters stem from — `standard`, `stderiv`, `stderiv_C5` | the slot **before** the group: `<base>.<type>.<method>.<group>` |
| **stage** | the post-fiber tag, so each processing step can keep its own cluster files | the slot **after** the group: `…<group>.<stage>` |
| **algo** | a choice of algorithm — nothing to do with file naming | — |

A qualified prefix says which artifact is meant when a stage touches several
(`--clu-method`, `--spk-method`, `--out-stage`); the **suffix** carries the
meaning.  So `--clu-method stderiv_C5 --clu-stage refine` reads
`<base>.clu.stderiv_C5.<group>.refine`.

`--method` used to be spelled `--variant` in some stages and mean the *stage* in
others; `-method` was also used for algorithm choices.  **Every previous spelling
still works as an alias**, so existing scripts and `plans/*.yaml` are unaffected —
the tables below show the canonical name first with the old one in parentheses.

**The clustering a stage reads and writes, in three short names** (0.71.16).  A plan says `in:`
and `out:`; every stage that has them takes the same on the command line:

| short | stands for | absent on |
|---|---|---|
| `--in` | the stage of the clustering read: `--clu-stage` (`--in-stage` in fiber-session and fiber-stochastic, where `--clu-stage` names the output) | stages that read no clustering |
| `--out` | the stage of the clustering written: `--out-stage` or `--out-tag` | fiber-session, fiber-stochastic and fiber-rdr, whose `--out` names a file |
| `--method` | the method token of that clustering: `--clu-method` | — |

So `fiber-polish <base> 8 --in fc_session --out fc_polish --method stderiv_C5` and
`fiber-xcorr-merge <base> 8 --in fc_polish --out fc_xcm --method stderiv_C5` read alike.  The
longer names keep working; `fiber_kit/stages.py` (`IO`) holds the table.

---

## Core pipeline (canonical order)

### `fiber-session`

Cluster a session group into fibers.

**End-of-run realign.**  After the sort, `--realign` (`FK_SESSION_REALIGN`, default `auto`) aligns
every spike to its fiber's template and commits it: the shifted times to the shared `.res` (offsets to
`<base>.offsets.<group>.npy`), and every waveform variant's `.spk` rebuilt at those times with a fresh
`.fet` from its `.pca` -- fiber-realign's own `--reextract --refeaturize --variants all` on the `.clu`
just written, byte for byte.  `auto` re-extracts from the `.fil` when it exists and rolls the `.spk`
otherwise; `off` leaves `.res`/`.spk`/`.fet` as extracted.  See docs/pipeline.md.

**Re-sorting around kept units.**  `--in-stage <stage> --exclude-units <ids>` takes the clu
`<base>.clu.<in-method>.<elec>.<stage>` (in-method defaults to `--method`) and keeps the listed
clusters' spikes out of every chunk, so they shape no cluster.  With `--exclude-as carry` (default)
each listed unit is written back as one cluster and one atom of its own, after the new fibers; the log
prints `input -> output` ids.  `--exclude-as noise` makes them cluster 0.  Ids 0 and 1 (artifact,
noise) always go to 0; ids absent from the input are reported and ignored.  The input clu must have
one label per spike of the `.res` fiber-session reads (a stage with its own `.res`, e.g. decollided, is
refused), and the run refuses to write over it.  In a plan, a fiber-session step's `in:` is passed as
`--in-stage` and the list rides `params:`:

    - {stage: fiber-session, in: curated, out: resort, params: {exclude-units: "3,7,12-15"}}

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--sdiff-pairs` | — | override: the group's sdiffPairs pattern, which a stderiv_C<n> .spk was built with (default from YAML) |
| `--chunk-min` (`--chunk-minutes`) | `12.0` |  |
| `--overlap-min` | `4.0` |  |
| `--min-group` | `200` | COARSE min spikes/fiber (for linking) |
| `--fine-algo` (`--fine-method`) | `rkk` | per-fiber fine clusterer: rkk (default, masked-EM KlustaKwik with per-cluster realign + BIC model selection, robust to unequal covariances), gmm (Gaussian-mixture split), fiber (fiber-kit's native cluster_chunk), none (no fine split -- keep the coarse cluster whole) — choices: `gmm`, `rkk`, `fiber`, `none` |
| `--rkk-dims` | `6` | FK_SESSION_RKK_DIMS. SVD components of the fine-split feature space handed to the rkk CEM |
| `--rkk-max` | `50` |  |
| `--rkk-realign` | flag (off) | interleave rkk (CEM) with per-cluster realignment (per-step; default on) |
| `--no-rkk-realign` | flag (on) | legacy: one parent realign + fixed features for the rkk split |
| `--rkk-realign-iters` | `2` | FK_SESSION_RKK_REALIGN_ITERS. cluster<->realign passes in the rkk realign loop (each pass re-aligns every cluster to its own median and re-runs the CEM; stops early when the cluster count no longer changes) |
| `--rkk-delete` | flag (off) | rkk (CEM) culls sub-min-group sub-clusters during the per-fiber fine split (default on) |
| `--no-rkk-delete` | flag (on) | keep small non-singular rkk sub-clusters -- session should OVER-cluster, leaving the cull to refine; use to stop session shedding fragments into the residual/artifact bin |
| `--refit-iters` | `0` | iterate {realign each fiber's spikes to their own median -> refit template -> re-apply the inclusion gate} this many extra times. Recovers true members rejected for a bad sub-sample offset and tightens the template; re-judges from the full member set each pass. 0 = single pass (original). Marginal on clean fibers; helps contamination-heavy ones. |
| `--reseed-residual-thr` | `0.0` | residual-gated reseed: after the fine split, any fiber whose median-subtracted residual/signal exceeds this is re-split (a welded pair of co-located different-shape cells scores high; ~0.35 separates welded from clean on g5). 0 = off. The re-split is kept only if it lowers the residual by --reseed-min-reduction. |
| `--reseed-min-reduction` | `0.05` | keep a residual-gated reseed only if it lowers the median-subtracted residual/signal by at least this much (a real sub-unit does; noise does not) |
| `--seed-density` | `0.0` | density-preferential coarse seeding: draw ridge seeds toward concentrated modes of the waveform space (p proportional to local_density**this) instead of a uniform stride. 0 = uniform (current); 1 = fully density-weighted; small values a gentle tilt. Concentrates the seed budget on isolated, reproducible modes (isolation, not firing rate). |
| `--coarse-dr` | `0.15` | radial band half-width (fraction of the 1-99%% whitened-radius span) for spike->seed association in the COARSE pass. Lower -> tighter amplitude bands -> more, smaller coarse fibers (amplitude-distinct cells stay separate for the fine splitter); higher -> fewer, fatter coarse groups. Default 0.15. |
| `--whiten-source` | `auto` | FK_SESSION_WHITEN_SOURCE. Where the noise whitener comes from. nst = the .nst.<variant>.<group> ndm_extractspikes writes beside the .spk: noise measured in the .spk's own transform on spike-free windows, outliers rejected (one whitener for the session). fil = per chunk, off-spike .fil baseline taken into the .spk's waveform space (fiber_stderiv.space_transform; needs the .fil, and the sdiffPairs for a _C variant). spk = per chunk, the snippets' own pre-peak samples (stationary block-Toeplitz covariance): needs neither file and follows any variant, including ones no transform describes (fiber-adlp's per-spike filtered snippets). auto (default) = nst when the .spk's .nst exists, else fil. --deconv needs the .fil either way. — choices: `auto`, `nst`, `fil`, `spk` |
| `--no-whiten` | flag (off) | cluster in the RAW mask-selected (mean-centred) feature space instead of the .fil baseline-whitened space: identity whitener, so the radial coordinate is the raw feature norm and the angular metric is raw cosine (no per-channel covariance normalization) |
| `--merge-corr` | `0.0` | consolidate fibers above this (0=off; 0.95 template / 0.90 sliding) |
| `--neigh-passes` | `0` | FK_SESSION_NEIGH_PASSES. passes of the neighborhood re-cluster (Block N): rkk over the union of a random set of 1..--neigh-k neighboring clusters (template cosine >= --neigh-cos), seeded from the current labels, adopted only when KK's penalized score improves. 0 = off. |
| `--neigh-k` | `3` | FK_SESSION_NEIGH_K. most neighbors drawn per seed cluster |
| `--neigh-cos` | `0.7` | FK_SESSION_NEIGH_COS. template cosine (masked channels, each realigned) that makes two clusters neighbors |
| `--neigh-seed` | `0` | FK_SESSION_NEIGH_SEED. seed of the neighborhood draw |
| `--resplit-passes` | `0` | iterative residual-gated re-split (em_swap on target-channel residual) + correlation merge; 0=off. Replaces the Block-A/B consolidation when >0. |
| `--resplit-residual-thr` | `0.08` | re-split only fibers whose amplitude-scaled max residual (+-8 @ RMS peak) exceeds this (~0.08 for stderiv, ~0.15 for standard waveforms) |
| `--resplit-topch` | `3` | channels fed to em_swap (top residual-variance) |
| `--resplit-min-reduction` | `0.2` | keep an em_swap split only if it cuts target-channel variance by >= this |
| `--resplit-merge-corr` | `0.99` | correlation merge threshold inside the loop |
| `--resplit-detrend-episode` | flag (off) | before each em_swap, strip the episode-position axis (the direction covarying with spikes-after minus spikes-before in a +-90 ms window) from the residual, so the split cannot cut a cell along its own temporal gradient and manufacture an asymmetric CCG |
| `--resplit-detrend-win` | `90.0` | half-window (ms) for the episode-position count |
| `--resplit-detrend-min-n` | `100` | skip the detrend below this many spikes -- the axis is a covariance estimate and is unreliable on small groups |
| `--cfiber-gate` | flag (off) | veto Block-A fragment merges whose affine-invariant cfiber shape disagrees beyond the per-chunk within-fiber null (precision gate; threshold self-calibrated at --cfiber-q) |
| `--cfiber-q` | `0.9` | quantile of the within-fiber split-half cfiber null used as the --cfiber-gate veto threshold |
| `--off-thr` | `0.0` | inter-channel-TIMING co-veto on Block-A fragment merges: refuse a footprint-correlation merge whose two fibers' RAW-template inter-channel offsets disagree by more than this (xcorr LAG samples, ~0.2-0.3; NOT the trough ~1.0). Reads .spk.standard for raw templates (stderiv timing is channel-mixed); inert if that file is absent. FK_SESSION_OFF_THR. 0 = OFF (default) |
| `--off-amp-frac` | `0.3` | channels below this fraction of the dominant peak-to-peak carry no reliable timing for --off-thr. FK_SESSION_OFF_AMP_FRAC |
| `--merge-algo` (`--merge-method`) | `template` | choices: `template`, `sliding`, `profile` |
| `--sliding-nwin` | `14` |  |
| `--profile-thr` | — | profile-merge direction-distance threshold; default = auto same-neuron floor |
| `--profile-floor-pct` | `90.0` | percentile of within-fiber-half distances used as the auto threshold |
| `--profile-min-n` | `120` | min spikes/fiber to be eligible for a profile merge (trajectory reliability) |
| `--emit-merge-candidates` | flag (off) | write proposed same-neuron merges to <base>.merge_candidates.<elec>.tsv WITHOUT merging (curation) |
| `--refrac-ms` | `0.0` | DEFAULT OFF. >0 gates each within-chunk profile-merge through a refractory cross-correlogram veto: a merge whose two trains coincide at chance level (two neurons, no dip) is blocked. Profile merges are permanent (relink/defrag only ever merge), so this stops irreversible over-merges at the source. Power-aware: ABSTAINS at low rate, only ever removes a false merge. |
| `--refrac-thr` | `0.3` | coincidence ratio above which the pair is 'two neurons' (default 0.3) |
| `--refrac-min-exp` | `5.0` | min expected coincidences for the refractory test to be powered (default 5) |
| `--refrac-censor-ms` | `0.0` | censor window (ms) dropping duplicate detections of one spike (default 0) |
| `--deadapt` | flag (off) | de-adapt (EWMA-tau) RS coarse fibers before splitting |
| `--deadapt-min-corr` | `0.2` |  |
| `--adapt-clean` | flag (off) | reject high-energy-at-short-ISI spikes on real fast adapters |
| `--adapt-z` | `3.0` |  |
| `--adapt-isi-ms` | `10.0` |  |
| `--adapt-clean-corr` | `0.4` |  |
| `--adapt-clean-snr` | `0.5` |  |
| `--adapt-taumax` | `0.5` |  |
| `--collision-flag` | flag (off) | route recoverable collisions from noise to a dedicated collision cluster |
| `--collision-gain` | `0.09` |  |
| `--collision-shift` | `8` |  |
| `--deconv` / `--no-deconv` | flag (off) | detection-anchored sub-sample template deconvolution per chunk (fiber_deconv): per-fiber deconv_agree contamination QC in .fibers and a .deconv.tsv manifest of labels, collision partners and undetected spikes. Changes no label unless --deconv-assign |
| `--deconv-assign` / `--no-deconv-assign` | flag (off) | with --deconv: move confidently attributed noise / collision-cluster spikes into their fiber as a parked child atom. Off by default: on synthetic sessions with look-alike cells its precision fell to 70-90 percent (docs/methods.md) |
| `--deconv-phases` | `4` | sub-sample phases per template (1 = whole samples) |
| `--deconv-order` | `4` | order of the VAR noise-whitening filter |
| `--deconv-refrac-ms` | `1.0` | a unit is not placed twice within this many ms |
| `--deconv-floor` | `16.0` | lowest pursuit gain (2 x log-likelihood) accepted, whatever the noise null says |
| `--deconv-null-q` | `0.995` | quantile of the off-spike first-step gain used as the stopping threshold |
| `--deconv-agree` | `0.999` | margin calibration: agreement with the clustering required among clean spikes above it |
| `--deconv-margin-min` | `10.0` | floor on the calibrated label margin (2 x log-likelihood ratio, best vs other unit) |
| `--deconv-min-n` | `30` | min spikes for a fiber to get a template |
| `--deconv-fiber-agree` | `0.95` | a fiber whose spikes the pursuit labels with an equivalent template at least this often is corroborated: the margin is calibrated on such fibers and only they receive rescues |
| `--deconv-equiv-cos` | `0.93` | fibers whose templates reach this whitened cosine (noise-corrected, best over +/-4 samples) are equivalent: the over-split fragments of a cell. Agreement, margin and collision partners are judged up to equivalence. >1 = identity only |
| `--quality-metrics` | flag (off) | also compute L-ratio + isolation distance (O(N*K)) |
| `--quality-dims` | `10` | PCA dims for L-ratio/isolation Mahalanobis |
| `--pca-k` | `6` |  |
| `--max-sub` | `8` |  |
| `--inclusion-k` | `3.0` | per-fiber radius = median+k*MAD of residuals; 0 disables |
| `--no-noise` | flag (off) | sweep every remaining noise spike (below the inclusion radius / rejected / collision junk) into a single UNDEFINED FIBER (one real cluster, not the noise cluster) rather than dropping it. For clean stderiv data; the undefined fiber is cleaned/re-split in later steps. |
| `--keep-small-groups` | flag (off) | a fine group below --fine-min-group (or whose inclusion core falls below it) becomes a fiber of its own -- all its spikes -- instead of going to the noise cluster. Over-split is recoverable downstream; a dropped unit is not. Groups below --keep-small-min are left to --assign-unsorted |
| `--keep-small-min` | `5` | smallest group --keep-small-groups keeps as its own fiber (default 5) |
| `--assign-unsorted` | flag (off) | place every spike still unsorted at the end of a chunk (coarse-unassigned, groups too small to keep): within its nearest fiber's own spread -> that fiber; outside every fiber's spread -> GMM groups of their own (with --keep-small-groups), the remainder -> nearest fiber (whitened, realigned features: shape and amplitude). With fiber-flag-artifacts -> --exclude-clu, only flagged artifacts reach cluster 0 |
| `--incl-assign-rejected` | flag (off) | assign spikes beyond the per-fiber inclusion radius to that fiber (kept in the sort) instead of dropping them to the unsorted bin. Geometry/templates still use the pure core; this only rescues the good high-amplitude tail spikes the radius would otherwise discard. |
| `--energy-band` | flag (off) | energy-band split: partition each ENERGY-CONFOUNDED coarse fiber into overlapping log10-energy bands, BIC-GMM per band (global features), relink by overlap-anchor; surfaces shape sub-units the drift axis masks |
| `--eband-width` | `0.45` | energy-band width in decades (default 0.45) |
| `--eband-overlap` | `0.2` | energy-band overlap in decades for overlap-anchor linking (default 0.2) |
| `--eband-confound` | `0.4` | only band a fiber when PC1 R^2 vs log-energy >= this (default 0.4) |
| `--eband-min-span` | `0.6` | only band a fiber spanning >= this many decades (default 0.6) |
| `--eband-min-band` | `60` | min spikes per band to cluster (default 60) |
| `--eband-low-assign` | `0.0` | fraction of the energy range (from the bottom) made ASSIGNMENT-ONLY: in that low-SNR floor the direction is noise, so its spikes are assigned to units from the bands above instead of independently split (default 0.0 = split every band) |
| `--cone-channel-k` | `0.0` | tighten the cone per channel: drop spikes that are residual outliers (>k MAD) on the discriminative channels; 0 disables |
| `--split-var-margin` | `0.0` | accept a within-fiber split only if it lowers the mean per-channel residual variance by >= this fraction (e.g. 0.1); 0 accepts all splits |
| `--var-split` | `0.0` | auto-split fibers whose per-channel residual profile is peaked: trigger when max/median channel residual variance >= this ratio (e.g. 2.0); 0 disables. Bisects on the high-variance channels, accepting only variance-reducing splits. |
| `--var-split-depth` | `4` | max recursion depth for --var-split (max 2^depth sub-units per fiber) |
| `--dipsplit` | flag (off) |  |
| `--no-dipsplit` | flag (on) |  |
| `--dip-dim` | `4` |  |
| `--dip-alpha` | `0.01` |  |
| `--dip-min` | `40` |  |
| `--dip-realign` | flag (off) | realign each dipsplit node to its own median before splitting (per-step alignment; default on) |
| `--no-dip-realign` | flag (on) | legacy: one parent realign + fixed features for the whole dipsplit recursion |
| `--nudge-split` | flag (off) | for low-amp clusters, split temporally-offset overlaid units by alignment lag (similar-shape neurons a few samples apart that median realign merges); default on |
| `--no-nudge-split` | flag (on) |  |
| `--nudge-max` | `3` | max +/- sample lag tested for offset overlays |
| `--nudge-amp-pct` | `40.0` | only clusters below this template-amplitude percentile are nudge-split |
| `--nudge-min-channels` | `4` | min signal channels for the broad-noise condition |
| `--nudge-alpha` | `0.01` | dip-test p for the lag-bimodality split |
| `--fine-kappa` | `40.0` |  |
| `--fine-dedup-deg` | `5.0` |  |
| `--fine-min-group` | `40` |  |
| `--no-fine` | flag (off) | coarse fibers only, no within-chunk refinement |
| `--min-anchor` | `8` |  |
| `--no-link` | flag (off) |  |
| `--n-grid` | `40` |  |
| `--method` | `stderiv` | extraction method tag in the .fibers filename |
| `--out-variant` | — | ALSO write .clu/.clc/.clp under this variant token, in addition to the copies named by --method. READS are unaffected (the .pca basis and .spk still resolve under --method), so an alias like stderiv_C5_D34 can name a feature space without needing its own basis or waveform file. |
| `--emit-pca` | flag (off) | with --emit-fet: also write <base>.pca.<out-variant or method>.<elec>, the basis the .fet is the projection of, so Klusters can realign/reproject in that space |
| `--emit-fet` | flag (off) | write <base>.fet.<out-variant or method>.<elec> -- the FULL-WIDTH session-wide projection on the global basis (the feature space the fine split used, before its per-chunk reduction), so Klusters can display it. |
| `--feat-lag` | `0` | FK_SESSION_FEAT_LAG. >0 = fine-split shape features become PC1 sampled at -N/0/+N samples plus PC2 (4 per channel) instead of PC1,PC2,PC3. 0 = classic. |
| `--feat-lag-pc2` | `1` | with --feat-lag: 1 (default) keep PC2 as a 4th column per channel, 0 = lags only |
| `--feat-hybrid` | `0` | FK_SESSION_FEAT_HYBRID. 1 = HYBRID fine-split features: the --method (stderiv) features as configured (lag space with --feat-lag) PLUS the leading standard-basis PCs of the paired RAW .spk.standard window of each spike, one realign shifting both. The derivative spaces lose broad, low-energy units (the loss grows with spike width: d' x0.6 at 1.5x the pyramidal width, x0.44 at 2x) that the raw space keeps; the raw block puts them back. Needs .spk.standard beside the method .spk. |
| `--hybrid-pcs` | `2` | FK_SESSION_HYBRID_PCS. standard-basis components per channel in the raw block (1-3) |
| `--hybrid-scale` | `1.0` | FK_SESSION_HYBRID_SCALE. weight of the raw block relative to the method block after the two are put on equal total variance (1 = equal; <1 derivative-led, >1 raw-led) |
| `--hybrid-gain-fit` | `all` | FK_SESSION_HYBRID_GAIN_FIT. energy half of the spikes the block-equalising gain is fit over: all (default) \| low \| high. Over all, the big spikes set the gain and the low-energy spikes load more on the derivative block than the nominal share. — choices: `all`, `low`, `high` |
| `--hybrid-deriv-basis` | `session` | FK_SESSION_HYBRID_DERIV_BASIS. basis of the method (derivative) block: session (the .pca.<method> basis, default) \| high (refit per channel on the high-energy half of a spike sample -- the low half's derivative variance is nearly unstructured). — choices: `session`, `high` |
| `--exclude-clu` | — | per-spike exclusion mask in .clu form (nonzero = drop), aligned to the .res -- e.g. fiber-flag-artifacts' output. Excluded spikes never enter a chunk, so they cannot shape a cluster; they are emitted as cluster 0. |
| `--in-stage` (`--in`) | — | input stage: the clu <base>.clu.<in-method>.<elec>.<in-stage> that --exclude-units names clusters of ('' = the stage-less <base>.clu.<in-method>.<elec>). It must be aligned to the .res this run reads (same spike count); a stage with its own .res (e.g. decollided) is refused |
| `--in-method` | — | variant token of the input-stage clu (default: --method), e.g. the --out-variant alias a curated clu was saved under |
| `--exclude-units` | — | clusters of the input-stage clu whose spikes are excluded from the sort: comma-separated ids and ranges, e.g. 3,7,12-15. Excluded spikes never enter a chunk; see --exclude-as for what the output holds for them |
| `--exclude-as` | `carry` | carry (default): each excluded unit is written back as one cluster of its own (one atom), after the new fibers; ids 0 and 1 of the input go to 0. noise: excluded spikes are cluster 0, like --exclude-clu — choices: `carry`, `noise` |
| `--no-cluster-basis` | flag (off) | ignore the global .pca basis for the fine-split shape features and use a per-call local SVD (legacy behavior) |
| `--clu-stage` | `fiber_session` | post-group stage tag for the clu: <base>.clu.<method>.<elec>[.<stage>] (default 'fiber_session'); pass --clu-stage '' for an untagged .clu |
| `--skip-extant` | `0` | FK_SESSION_SKIP_EXTANT. 1 = if the destination .clu this run would write already exists (--out, else <base>.clu.<out-variant or method>.<elec>[.<clu-stage>]), log it and exit before any compute -- a plan re-run resumes past its fiber-session step instead of regenerating hours of sort over the top of an extant (possibly hand-curated) one. Delete the file, or set 0 (the default), to rebuild. |
| `--emit-hierarchy` / `--no-emit-hierarchy` | flag (on) | emit the .clu/.clc/.clp microfiber triple (atoms = pre-link fine fragments, fibers = linked global ids) via FiberHierarchy, instead of a flat .clu only. --no-emit-hierarchy writes just the flat .clu (legacy). Ignored with --out. |
| `--gpu` | flag (off) | run the realign/whiten kernels on GPU (CuPy; needs the [gpu] extra). Since 0.87.5 the default wherever CuPy sees a device (FIBER_KIT_GPU=0 to keep a run on the CPU); --gpu asks for it even under FIBER_KIT_GPU=0 |
| `--jobs` (`-j`) | `1` | FK_SESSION_JOBS. parallel worker processes over chunks (1 = serial, the default; 0 = one per chunk, capped at the CPUs this process may use). Chunks are independent, and this is the axis that scales: with --jobs 1 the only parallelism is BLAS inside one chunk, whose matrices are far too small to repay a 64-way fork/join barrier -- and NumPy's bundled OpenBLAS has a build-time thread ceiling (openblas_get_config() prints MAX_THREADS) that no fiber-kit setting can raise. |
| `--job-mem-gib` | `4.0` | FK_SESSION_JOB_MEM_GIB. resident memory to budget per chunk worker, GiB, used only to bound --jobs 0 (0 = no memory cap). Measured 2.5-3.4 GiB for a 50k-spike 12-min g6 chunk with the hybrid stack; an explicit --jobs N is never reduced. |
| `--feature-align` | — | feature-building alignment: xcorr (default), centroid (pure, no refine -- adds the trough-position-vs-asymmetry structure to the clustering/linking features), or off (skip the sub-sample align entirely; features are built from the windows exactly as extracted). Does NOT touch committing alignment or fiber-realign. Overrides the FIBER_ALIGN env var. — choices: `xcorr`, `centroid`, `off` |
| `--subsample` / `--no-subsample` | flag (off) | enable (--subsample) or disable (--no-subsample) realign's per-spike sub-sample (parabolic) refine in the feature build; default leaves the FIBER_SUBSAMPLE env var / lever untouched (off). Reaches pool workers. |
| `--out` | — |  |
| `--cons-mode` | `off` | FK_SESSION_CONS_MODE > FK_CONS_MODE: which consolidation passes run (default off) — choices: `off`, `strip`, `knn`, `both`, `shed` |
| `--cons-max-dist` | `0.5` | FK_CONS_MAX_DIST (default 0.5) |
| `--cons-gmin` | `0.0` | FK_CONS_GMIN (default 0.0) |
| `--cons-gmax` | `10.0` | FK_CONS_GMAX (default 10.0) |
| `--cons-chan` | `0.0` | FK_CONS_CHAN (default 0.0) |
| `--cons-margin` | `0.85` | FK_CONS_MARGIN (default 0.85) |
| `--cons-own-q` | `0.9` | FK_CONS_OWN_Q (default 0.9) |
| `--cons-tgt-q` | `0.9` | FK_CONS_TGT_Q (default 0.9) |
| `--cons-tgt-scale` | `1.25` | FK_CONS_TGT_SCALE (default 1.25) |
| `--cons-twin` | `0.93` | FK_CONS_TWIN (default 0.93) |
| `--cons-tpl-cap` | `1024` | FK_CONS_TPL_CAP (default 1024) |
| `--cons-min-tpl` | `8` | FK_CONS_MIN_TPL (default 8) |
| `--cons-iters` | `1` | FK_CONS_ITERS (default 1) |
| `--cons-cap-amp` | `0.0` | FK_CONS_CAP_AMP (default 0.0) |
| `--cons-pure-iqr` | `0.0` | FK_CONS_PURE_IQR (default 0.0) |
| `--cons-agg-iqr` | `0.0` | FK_CONS_AGG_IQR (default 0.0) |
| `--cons-agg-every` | `3` | FK_CONS_AGG_EVERY (default 3) |
| `--cons-agg-minnew` | `30` | FK_CONS_AGG_MINNEW (default 30) |
| `--cons-agg-vac` | `0` | FK_CONS_AGG_VAC (default 0) |
| `--cons-tpl-align` | `0` | FK_CONS_TPL_ALIGN (default 0) |
| `--cons-park-min` | `0` | FK_CONS_PARK_MIN (default 0) |
| `--cons-shed-k` | `3.0` | FK_CONS_SHED_K (default 3.0) |
| `--cons-shed-min` | `40` | FK_CONS_SHED_MIN (default 40) |
| `--cons-knn-k` | `20` | FK_CONS_KNN_K (default 20) |
| `--cons-knn-thr` | `0.3` | FK_CONS_KNN_THR (default 0.3) |
| `--cons-knn-minref` | `50` | FK_CONS_KNN_MINREF (default 50) |
| `--cons-knn-minnew` | `30` | FK_CONS_KNN_MINNEW (default 30) |
| `--cons-knn-dims` | `16` | FK_CONS_KNN_DIMS (default 16) |
| `--cons-fold-thr` | `0.9` | FK_CONS_FOLD_THR (default 0.9) |
| `--cons-scorr` | `0.93` | FK_CONS_SCORR (default 0.93) |
| `--cons-off-thr` | `0.0` | FK_CONS_OFF_THR (default 0.0) |
| `--cons-resid-k-on` | `0.0` | FK_CONS_RESID_K_ON (default 0.0) |
| `--cons-resid-k-off` | `0.0` | FK_CONS_RESID_K_OFF (default 0.0) |
| `--cons-resid-win` | `0` | FK_CONS_RESID_WIN (default 0) |
| `--cons-resid-mingain` | `0.25` | FK_CONS_RESID_MINGAIN (default 0.25) |
| `--cons-resid-min` | `200` | FK_CONS_RESID_MIN (default 200) |
| `--cons-resid-iqr-max` | `0.0` | FK_CONS_RESID_IQR_MAX (default 0.0) |
| `--cons-resid-iqr-min` | `0.0` | FK_CONS_RESID_IQR_MIN (default 0.0) |
| `--cons-resid-align` | `chunk` | FK_CONS_RESID_ALIGN: which alignment the residual strip scores in (default chunk) — choices: `chunk`, `cluster`, `stored` |
| `--realign` | `auto` | FK_SESSION_REALIGN. At the end of the run, align every spike to its fiber's template (fiber-realign's Klusters per-spike offsets, on the .clu this run wrote), commit the shifted spike times to the shared .res (+ <base>.offsets.<group>.npy), and rebuild EVERY waveform variant's .spk on disk at the shifted times (standard, stderiv*, ...) and its .fet (from its .pca; _D alias .fet included) -- what `fiber-realign --reextract --refeaturize --variants all` does as a separate step. reextract = re-read the .fil; shift-spk = circularly roll the existing .spk (no .fil); auto (default) = reextract when the .fil exists, else shift-spk; off = leave .res/.spk/.fet as extracted. — choices: `auto`, `reextract`, `shift-spk`, `off` |
| `--realign-algo` | `klusters` | FK_REALIGN_ALGO. fiber-realign --align-algo for the end-of-run commit; its other knobs (FK_REALIGN_MAX_SHIFT / _ITERS / _MIN_SCORE / _RECENTER_RMS / _RMIN) apply as they do there — choices: `klusters`, `template`, `centroid` |
| `--realign-fil` | — | filtered signal the end-of-run re-extraction reads (default <base>.fil) |
| `--chunks` | `""` | FK_CHUNKS: process only these 0-based chunks, e.g. 14-16 or 3,7 ('' = all); the other chunks' spikes go to the reserved clusters 16777116+chunk |
### `fiber-session-multishank`

Sorts several spike groups (shanks) **together** as one new spike group, then runs fiber-session on
it.  A unit between two shanks reaches the neighbor at up to about a third of its amplitude
(0312 probe 0); sorted shank by shank that footprint is not used.

    fiber-session-multishank <session> --groups 6,7 --method stderiv_C5_D34 [-- <fiber-session args>]

- **The group:** a new `spikeDetection.channelGroups` entry, numbered above the highest (the YAML
  is edited as text and backed up once to `<yaml>.pre-multishank`; an existing group with the same
  channels is reused): the groups' channels in the order given, their `nSamples` /
  `peakSampleIndex` / `nFeatures` (must agree), `probeId`, and the groups' `sdiffPairs` side by side
  (order 5 sets and order 6 expressions; order 4 partner maps do not combine -- then fiber-session
  needs `--whiten-source spk` or `nst`).  The edit is kept only when the YAML reads back as the old
  groups unchanged plus the new one last.
- **`.res.<N>`:** the groups' times merged; a spike with a larger spike of another group within
  `--tol-ms` (0.3) is a copy of it and is dropped (two spikes of one group are never merged).  `<base>.multishank.<N>.tsv` maps each
  row to its source group, row and number of copies.
- **`.spk.<v>.<N>`** for `--variants` (default standard and the method's waveform space), cut from
  the `.fil`; a stderiv variant applies each group's own transform to its block of channels.
- **`.pca.<v>.<N>` / `.fet.<v>.<N>`:** the groups' own `.pca` bases stacked by channel block when
  every group has one for the variant, else a per-channel PCA fitted on the new windows.
- `--prepare-only` builds the files without sorting; `--force` rebuilds them.  The source groups are
  not touched.  From then on the group is an ordinary group: `fk run <N> ...`.

Positional: `session`

| flag | default | description |
|---|---|---|
| `--groups` | — | the spike groups to sort together, e.g. 6,7 (in channel order) |
| `--group` | — | the new group's id (default: one above the highest in the YAML; must be that one or an existing group with the same channels) |
| `--method` | `stderiv_C5_D34` | fiber-session's --method; its waveform space is cut too (default stderiv_C5_D34) |
| `--variants` | `""` | waveform variants to cut, comma-separated (default: standard and the method's space) |
| `--tol-ms` | `0.3` | spikes of two groups this close are one event (default 0.3 ms) |
| `--prepare-only` | flag (off) | build the group's files; do not run fiber-session |
| `--force` | flag (off) | rebuild the group's .res/.spk/.fet/.pca when they exist |
### `fiber-realign`

Per-spike Klusters-style realignment + corrected .res spike times, with optional re-extraction from .fil and re-featurisation (commit-and-reextract finalize).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--sdiff-pairs` | — | override: the group's sdiffPairs pattern, which a stderiv_C<n> .spk was built with (default from YAML) |
| `--peak` | — | override: the group's peakSampleIndex, 1-BASED like the YAML's (default the YAML's value; fiber-session passes one when the session has none). Windows hold the spike time at index peak-1 -- neurosuite-3's cut -- which is also where the klusters algorithm aligns each template's peak. With a .fil, the windows on disk are located in it first: windows cut elsewhere (a 0.38.1-0.50 commit cut them at peak) are aligned in their own geometry and re-cut at peak-1 |
| `--clu` | — | cluster file (default <base>.clu.<group>; pass the refined/relinked one, e.g. <base>.clu.stderiv.<group>.refine) |
| `--align-algo` (`--align-method`) | `klusters` | alignment algorithm (runs on the clu's variant waveform): klusters = iterative normalised-xcorr vs pre-aligned mean; template = legacy median/un-normalised; centroid = reference-free per-spike energy-centroid (fiber_lib.centroid_shift), no peak/template/labels needed. (Named --align-method to avoid colliding with the --method extraction-variant flag used by other tools.) — choices: `klusters`, `template`, `centroid` |
| `--max-shift` | — | klusters: lag search radius (default Klusters': max(1, (peak-1)//2)) [FK_REALIGN_MAX_SHIFT] |
| `--iters` | `2` | klusters: template/xcorr passes (Klusters --iterations, default 2) [FK_REALIGN_ITERS] |
| `--min-n` | `20` |  |
| `--jobs` | `0` | klusters: threads for the passes (0 = every CPU); the offsets do not depend on it |
| `--min-score` | `0.7` | klusters: leave a spike unshifted in a pass if its best normalized xcorr is below this (Klusters --threshold, default 0.70) [FK_REALIGN_MIN_SCORE] |
| `--recenter-rms` | `0` | klusters: 1 = Klusters realign mode 2 (--recenter-rms): after the passes, shift each unit so its channel-summed energy centroid lands on the peak [FK_REALIGN_RECENTER_RMS] |
| `--rmin` | `0.4` | klusters --recenter-rms: minimum mean resultant length of the energy profile; below it the recenter is skipped (Klusters --rmin, default 0.4) [FK_REALIGN_RMIN] |
| `--kernel` | `hamming` | klusters: the correlation window (Klusters --kernel, Preferences > Realignment > Correlation window): hamming (default) / hann / gauss = a bell of --kernel-width samples each side of the peak sample; template = the template's own energy profile; none = the whole window (the pre-0.67.9 kernel). Under a window the score is normalized by the energy the window admits at each lag, so a second spike in the window (a collision) cannot steer the lag [FK_REALIGN_KERNEL] — choices: `none`, `gauss`, `hann`, `hamming`, `template` |
| `--kernel-width` | `16` | klusters --kernel-width: half-width of the gauss / hann / hamming window in samples of the recording (default 16 = 0.49 ms at 32,552 Hz; 0 = half the peak position, Klusters' automatic) [FK_REALIGN_KERNEL_WIDTH] |
| `--upsample` | `1` | klusters: cubic-spline upsample factor for sub-sample matching (2 = half-sample lags). With --reextract the .res takes the whole samples and the .rsf beside it the rest, and every space is cut at the sub-sample time (neuro_io.cut_fractional); with --shift-spk the shift is rounded to whole samples |
| `--reextract` | flag (off) | re-extract each spike's window from .fil at the corrected timestamp -> new .spk |
| `--shift-spk` | flag (off) | commit WITHOUT a .fil: circularly roll the existing .spk of each variant by the per-spike integer offset (valid for high-pass .spk; the stderiv transform commutes with a time shift). The no-.fil equivalent of --reextract; pair with --refeaturize to reproject the rolled windows onto .pca. Mutually exclusive with --reextract. |
| `--refeaturize` | flag (off) | reproject the re-extracted/rolled windows onto .pca.<variant> -> new .fet (implies --reextract, or --shift-spk when that is set) |
| `--fil` | — | filtered signal path (default <base>.fil) |
| `--variants` | — | 'all' = every base-rate waveform variant with a .spk for the group (+ the --variant's waveform token; a super-sampled _U<factor> space is never written by a commit -- Klusters' Sync Feature Spaces or ndm_extractspikes --supersample rebuilds it); or a comma list of feature spaces to refresh from .fil (default: standard + stderiv if present). Each is re-derived from the re-extracted raw window: standard=raw; stderiv=SDIFF_ALLPAIRS+temporal-diff; stderiv_C4/_C5 use the session's own spikeDetection.channelGroups[N].sdiffPairs pattern (partner map / reference sets); then projected onto its .pca |
| `--out-stage` (`--out-tag`, `--out`) | `""` | stage tag for committed outputs (default: empty -> overwrite the canonical .res/.clu/.spk/.fet[.<variant>].<group> in place; the realign IS the commit). Pass a tag only if you want a side-by-side copy, e.g. --out-tag realigned |
| `--variant` | `""` | feature variant the .clu/.spk/.fet adhere to (e.g. stderiv_C5): drives which .spk is aligned and which .fet is refreshed, OVERRIDING the variant inferred from the .clu name. The pipeline hard-codes 'stderiv' in the clu path, so a custom-sdiffPairs session (stderiv_C5) needs this to name its real variant instead of leaning on family-matching. The .res stays the single shared copy (resolve_any). (FK_REALIGN_VARIANT) |
| `--out-variant` | — | variant the .res/.clu adhere to (default: inferred from --clu, e.g. stderiv; falls back to standard). There is one .res/.clu under this variant; .spk/.fet are written per feature space in --variants (standard raw, stderiv transform) |
| `--emit-clu` | flag (off) | re-emit the (label-unchanged) clu next to the committed .res/.spk/.fet so the set opens in Klusters as a unit (default on) |
| `--no-emit-clu` | flag (on) | do NOT write the clu. Use when the input --clu is a stage-tagged clu but the outputs commit canonically (--out-tag ''): re-emitting would overwrite the BASE .clu.<variant>.<group> with this stage's labels. The stage clu already exists and its labels are unchanged, so skipping the write keeps the base over-cluster intact. |
| `--recut` | flag (off) | re-cut every variant's windows from the .fil at the CURRENT .res and move no spike (zero offsets): the repair for windows committed with another geometry (before 0.51 a commit cut them one sample after its alignment target) and the refresh after any .res edit. Implies --reextract; pair with --refeaturize and --variants all. The .clu is not re-emitted (no label changes) |
| `--check` | flag (off) | report what a realign of this sort would do and write NOTHING: where the windows on disk hold the spike time against the group's peakSampleIndex - 1 (with a .fil), the spikes it would move, where each unit's template peaks against the target on the windows as they are, and the same-sample spike pairs and inversions in the .res now and after the shift. The commit flags are ignored |
| `--only-clusters` | `""` | realign only these clusters (2,5,9 or @file with one id per line); every other spike keeps its time and window (offset 0). Klusters' automatic realign after an edit touches only the clusters the edit made; fiber-morpho-localize uses this for the clusters of its .morpho sort that merged clusters of the sort |
| `--park-duplicates` / `--no-park-duplicates` | flag (off) | after the shift, move the later spike of every same-unit pair that landed on one sample (two detections of one spike; identical windows) to a new duplicates cluster (the next free id; never 0) in the --clu, in place, as one child atom under it when the clu has its .clc/.clp; with --out-tag (the canonical .res is left alone) only in the clu emitted under the tag. Rows are never removed. Cross-unit pairs are only listed (<base>.realign.<variant>.<group>[.<tag>].tsv). fiber-session's own commit parks; a stand-alone run only lists unless this is set [FK_REALIGN_PARK_DUPS] |
| `--out-res` | — |  |
| `--out-off` | — |  |
| `--chunks` | `""` | FK_CHUNKS: process only these 0-based chunks, e.g. 14-16 or 3,7 ('' = all); the other chunks' spikes go to the reserved clusters 16777116+chunk |
| `--chunk-length` | `12.0` | FK_SESSION_CHUNK_MIN: chunk length in minutes that --chunks counts in |
### `fiber-refine`

Dedup at the imposed refractory, then iteratively split/peel a fine sort into clean units; writes a refined .clu (+ deduped .res).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--sdiff-pairs` | — | override: the group's sdiffPairs pattern, which a stderiv_C<n> .spk was built with (default from YAML) |
| `--in-clu` | — | path to the input sort to refine; default = canonical .clu if present, else a fresh fine sort |
| `--out-method` | `stderiv` | feature space written BEFORE the group (standard\|stderiv\|...); refine operates in stderiv space, so default stderiv |
| `--no-cluster-basis` | flag (off) | ignore the global .pca basis for the split-stage shape features and use a per-call local SVD (legacy behavior) |
| `--out-stage` (`--out`) | `refine` | fiber STAGE written AFTER the group, e.g. 'refine' -> <base>.clu.<out-method>.<group>.refine ('' for none). (was --out-variant; renamed so --out-variant is free for the feature variant, as in fiber-realign) |
| `--emit-hierarchy` / `--no-emit-hierarchy` | flag (on) | after writing the .clu, also emit the .clc/.clp microfiber triple via the fiber-microfiberize identity lift (each fiber = one atom) so the refine output is a hierarchy intrachunk/link can consume; --no-emit-hierarchy writes the flat .clu only |
| `--refr-floor` | — | imposed detection refractory (samples); default = from yaml |
| `--refr-window-ms` | `2.0` | biological/ISI-violation window upper bound (ms); contamination is [floor, window) |
| `--dedup` / `--no-dedup` | flag (off) | run the sub-floor dedup pass (drops near-coincident sub-threshold duplicate detections, ~200-300 spikes). OFF by default: dedup re-indexes the spike list so a deduped clu no longer aligns 1:1 with the canonical .res, which breaks round-tripping of curated clu files. --no-dedup is the explicit off; --dedup re-enables. |
| `--no-residual-split` | flag (on) | disable the final residual-split cleanup (on by default): each output fiber is split on the residual to its shared d(r) when that lowers held-out residual energy beyond a random split of the same cluster |
| `--iters` | `10` | max splitting iterations (cap) |
| `--converge` | flag (off) | stop the splitting phase early once nfib/swBand/enCV are steady (default on) |
| `--no-converge` | flag (on) |  |
| `--converge-tol` | `0.01` | nfib change (fraction) below which an iteration counts as steady |
| `--converge-patience` | `2` | number of consecutive steady iters required to stop |
| `--merge-back` | flag (off) | final contamination-gated merge-back to a reasonable count (default on) |
| `--no-merge-back` | flag (on) |  |
| `--merge-budget` | `1.0` | max merged-cluster [floor,window) band%% to accept a merge |
| `--merge-min-sim` | `0.92` | min median-waveform similarity to consider a merge |
| `--merge-warp-thr` | — | final-merge WARP gate (Omlor-Giese group delay): require the cross-channel correlation of the two clusters' median-template group-delay profiles >= this. On clean well-populated clusters the warp is a very clean signature (g5: same neuron ~0.99, different ~0; it morphs continuously with drift, adjacent-bin change ~0.004), so ~0.9 is safe -- lower --merge-min-sim and set this to recover the last merges without false ones. None (default) = off. |
| `--merge-warp-recall` | — | DRIFT-FRAGMENT recall path for merge-back: also admit a merge when the median-template group-delay (WARP) correlation >= this AND the per-channel amplitude-profile correlation >= --merge-amp-thr, EVEN IF cosine is low. Drift changes waveform shape (dropping cosine) but preserves the per-channel delay+amplitude structure, so this recovers same-neuron fragments cosine misses (g5 over-clusters: warp>=0.9 & amp>=0.7 recovered 323/395 such merges at >=0.976 precision). Refractory budget remains the final gate. None (default) = off; ~0.9. |
| `--merge-amp-thr` | `0.7` | amplitude-profile correlation floor for the --merge-warp-recall path (Omlor-Giese magnitude term) |
| `--merge-warp-resid-thr` | — | single-channel warp-incongruity SUB-gate layered on --merge-warp-thr / --merge-warp-recall: among pairs whose overall group-delay (warp) correlation is already coherent (>=0.85), veto the merge if any ONE channel's group-delay residual (robust Theil-Sen per-channel delay line) exceeds this many samples. warp_correlation is a cross-channel Pearson, so a couple of strong channels can hold it high while one channel betrays a different co-located source; this catches that (especially on the low-cosine warp-recall admits). g5: vetoes ~9%% of warp-coherent merge-admissible pairs at ~1.0. None (default) = off. |
| `--merge-warp-resid-thr-int` | — | cell-type-aware warp-incongruity SUB-gate: threshold for pairs touching an INTERNEURON (narrow trough-to-peak). Interneurons fire fast so their per-channel timing is very stable (offset RMS ~0.23), making a single-channel group-delay residual a real different-source signature -> tighter than pyr (~0.7). Needs raw .spk for cell-typing. Set BOTH _INT and _PYR to enable the dual gate (each falls back to --merge-warp-resid-thr if only one is set). |
| `--merge-warp-resid-thr-pyr` | — | cell-type-aware warp-incongruity SUB-gate: threshold for PYRAMIDAL pairs (wide trough-to-peak). Pyramidal timing jitters more (offset RMS ~0.72), so a larger single-channel residual is benign (~1.3). A pair touching an interneuron uses the stricter _INT threshold. |
| `--merge-mode` | `normalized` | normalized = merge energy levels (neuron count); amplitude = keep them — choices: `normalized`, `amplitude` |
| `--split-min-corr` | `0.93` | shape-distinctness gate: do NOT carve off a split piece / energy bucket whose normalized median waveform correlates >= this with its parent (stops over-fragmenting high-rate units into energy-level clones); 1.0 disables |
| `--fold-off-thr` | — | inter-channel TIMING veto on the knn contaminant-fold: when set, a small group is NOT folded into an amplitude/shape-similar target if their robust (raw xcorr-lag) inter-channel offset profiles differ by more than this many samples -- protects small but timing-distinct cells (e.g. 294 vs 295) from being shattered into a look-alike. g5 calibration: same-cell ~0.11, distinct co-located cells ~0.26, so ~0.2-0.25 catches them. None (default) = off. |
| `--reseed` | `0` | re-run the whole loop (split -> merge -> refit fibers -> reassign) using the refined labels as the next seed, up to N extra passes (e.g. 1 = 2 passes); 0 = single pass |
| `--track-geometry` | flag (off) | record per-fiber geometry (radius/cone/smoothness/bend) at every iteration and write <base>.geom.<group>.npz tracking each final fiber back through the loop |
| `--large` | `800` | only clusters >= this are split each iter |
| `--min-group` | `40` |  |
| `--drop-min` | — | cluster-KEEP floor: clusters smaller than this are dropped to the artifact bin each iteration. Decoupled from --min-group (the split-PIECE floor). Default None = use --min-group (legacy). Set LOW (e.g. 5) so session's small over-split fragments survive to be stitched by intrachunk instead of being discarded. |
| `--var-margin` | `0.05` | min per-channel residual-variance reduction to accept a gated sub-split |
| `--brr-tol` | `0.3` | max allowed increase (pp) in [floor,window) refractory for a gated sub-split |
| `--var-peak` | `2.0` | var-split trigger (max/median channel variance) |
| `--split-var-mult` | `0.0` | curator split-variance gate: only attempt to split a cluster whose top-3 whitened-feature variance exceeds this multiple of the median over splittable clusters. From the g5 curation log, split-source clusters carry ~3.6x the median feature variance (and kurtosis/ISI are NOT the trigger), so ~1.5-2.0 matches the curator; below it clusters pass through unsplit. 0 (default) = off (no variance prefilter). |
| `--var-depth` | `4` |  |
| `--dip-realign` | flag (off) | realign each dipsplit node to its own median (per-step; default on) |
| `--no-dip-realign` | flag (on) |  |
| `--rkk-realign` | flag (off) | interleave rkk (CEM) with per-cluster realignment (default on) |
| `--no-rkk-realign` | flag (on) |  |
| `--rkk-realign-iters` | `2` |  |
| `--rkk-delete` | flag (off) | rkk (CEM) culls sub-min-group clusters during the split (default on) |
| `--no-rkk-delete` | flag (on) | keep small (non-singular) rkk sub-clusters instead of dissolving them -- stops the size-cull from shedding spikes that the cascade then sends to the residual/artifact bin. Use when too many spikes land in the artifact cluster. |
| `--ccg-refrac-ms` | `0.0` | curation-independent veto: reject a split the refractory cross-correlogram calls spurious (one neuron) where it has power; 0 = off. ~1.5 to enable. Abstains (no effect) at low firing rates. |
| `--ab-reclaim` / `--no-ab-reclaim` | flag (off) | after merge_back, run the targeted A/B contamination reclaim: move a host cluster's spikes into a clean, DISTINCT donor when their realigned shape matches the donor (refractory-safe, per-spike, reclaim-only). Recovers foreign spikes a non-co-firing contaminant leaves invisible to the refractory metric. Default off. |
| `--ab-distinct` | `0.93` | A/B reclaim: max donor/host template shape-corr to treat them as two cells (>= this is one cell -> merge_back, not reclaim). Validated knee ~0.93. |
| `--ab-abs` | `0.5` | A/B reclaim: absolute shape-corr a spike must reach to the donor template to move. |
| `--ab-margin` | `0.05` | A/B reclaim: how much better a spike must match the donor than its host to move (bounds false-grab of the host's own spikes). |
| `--ab-min` | `10` | A/B reclaim: minimum spikes a donor must reclaim from one host to commit the move. |
| `--ab-sigcap` | `2000` | A/B reclaim: cap on spikes used to estimate each cluster's median TEMPLATE (not its membership/scoring). A ~2000-spike sample matches the full template to ~1e-3 while avoiding the iterated align on whole-session merged clusters (tens of thousands of spikes) -- the pass's bottleneck in whole-session mode. 0 = no cap (use all spikes). |
| `--ab-jobs` | `1` | A/B reclaim: worker threads for the per-cluster template precompute (the align bottleneck). Result is identical for any value (templates are sampled before the parallel work). 1 = serial. Helps in WHOLE-SESSION mode (big clusters); in chunked mode clusters are small so it barely matters. |
| `--rkk-first` | flag (on) | restore the old cascade order (rkk before dip-bisection); default is dip-first, which targets the single high-margin dip axis welds separate on |
| `--nudge-split` | flag (off) | split temporally-offset overlaid units in low-amp clusters by alignment lag (residual-neutral; for from-scratch/coarse sorts, default off) |
| `--nudge-max` | `3` |  |
| `--nudge-amp-pct` | `40.0` |  |
| `--nudge-min-channels` | `4` |  |
| `--nudge-alpha` | `0.01` |  |
| `--knn-k` | `20` |  |
| `--knn-thr` | `0.3` | K-NN majority fraction to peel a spike |
| `--knn-minref` | `50` |  |
| `--knn-minnew` | `30` |  |
| `--knn-dims` | `16` |  |
| `--fold-thr` | `0.9` | non-normalised median-xcorr above which a peeled bucket is folded (else kept as new) |
| `--fine-algo` (`--fine-method`) | `gmm` | method for the initial fine sort when no --in-clu is given (rkk = masked-EM KlustaKwik, the same cluster_chunk_fine backend fiber-session's --fine-algo uses) — choices: `gmm`, `rkk`, `fiber`, `none` |
| `--chunk-minutes` (`--chunk-min`) | `0.0` | drift-aware mode: window the session into CORE chunks of this many minutes, refine each in its own whitened frame, and link fibers across windows by overlap-anchor; 0 = single whole-session pass (assumes stationary) |
| `--chunk-overlap-minutes` | `1.0` | overlap between adjacent windows used for overlap-anchor linking (drift-aware mode) |
| `--chunk-jobs` | `1` | parallel worker PROCESSES over chunks in drift-aware mode (default 1 = serial). Chunks are independent (own whitener + refine), so this is the main speedup for a chunked run; the cross-window link runs serially after. Workers re-open the .spkD/.fil memmaps, so memory is bounded. No effect in whole-session mode (--chunk-minutes 0). |
| `--bundles` | flag (off) | drift-aware mode: also write <base>.bundles.<group>.npz (per-chunk un-whitened template curves per global fiber) for the fiber-view-gui bundle table |
| `--legacy-link` | flag (off) | use the old overlap-only link_chunks (no geometry/timing veto) |
| `--min-anchor` | `20` | min shared overlap spikes to link two per-chunk fibers (strict linker) |
| `--link-continuity` | flag (off) | drift-aware mode: after overlap-anchor linking, bridge sparse fibers that share too few overlap spikes using a drift-predicted, signature-gated continuity fallback |
| `--continuity-sig-thr` | `0.6` | min template cosine to allow a continuity bridge (signature gate; default 0.6) |
| `--continuity-depth-gate` | `14.0` | max drift-predicted depth error (per chunk of gap) for a continuity bridge |
| `--continuity-max-gap` | `2` | max chunk gap a continuity bridge may span (default 2) |
| `--gpu` | flag (off) |  |
| `--feature-align` | — | feature-building alignment: xcorr (default) or centroid (pure, no refine -- adds the trough-position-vs-asymmetry structure to the clustering/linking features). Does NOT touch committing alignment or fiber-realign. Overrides the FIBER_ALIGN env var. — choices: `xcorr`, `centroid` |
| `--dedup-strict` / `--no-dedup-strict` | flag (on) | when a dedup removes spikes, every live per-spike file of the group is subset too. A live file at a third row count (neither pre- nor post-dedup) is a stale leftover from an earlier extraction that CANNOT be subset by this mask; by default it is quarantined aside (.stalebkp) and regenerated. --no-dedup-strict leaves such files in place instead; --dedup-stale error restores a hard failure. |
| `--dedup-stale` | — | explicit policy for stale leftover per-spike files at a third row count. Default (unset) QUARANTINES them aside as <file>.stalebkp -- non-destructive, leaves the group consistent, and the stage regenerates them. error = hard-fail (old strict behavior); skip = leave them (= --no-dedup-strict). Default follows --dedup-strict. — choices: `error`, `skip`, `quarantine` |
| `--subsample` / `--no-subsample` | flag (off) | enable (--subsample) or disable (--no-subsample) realign's per-spike sub-sample (parabolic) refine in the feature build; default leaves the FIBER_SUBSAMPLE env var / lever untouched (off). Reaches pool workers. |
### `fiber-peel`

fiber-peel: consolidate over-split refine fragments by footprint cosine gated by the refractory cross-CCG.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--cpos-method` | `stderiv` |  |
| `--cpos-stage` | `refine` |  |
| `--clu-method` (`--method`) | — |  |
| `--clu-stage` (`--in`) | — |  |
| `--out-stage` (`--out`) | — | output clu stage (default: same as input == in-place relabel) |
| `--foot-hi` | `0.97` | anneal start: strict footprint-cosine for the first, most certain merges |
| `--foot-lo` | `0.9` | anneal floor: loosest footprint-cosine accepted (best g5 result at 0.90) |
| `--anneal-steps` | `4` |  |
| `--refrac-ms` | `2.0` | refractory half-window (ms) for the veto cross-CCG |
| `--refrac-thr` | `0.3` | coincidence-ratio above which the pair is two cells (veto) |
| `--refrac-min-exp` | `5.0` | min expected coincidences for the veto to be powered (else abstain -> merge allowed) |
| `--refrac-censor-ms` | `0.0` | censor window (ms) dropping duplicate detections of one spike |
| `--min-n` | `15` | min spikes for a fragment to participate |
| `--burst-foot-lo` | `0.0` | burst pass: pairs with this <= footprint cosine < --foot-lo merge only on a powered refractory dip AND the complex-spike burst signature in the cross-CCG (0 = off) |
| `--burst-ms` | `2,15` | burst window (ms): the smaller fragment follows the larger by lo..hi |
| `--burst-base-ms` | `50,150` | flank window (ms, both sides) giving the expected cross-CCG rate |
| `--burst-alpha` | `0.01` | significance for the forward peak (Poisson) and the ordering (binomial) |
| `--burst-ratio` | `2.0` | forward count must reach this multiple of the flank expectation |
| `--burst-min-count` | `10` | min forward+backward pairs to test the burst signature (else abstain) |
### `fiber-cpos`

Write a per-spike cluster-position sidecar (.cpos) by localizing each cluster's median RAW template (monopole+dipole).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--peak` | `16` | peak sample index within the window |
| `--spk` | — | path to a STANDARD/raw .spk (preferred over .fil); never the stderiv .spkD |
| `--spk-method` | `standard` | method of the raw .spk to resolve: <base>.spk.<spk-method>.<elec> |
| `--fil` | — | path to raw .fil (fallback if no standard .spk) |
| `--fil-offset` | `0` | first absolute sample of the .fil (0 for full recording) |
| `--clu-method` (`--method`) | `stderiv` | source-clu feature space BEFORE the group (standard\|stderiv\|...) |
| `--clu-stage` (`--in`) | `refine` | source-clu fiber STAGE AFTER the group: read <base>.clu.<clu-method>.<elec>.<clu-stage> |
| `--in-clu` | — | explicit .clu path (overrides --clu-method/--clu-stage) |
| `--out-method` | — | cpos method BEFORE the group (default: mirror --clu-method) |
| `--out-stage` (`--out`) | — | cpos fiber STAGE AFTER the group (default: mirror --clu-stage) |
| `--min-spikes` | `15` |  |
| `--max-spikes` | `20000` | spikes per cluster its template and position are taken from (seeded random sample; 0 = all). Bounds memory: a 380k-spike cluster in float64 alone is ~1.3 GB |
| `--no-dipole` | flag (off) |  |
| `--no-templates` | flag (off) | skip per-cluster median templates in the .clusters.npz |
| `--amp-algo` (`--amp-method`) | `pc1` | per-channel amplitude profile for the position inverse: pc1=rank-1 denoised template (default, sharpest footprint + most precise), wave=median-waveform ptp, ptp=median per-spike ptp (legacy; ~4-sigma noise floor on far channels flattens the footprint). — choices: `pc1`, `wave`, `ptp` |
| `--amp-basis` | `auto` | amplitude basis the gate-facing positions use: 'pca'=read .pca.standard.<elec> (PC1 score per channel = the .fet amplitude); 'fit'=group basis from .spk; 'auto'=pca if present else fit; 'none'=per-cluster SVD — choices: `auto`, `pca`, `fit`, `none` |
| `--no-amp-basis` | flag (off) | alias for --amp-basis none (per-cluster SVD) |
| `--nboot` | `0` | bootstrap draws for the depth/distance percentile CIs (z_lo/z_hi/y_lo/y_hi). This loop is ~5x the rest of the cost (the dominant runtime); positions (x0,y0,z0,A) and the energy-tercile depth-shift do NOT use it. Use --nboot 0 for identical positions ~5x faster (analytic sig_y is still written; the percentile CIs become NaN). |
| `--probe` | — | probe file(s) for geometry (else from chunk xy via YAML) |
### `fiber-intrachunk`

Collapse over-split fragments within each chunk into units (stderiv cosine + offset + depth).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--probe` | — | probe file(s) for on-the-fly localization when no fiber-cpos table exists (else the probe named in <session>.yaml) |
| `--cpos-method` | `stderiv` |  |
| `--cpos-stage` | — | positions (.cpos) stage tag; default follows --clu-stage, else 'refine' |
| `--clu-method` (`--method`) | — |  |
| `--clu-stage` (`--in`) | — |  |
| `--chunk-minutes` (`--chunk-min`) | `12.0` |  |
| `--gate` | (from config) | shape gate: cosine\|mmd\|kcov\|cfiber\|band (default band: energy-scaled median+/-sigma overlap) — choices: `cosine`, `mmd`, `kcov`, `cfiber`, `band` |
| `--cos-thr` | (from config) | cosine recall prefilter |
| `--off-thr` | (from config) | inter-channel offset RMS gate (samples) |
| `--depth-gate` | (from config) | depth gate (um) |
| `--amp-gate` | (from config) | absolute log-amplitude (energy) gate, natural log; ln(3)=1.1 -> 3x (0=off) |
| `--amp-band-gap` | (from config) | post-linkage amplitude-band partition (0=off): split a unit's atoms where the sorted log2 CEILING gap exceeds this. Ceilings = median best-channel p2p of each atom's top AMP_BAND_TOP fraction on the raw .spk.standard -- the un-adapted top of the adaptation ladder -- so the same-cell tolerance is tight (~1.3x = 0.33 log2 measured) where whole-cluster amplitude is adaptation-confounded (the 3x amp_gate). Covers EVERY linkage incl. 'ms', which carries no pairwise amplitude gate at all. 0.4 measured best on g6 (+2.6pp GT purity, completeness unchanged). Inert without .spk.standard. |
| `--amp-band-top` | (from config) | top fraction of an atom's spikes (by best-channel p2p) defining its ceiling |
| `--amp-band-min` | (from config) | min atom spikes to ANCHOR a band; smaller atoms attach to the nearest band |
| `--recut-gate` | (from config) | post-linkage median-residual KlustaKwik denoise of every unit: '' off \| all \| dip \| giqr. 'all' recuts every unit >= RECUT_MIN_SPK (surveyed g6: 40 units improved GT purity >2pp, none hurt -- kk's model selection + the component floor are the quality control at UNIT level, but chain-scored 'all' over-splits drifting cells: ARI 0.188 -> 0.144). 'giqr' (own-gain IQR) is the measured sweet spot -- it recuts only amplitude-impure units: +4.3pp GT purity with ARI UP (0.190), vs 'dip' +2.5pp/0.189 and 'all' +5.7pp at heavy ARI/completeness cost (terminal pre-curation use only) — choices: ``, `all`, `dip`, `giqr` |
| `--recut-dims` | (from config) | residual-PCA features fed to the recut KlustaKwik round |
| `--recut-rounds` | (from config) | max recut passes per unit lineage (products are re-tested -- the curator's double round) |
| `--recut-min-n` | (from config) | min spikes for a recut component to become a unit; smaller components and kk's noise bucket shed to reserve |
| `--recut-min-spk` | (from config) | min unit spikes to attempt a recut |
| `--recut-alpha` | (from config) | gate 'dip': Hartigan dip p on the residual PCs below this = recut |
| `--recut-giqr` | (from config) | gate 'giqr': own-gain IQR above this = recut |
| `--refrac-ceiling` | (from config) | reject merge if combined 2ms-ISI violation > this percent (empty=off) |
| `--pre-merge-cos` | (from config) | pre-collapse obvious mutual-NN pairs at cosine>=this (0=off) |
| `--iter` | (from config) | iterate group->re-estimate->regroup this many passes (1=single pass); >1 keeps the tight gate but re-merges DENOISED units across passes, consolidating over-split fragments a single pass leaves. Early-converges when a pass merges nothing (g5: 5 -> ~1124). Left at 1 in production; the exp config opts in (FK_INTRA_ITER). |
| `--linkage` | (from config) | complete\|dynamic\|ms\|kk — choices: `complete`, `dynamic`, `ms`, `kk` |
| `--kk-dims` | (from config) | kk linkage (MW-cluster + median-residual KlustaKwik): PCs of the median-residual waveform used to split within each MW group (0 or >=ncol = all). Reduced dims keep the split sensitive to the dominant between-cell deviation. |
| `--kk-mw-thr` | (from config) | kk linkage: median-waveform grouping cut = 1 - cosine; atoms whose windowed median waveforms are within this cosine distance group together (complete-linkage, so EVERY pair must be within it). 0.10 -> group only atoms with median-waveform cosine >= 0.90. Lower = stricter grouping (less merging); this wall is what prevents pooling distinct cells. |
| `--kk-win` | (from config) | kk linkage: half-window (samples each side of the peak) the waveform is cropped to BEFORE the median-waveform cosine and the median-residual SVD -- focuses both on the peak region and drops the flat baseline tails (validated: cleaner refractory than the full 42-sample window). |
| `--kk-min-size` | (from config) | kk linkage: KlustaKwik min cluster size for the within-group split. |
| `--kk-big` | (from config) | kk linkage: atoms with >= this many spikes are 'big' (kept as grouping anchors); smaller atoms are folded into the nearest big atom by gated median-waveform cosine, or reserved if none matches. fiber_stochastic emits mostly tiny atoms, so this fold is what brings the singles into the fold and prevents the over-split. |
| `--kk-fold-thr` | (from config) | kk linkage: a small atom folds into the nearest big atom only if their windowed median-waveform cosine >= this; else it goes to the reserve (id 1). This gate is the reject option a Mahalanobis assignment lacks -- a tiny fragment of a real cell folds in, a tiny distinct/noise atom stays out (holds zero false-merge). |
| `--kk-strip` | (from config) | kk linkage: per-channel polynomial-coefficient contamination strip run after the split (0 = off, 1 = on; ON by default). Fits each spike's per-channel waveform with a Legendre polynomial (smooths per-sample stderiv noise into stable coeffs) and moves robust-z outlier spikes to the reserve. Cleans most contaminated units while keeping clean units usable (raw per-sample strips cannot -- stderiv self-correlation ~0.6 drowns the signal). |
| `--kk-strip-deg` | (from config) | kk linkage: Legendre polynomial degree for the per-channel strip (validated: 4 best; 3 under-cleans, 5 over-strips). |
| `--kk-strip-z` | (from config) | kk linkage: robust-z (MAD-scaled) threshold on the per-channel polynomial coefficients; a spike is a per-channel outlier if any coefficient exceeds this. |
| `--kk-strip-maxbad` | (from config) | kk linkage: a spike is stripped to the reserve if it is a polynomial-coeff outlier on MORE than this many signal channels (0 = strictest). |
| `--align-lag` | (from config) | merge-time best-lag half-window, NATIVE samples (0=off) |
| `--align-upsample` | (from config) | cubic-spline upsampling factor for the align-lag search |
| `--cfiber-q` | (from config) | cfiber self-calibration quantile |
| `--cfiber-null` | (from config) | cfiber split-half null basis: order\|energy — choices: `order`, `energy` |
| `--band-thr` | (from config) | gate='band': min energy-scaled median+/-sigma band-overlap IoU to merge (empty -> 0.5) |
| `--cfiber-thr-floor` | (from config) | absolute floor on the self-calibrated cfiber threshold (0=off) |
| `--sig-cap` | (from config) | per-fragment spikes for the mean template (empty = no cap) |
| `--warp-thr` | (from config) | group-delay WARP coherence gate (Omlor-Giese): merge only if the cross-channel correlation of the two fragments' per-channel group-delay profiles >= this. Same-neuron warps cohere; co-located different cells anti-correlate. Group-delay is noisy at low spike count -> use LOW (~0.3). empty=off. |
| `--warp-resid-thr` | (from config) | single-channel warp-incongruity SUB-GATE (layers on warp_thr): among already-coherent pairs (corr>=0.85), veto if any ONE centroid-range channel's group-delay residual (Theil-Sen line) > this many samples -- a strong-channel-masked different source. g5 knee ~1.0. empty=off. |
| `--off-thr-int` | (from config) | DUAL gate: offset RMS threshold for suspected INTERNEURON pairs (narrow trough-to-peak). Fast cells have stable offsets (~0.23) so off_thr=1.0 is inert; tighten to ~0.5. Needs raw .spk for cell-typing. empty=off (use off_thr). |
| `--off-thr-pyr` | (from config) | DUAL gate: offset RMS threshold for suspected PYRAMIDAL pairs (wide trough-to-peak); ~1.0. Set BOTH off_thr_int and off_thr_pyr to enable the dual gate; mixed pairs use the stricter. empty=off. |
| `--cons-mode` | `off` | FK_INTRA_CONS_MODE > FK_CONS_MODE: which consolidation passes run (default off) — choices: `off`, `strip`, `knn`, `both`, `shed` |
| `--cons-max-dist` | `0.5` | FK_CONS_MAX_DIST (default 0.5) |
| `--cons-gmin` | `0.0` | FK_CONS_GMIN (default 0.0) |
| `--cons-gmax` | `10.0` | FK_CONS_GMAX (default 10.0) |
| `--cons-chan` | `0.0` | FK_CONS_CHAN (default 0.0) |
| `--cons-margin` | `0.85` | FK_CONS_MARGIN (default 0.85) |
| `--cons-own-q` | `0.9` | FK_CONS_OWN_Q (default 0.9) |
| `--cons-tgt-q` | `0.9` | FK_CONS_TGT_Q (default 0.9) |
| `--cons-tgt-scale` | `1.25` | FK_CONS_TGT_SCALE (default 1.25) |
| `--cons-twin` | `0.93` | FK_CONS_TWIN (default 0.93) |
| `--cons-tpl-cap` | `1024` | FK_CONS_TPL_CAP (default 1024) |
| `--cons-min-tpl` | `8` | FK_CONS_MIN_TPL (default 8) |
| `--cons-iters` | `1` | FK_CONS_ITERS (default 1) |
| `--cons-cap-amp` | `0.0` | FK_CONS_CAP_AMP (default 0.0) |
| `--cons-pure-iqr` | `0.0` | FK_CONS_PURE_IQR (default 0.0) |
| `--cons-agg-iqr` | `0.0` | FK_CONS_AGG_IQR (default 0.0) |
| `--cons-agg-every` | `3` | FK_CONS_AGG_EVERY (default 3) |
| `--cons-agg-minnew` | `30` | FK_CONS_AGG_MINNEW (default 30) |
| `--cons-agg-vac` | `0` | FK_CONS_AGG_VAC (default 0) |
| `--cons-tpl-align` | `0` | FK_CONS_TPL_ALIGN (default 0) |
| `--cons-park-min` | `0` | FK_CONS_PARK_MIN (default 0) |
| `--cons-shed-k` | `3.0` | FK_CONS_SHED_K (default 3.0) |
| `--cons-shed-min` | `40` | FK_CONS_SHED_MIN (default 40) |
| `--cons-knn-k` | `20` | FK_CONS_KNN_K (default 20) |
| `--cons-knn-thr` | `0.3` | FK_CONS_KNN_THR (default 0.3) |
| `--cons-knn-minref` | `50` | FK_CONS_KNN_MINREF (default 50) |
| `--cons-knn-minnew` | `30` | FK_CONS_KNN_MINNEW (default 30) |
| `--cons-knn-dims` | `16` | FK_CONS_KNN_DIMS (default 16) |
| `--cons-fold-thr` | `0.9` | FK_CONS_FOLD_THR (default 0.9) |
| `--cons-scorr` | `0.93` | FK_CONS_SCORR (default 0.93) |
| `--cons-off-thr` | `0.0` | FK_CONS_OFF_THR (default 0.0) |
| `--cons-resid-k-on` | `0.0` | FK_CONS_RESID_K_ON (default 0.0) |
| `--cons-resid-k-off` | `0.0` | FK_CONS_RESID_K_OFF (default 0.0) |
| `--cons-resid-win` | `0` | FK_CONS_RESID_WIN (default 0) |
| `--cons-resid-mingain` | `0.25` | FK_CONS_RESID_MINGAIN (default 0.25) |
| `--cons-resid-min` | `200` | FK_CONS_RESID_MIN (default 200) |
| `--cons-resid-iqr-max` | `0.0` | FK_CONS_RESID_IQR_MAX (default 0.0) |
| `--cons-resid-iqr-min` | `0.0` | FK_CONS_RESID_IQR_MIN (default 0.0) |
| `--cons-resid-align` | `chunk` | FK_CONS_RESID_ALIGN: which alignment the residual strip scores in (default chunk) — choices: `chunk`, `cluster`, `stored` |
| `--profile` | `default` | fallback profile for any intrachunk knob left unset in CLI/env/<session>.yaml: 'recommended' = the tuned pipeline baseline (cfiber gate, amp-gate 1.1, refrac 1.0, pre-merge 0.97, sig-cap 8000); 'default' = the conservative library baseline. — choices: `default`, `recommended` |
| `--off-n-ref` | — | SNR-adaptive offset gate: spike count at which --off-thr applies as-is; loosens ~1/sqrt(n) below it (recommend ~150). Omit for flat off_thr. |
| `--off-ceil` | `2.0` | cap on the adaptive offset tolerance (default 2.0; ~95%% same-neuron knee). |
| `--split-min-sil` | `0.12` | ms linkage: min silhouette to accept a split. |
| `--split-min-n` | `40` | ms linkage: min spikes per split sub-unit. |
| `--var-env-mult` | `3.0` | dynamic linkage: single-unit variance envelope = this * median fragment variance; blocks merges that push a unit's spread past it (permits the growth de-fragmentation needs, caps over-growth). |
| `--ccg-thr` | `1000000000.0` | dynamic linkage: max cross-CCG refractory ratio to admit a merge. DEFAULT OFF (1e9): a simple refractory-dip requirement is WRONG-SIGNED for de-fragmentation -- same-neuron over-split fragments (time-shift dups, and amplitude-splits of bursting cells whose spikes attenuate through the burst) show a short-lag cross-CCG PEAK, not a dip, so a low threshold rejects true merges (g5: collapses 1243->1850). Left as scaffolding; a correct temporal term needs duplicate-coincidence vs distinct-co-activity. |
| `--ccg-win` | `2.0` | dynamic linkage: cross-CCG refractory half-window (ms). |
| `--cfiber-thr` | — | gate='cfiber' shape-distance threshold; default None self-calibrates from per-fragment split-half nulls at --cfiber-q. |
| `--min-n` | `12` |  |
| `--boundary-minutes` | `3.0` | half-window (min) of straddling spikes for the overlap backbone anchor (--emit-units) |
| `--backbone-std-cos` | `0.75` | STANDARD median-template cosine a backbone pair must also clear (--emit-units). The stderiv boundary match is near-blind to depth/amplitude; this co-gate on the raw axis rejects the different-unit anchors it lets through. 0 disables. |
| `--backbone-warp` | — | optional Omlor-Giese group-delay coherence a backbone pair must also clear. OFF by default: on octrodes most units span <=2 channels so group-delay is degenerate (non-discriminative). Set only if energy spreads over >=3 channels. |
| `--out-stage` (`--out`) | — | output .clu stage (default: <clu-stage>_intrachunk) |
| `--emit-units` | flag (off) | also write a <...>.units.npz unit-signature table for fiber-link |
| `--no-provenance` | flag (on) | skip the .merge.tsv per-merge provenance sidecar (default: write it) |
### `fiber-link`

Link per-chunk fragments into tracked units (position fingerprint + A anchor + template co-gate).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--cpos-method` | `stderiv` |  |
| `--cpos-stage` | `refine` |  |
| `--clu-method` (`--method`) | — | source .clu method (default: mirror --cpos-method) |
| `--clu-stage` (`--in`) | — | source .clu stage (default: mirror --cpos-stage) |
| `--chunk-minutes` (`--chunk-min`) | `12.0` |  |
| `--cos-thr` | `0.975` |  |
| `--pos-thr` | `1.5` |  |
| `--max-shift` | — | cap (um) on the drift shift a single cross-chunk link may bridge: skip a chunk-pair whose estimated drift \|D(c+g)-D(c)\| exceeds this. Restricts linking to low-drift spans and leaves high-drift boundaries split into separate collinear time-bands (rejoin by ISI). Off by default (unbounded); set small to only auto-link the low-drift regions. |
| `--off-thr` | `1.0` | inter-channel offset RMS co-gate (samples); <=0 disables |
| `--amp-gate` | `0.0` | absolute log-amplitude gate (natural-log units): veto a cross-chunk link whose two fragments differ in log-energy by more than this (0 = off, default). A is treated as a drift-stable anchor, so a large energy jump between linked fragments is suspect; the cosine/cfiber co-gates are amplitude-invariant and cannot catch it, and logA is otherwise only one standardized term in the pos_thr fingerprint. This is an absolute, un-pooled cap. |
| `--align-lag` | `0` | sub-sample template re-registration half-window (native samples; 0 = off) applied before the cosine gate. The integer mutual_center leaves a fractional-sample residual that drops a true same-neuron cross-chunk cosine under threshold; re-registering recovers it (g5: +25% of admitted links). Mirrors fiber-intrachunk's --align-lag. |
| `--align-upsample` | `1` | cubic-spline upsampling factor for the --align-lag search (1 = native-rate). |
| `--primary-amp-frac` | `0.0` | restrict the cosine gate to the channels BOTH fragments treat as primary (peak-to-peak >= this fraction of the template's own max; 0 = off, full template). On an octrode the near-threshold channels carry mostly noise and decorrelate true same-neuron pairs; the intersection (g5 median 5 of 8 channels) lifts those links over threshold. ~0.3. |
| `--tan-thr` | — | energy-tangent (microfiber) co-gate: require the cosine of the two fragments' energy-direction tangents (high-energy minus low-energy template) >= this. A precision guard on the recall lifted by --primary-amp-frac; needs a per-fragment 'tangent' array in the cpos/units table (emitted by fiber-cpos/-intrachunk). None = off. ~0.5. |
| `--linkage` | `cogated` | merge method: 'cogated' (default; per-pair mutual-NN position + offset + cosine veto stack) or 'spectral' (global graph_link affinity + normalized-Laplacian eigengap partition -- transitivity-aware, robust to the per-pair gate miscalibration that leaves high-cosine blocks unmerged). EXPERIMENTAL. — choices: `cogated`, `spectral` |
| `--bundle` | `chunkexcl` | cross-chunk bundling: 'chunkexcl' (default; cosine-ordered union-find with the same-chunk-collision guard only) or 'varbound' (energy-seeded, variance-bounded agglomeration -- orders high-energy fragments first and refuses a merge that spreads a bundle's template variance past a single-neuron envelope, stopping the single-linkage chaining where a high-cosine-but-distinct cross edge welds two units that never share a chunk). — choices: `chunkexcl`, `varbound` |
| `--var-allow` | — | varbound: explicit template PC-variance boundary (default: self-calibrate from the high-energy backbone edges at link time). |
| `--var-scale` | `1.0` | varbound: multiply the variance boundary to dial the operating point (>1 merges more, <1 splits more); applies to both the self-calibrated and explicit boundary. |
| `--n-pc` | `12` | varbound: number of template principal components defining the variance space. |
| `--warp-amp-thr` | — | Omlor-Giese amplitude-profile floor (eq.10) -- full warp criterion with --warp-thr (more discriminative on co-located look-alikes than group-delay alone; ''/unset=off) |
| `--warp-resid-thr` | — | single-channel warp-incongruity ceiling (samples) -- sub-gate on warp-coherent pairs (catches a co-located source one channel's group delay betrays; unset=off) |
| `--warp-thr` | — | spatio-temporal WARP continuity co-gate (Omlor-Giese group delay): require the cross-channel correlation of two candidates' per-channel group-delay profiles >= this to link them. A neuron's warp morphs CONTINUOUSLY with drift (g5: adjacent-chunk change ~0.004) while different co-located cells anti-correlate (260x separation), so this vetoes false links that share gross shape. None (default) = off; ~0.9 is safe on the clean per-chunk unit templates the linker sees. |
| `--max-gap` | `2` | max chunk skip for the fingerprint pass (2 bridges single-chunk dropouts) |
| `--max-resid` | `0.08` |  |
| `--min-n` | `20` |  |
| `--min-snr` | `0.0` | gate linkable fragments on waveform SNR (needs snr in the cpos table; 0=off) |
| `--min-a` | `0.0` | absolute amplitude (A) floor on linkability, seeds included: drop noise-floor (A~1) fragments so a backbone pair cannot weld a noise unit into a huge-amplitude bundle (0=off). 'auto' picks the floor from the gap between the clip pile-up and the real-unit mass (per-session; leaves a clean session ungated) |
| `--amp-span` | `0.0` | varbound bundler: refuse a non-seed union whose bundle logA span would exceed this (natural-log units, e.g. ln(6)=1.79 for 6x; caps <=4x-per-link amplitude chaining; 0=off) |
| `--from-units` | — | link a fiber-intrachunk <...>.units.npz (per-chunk units) instead of raw cpos fragments |
| `--refine-trajectory` | flag (off) | post-pass: fit per-bundle depth + PCA-feature trajectories, resolve same-chunk-conflict merges, and attach units lying on a bundle's path |
| `--allow-chunk-clash` | flag (off) | disable chunk-exclusive bundling (default OFF: a bundle may not hold two same-chunk units; the exclusion vetoes provable chained over-merges). |
| `--traj-ext-min` | `0.0` | minutes an attach may extend beyond a bundle's member time span (0=interpolation only; ~chunk length allows extrapolation-based extension) |
| `--cfiber-thr` | — | cfiber shape co-gate: veto a candidate whose affine-invariant cfiber shape distance exceeds this (drift-invariant complement to the cosine gate). Fixed value. |
| `--cfiber-q` | — | enable the cfiber co-gate with the threshold self-calibrated at link time to this quantile of the overlap-backbone same-unit shape distances (e.g. 0.90; needs --from-units). |
| `--out-stage` (`--out`) | — | output .clu stage (default: <clu-stage>_linked) |
| `--gt-clu` | — | ground-truth .clu to score the clustering before vs after linking |
| `--gt-res` | — | .res for the ground truth (timestamp alignment if it covers a window) |
| `--overlap-refrac-ms` | `0.0` | DEFAULT OFF. >0 enables a power-aware refractory veto on the chunk-OVERLAP region: a candidate cross-chunk link is vetoed if, in the time window the two fragments share, their spikes coincide at chance level (two neurons) rather than showing a refractory dip (one neuron). Censors zero-lag duplicate detections; abstains (keeps the link) when underpowered, so it only ever removes well-supported wrong links. Needs sr + .res; abstains on sparse data (g5). Only the default 'cogated' linkage is gated. |
| `--overlap-refrac-thr` | `0.3` | coincidence ratio above which the overlap test reads 'two neurons' and vetoes (default 0.3) |
| `--overlap-censor-ms` | `0.4` | zero-lag censor band for the overlap test -- removes the same-spike duplicate detections that the overlapping chunks make of one neuron (default 0.4 ms) |
| `--overlap-min-exp` | `5.0` | min expected overlap-window coincidences to have power; below this the test abstains (default 5) |
| `--dr-candidates` | flag (off) | NEW: generate cross-chunk candidates by template-DR (PCA) nearest-neighbour instead of physical-position mutual-NN (g5: candidate cosine 0.966/69%% clean vs 0.888/23%%). The full co-gate stack still filters; this only improves the candidate set. |
| `--dr-thr` | — | DR-space NN distance cap (default none; co-gate filters) |
| `--dr-k` | `10` | template-DR dimensionality (default 10 ~ 96%% var on g5) |
| `--drift-algo` (`--drift-method`) | `accumulated` | NEW: 'global' solves drift by maximizing template-anchor collinearity with a Laplacian-smoothness term (+ distance attenuation if the cpos table has 'dist'); 'accumulated' = legacy consecutive xcorr (compounds on sparse partitions) — choices: `accumulated`, `global` |
| `--no-provenance` | flag (on) | skip the .merge.tsv per-merge provenance sidecar (default: write it) |
| `--complete-edge` | flag (off) | NEW: rescue truncated / channel-shifted footprints in the cosine gate by spatial drift registration + own-structure off-probe completion (g5: lifts a truncated pair 0.83->0.91; taken as max with the plain cosine, so it never lowers a good match) |
| `--channel-pitch` | `20.0` | axial channel pitch (um) for --complete-edge |
| `--complete-field` | `inv_sq` | spatial field model for off-probe completion (1/r^2 default) — choices: `inv_sq`, `inv` |
| `--complete-edge-frac` | `0.5` | array-end amplitude fraction above which a footprint counts as truncated |

## Alternative / drift linkers

### `fiber-anchor-link`

Link fiber-session fragments across chunks, SEEDED by the overlap anchors (links established from
the same physical spikes in the chunk overlap, correct by construction) and gated on a null
calibrated from the session itself: within-chunk pairs are different cells by construction and set
the floor at the requested false-positive rate.  Gates run on the candidate pool BEFORE
mutual-nearest-neighbour selection; writes .clu plus the .clc/.clp hierarchy.

Positional: `args`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--clu-method` (`--method`) | `stderiv` | fragment .clu feature space (before the group) |
| `--clu-stage` (`--in`) | `fiber_session` | fragment .clu stage tag |
| `--in-clu` | — | explicit fragment .clu path (overrides --clu-method/--clu-stage) |
| `--frag-layer` | `atoms` | which layer of the source stage is the fragment layer: 'atoms' (default) prefers the .clc sibling -- the overlap anchors index .clc labels; 'units' reads the stage's FLAT .clu, so the linker consolidates the stage's UNITS (e.g. fiber-intrachunk output) instead of re-linking its atoms from scratch. An explicit --in-clu overrides both. — choices: `atoms`, `units` |
| `--spk-method` (`--spk-variant`) | `standard` | waveform axis for templates/warp (standard = curation axis) |
| `--anchor-stage` | `fiber_session` | stage whose .clc atoms fiber-session's anchors index (used when the anchors come from the unstaged .fibers): fiber_session, or fs_clean after fiber-consensus |
| `--anchor-majority` | `0.6` | an anchor atom maps to the fragment holding at least this fraction of its spikes |
| `--fibers` | — | path to the .fibers npz carrying the overlap anchors (default: derive from --clu-method/--clu-stage) |
| `--out-stage` (`--out-tag`, `--out`) | `anchor_linked` | post-fiber stage tag of the output .clu (single token) |
| `--hierarchy` | `1` | 1 = also write the .clc/.clp sibling hierarchy |
| `--promote-noise` | `1` | 1 (default) = treat cluster 0 as a real cell (its own atom + cell); 0 = leave it as noise |
| `--artifact-clu` | — | per-spike artifact mask in .clu form (nonzero = artifact), the SAME mask given to fiber-session --exclude-clu. Masked spikes are withheld from --promote-noise and left in cluster 0, so a promoted cell is the genuine unassigned population only. |
| `--chunk-min` | — | chunk length (min); default from yaml or 12 |
| `--seed` | `0` |  |
| `--prim-frac` | `0.15` | FK_ALINK_PRIM_FRAC (default 0.15) |
| `--z` | `0.5` | FK_ALINK_Z (default 0.5) |
| `--win` | `12` | FK_ALINK_WIN (default 12) |
| `--slide` | `2` | FK_ALINK_SLIDE (default 2) |
| `--iou-thr` | `0.3` | FK_ALINK_IOU_THR (default 0.3) |
| `--target-fpr` | `2.0` | FK_ALINK_TARGET_FPR (default 2.0) |
| `--rate-dev` | `2.0` | FK_ALINK_RATE_DEV (default 2.0) |
| `--hi-nspk` | `300` | FK_ALINK_HI_NSPK (default 300) |
| `--max-gap` | `4` | FK_ALINK_MAX_GAP (default 4) |
| `--spk-cap` | `1500` | FK_ALINK_SPK_CAP (default 1500) |
| `--sample-keyed` | `1` | FK_ALINK_SAMPLE_KEYED (default 1) |
| `--warp-thr` | `0.0` | FK_ALINK_WARP_THR (default 0.0) |
| `--amp-thr` | `0.85` | FK_ALINK_AMP_THR (default 0.85) |
| `--min-frag` | `15` | FK_ALINK_MIN_FRAG (default 15) |
| `--feat-lag` | `0` | FK_ALINK_FEAT_LAG (default 0) |
| `--cons-mode` | `off` | FK_ALINK_CONS_MODE > FK_CONS_MODE: which consolidation passes run (default off) — choices: `off`, `strip`, `knn`, `both`, `shed` |
| `--cons-max-dist` | `0.5` | FK_CONS_MAX_DIST (default 0.5) |
| `--cons-gmin` | `0.0` | FK_CONS_GMIN (default 0.0) |
| `--cons-gmax` | `10.0` | FK_CONS_GMAX (default 10.0) |
| `--cons-chan` | `0.0` | FK_CONS_CHAN (default 0.0) |
| `--cons-margin` | `0.85` | FK_CONS_MARGIN (default 0.85) |
| `--cons-own-q` | `0.9` | FK_CONS_OWN_Q (default 0.9) |
| `--cons-tgt-q` | `0.9` | FK_CONS_TGT_Q (default 0.9) |
| `--cons-tgt-scale` | `1.25` | FK_CONS_TGT_SCALE (default 1.25) |
| `--cons-twin` | `0.93` | FK_CONS_TWIN (default 0.93) |
| `--cons-tpl-cap` | `1024` | FK_CONS_TPL_CAP (default 1024) |
| `--cons-min-tpl` | `8` | FK_CONS_MIN_TPL (default 8) |
| `--cons-iters` | `1` | FK_CONS_ITERS (default 1) |
| `--cons-cap-amp` | `0.0` | FK_CONS_CAP_AMP (default 0.0) |
| `--cons-pure-iqr` | `0.0` | FK_CONS_PURE_IQR (default 0.0) |
| `--cons-agg-iqr` | `0.0` | FK_CONS_AGG_IQR (default 0.0) |
| `--cons-agg-every` | `3` | FK_CONS_AGG_EVERY (default 3) |
| `--cons-agg-minnew` | `30` | FK_CONS_AGG_MINNEW (default 30) |
| `--cons-agg-vac` | `0` | FK_CONS_AGG_VAC (default 0) |
| `--cons-tpl-align` | `0` | FK_CONS_TPL_ALIGN (default 0) |
| `--cons-park-min` | `0` | FK_CONS_PARK_MIN (default 0) |
| `--cons-shed-k` | `3.0` | FK_CONS_SHED_K (default 3.0) |
| `--cons-shed-min` | `40` | FK_CONS_SHED_MIN (default 40) |
| `--cons-knn-k` | `20` | FK_CONS_KNN_K (default 20) |
| `--cons-knn-thr` | `0.3` | FK_CONS_KNN_THR (default 0.3) |
| `--cons-knn-minref` | `50` | FK_CONS_KNN_MINREF (default 50) |
| `--cons-knn-minnew` | `30` | FK_CONS_KNN_MINNEW (default 30) |
| `--cons-knn-dims` | `16` | FK_CONS_KNN_DIMS (default 16) |
| `--cons-fold-thr` | `0.9` | FK_CONS_FOLD_THR (default 0.9) |
| `--cons-scorr` | `0.93` | FK_CONS_SCORR (default 0.93) |
| `--cons-off-thr` | `0.0` | FK_CONS_OFF_THR (default 0.0) |
| `--cons-resid-k-on` | `0.0` | FK_CONS_RESID_K_ON (default 0.0) |
| `--cons-resid-k-off` | `0.0` | FK_CONS_RESID_K_OFF (default 0.0) |
| `--cons-resid-win` | `0` | FK_CONS_RESID_WIN (default 0) |
| `--cons-resid-mingain` | `0.25` | FK_CONS_RESID_MINGAIN (default 0.25) |
| `--cons-resid-min` | `200` | FK_CONS_RESID_MIN (default 200) |
| `--cons-resid-iqr-max` | `0.0` | FK_CONS_RESID_IQR_MAX (default 0.0) |
| `--cons-resid-iqr-min` | `0.0` | FK_CONS_RESID_IQR_MIN (default 0.0) |
| `--cons-resid-align` | `chunk` | FK_CONS_RESID_ALIGN: which alignment the residual strip scores in (default chunk) — choices: `chunk`, `cluster`, `stored` |
### `fiber-backbone-link`

Link fiber-session fragments across chunks on the invariant backbone (median+/-sigma CI-overlap) with the Omlor-Giese warp veto.

Positional: `session`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | fragment .clu feature space (before the group) |
| `--clu-stage` (`--variant`, `--in`) | `fiber_session` | fragment .clu stage tag (the fiber-session output) |
| `--in-clu` | — | explicit fragment .clu path (overrides --clu-method/--clu-stage) |
| `--spk-method` (`--spk-variant`) | `standard` | waveform axis for templates/warp (standard = curation axis) |
| `--channels` | — | pin backbone channels (global ids, e.g. 33,34); default = per-pair shared primary |
| `--out-stage` (`--out-tag`, `--out`) | `backbone_linked` | post-fiber stage tag of the output .clu (single token) |
| `--gt-stage` (`--gt-clu`) | — | post-fiber stage tag (or path) of the curated .clu to score purity+completeness against |
| `--gt-res` | — | reserved: .res for the GT (unused when GT shares the session res) |
| `--spk-cap` | `600` | spikes per fragment for the template |
| `--chunk-min` | — | chunk length (min); default from <session>.yaml or 12 |
| `--seed` | `0` |  |
| `--drift-fibers` | — | path to the .fibers npz carrying fiber-session's overlap-anchor drift transform (default: derive from --clu-method); only consulted when --drift=1 |
| `--z` | `1.0` | FK_BBLINK_Z (default 1.0) |
| `--win` | `8` | FK_BBLINK_WIN (default 8) |
| `--slide` | `4` | FK_BBLINK_SLIDE (default 4) |
| `--iou-thr` | `0.5` | FK_BBLINK_IOU_THR (default 0.5) |
| `--floor` | `0.55` | FK_BBLINK_FLOOR (default 0.55) |
| `--prim-frac` | `0.3` | FK_BBLINK_PRIM_FRAC (default 0.3) |
| `--warp-thr` | `0.5` | FK_BBLINK_WARP_THR (default 0.5) |
| `--amp-thr` | `0.85` | FK_BBLINK_AMP_THR (default 0.85) |
| `--resid-thr` | `1.0` | FK_BBLINK_RESID_THR (default 1.0) |
| `--min-frag` | `40` | FK_BBLINK_MIN_FRAG (default 40) |
| `--max-gap` | `1` | FK_BBLINK_MAX_GAP (default 1) |
| `--complexity-scale` | `0.0` | FK_BBLINK_CX_SCALE (default 0.0) |
| `--min-snr-q` | `0.0` | FK_BBLINK_MIN_SNR_Q (default 0.0) |
| `--drift` | `0` | FK_BBLINK_DRIFT (default 0) |
| `--drift-recenter` | `1` | FK_BBLINK_DRIFT_RECENTER (default 1) |
| `--hierarchy` | `1` | FK_BBLINK_HIERARCHY (default 1) |
### `fiber-xcorr-merge`

Confidence-ordered Klusters roll-shift cosine merge (realign after each merge).

Positional: `session`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` |  |
| `--clu-stage` (`--variant`, `--in`) | `backbone_linked` | input .clu stage tag (e.g. the fiber-backbone-link output) |
| `--in-clu` | — | explicit input .clu path (overrides --clu-method/--clu-stage) |
| `--merge-doubtful` | flag (off) | also merge the clusters the input stage lists as doubtful (fiber-clean's cut, dirty, small, junk); by default they pass through unmerged |
| `--spk-method` (`--spk-variant`) | `standard` | waveform axis for templates (curation axis) |
| `--out-stage` (`--out-tag`, `--out`) | `xcorr_merged` | post-fiber stage tag of the output .clu |
| `--refrac-censor-ms` | `0.0` | detection censor window (ms) |
| `--nsamp` | — | override; default from <session>.yaml |
| `--nchan` | — | override; default from <session>.yaml |
| `--ref-sample` | — | override; default = peak from <session>.yaml |
| `--gt-stage` (`--gt-clu`) | — | post-fiber stage tag (or path) of the curated .clu to score purity+completeness |
| `--seed` | `0` |  |
| `--cos-thr` | `0.99` | FK_XCM_COS_THR (default 0.99) |
| `--shift` | `6` | FK_XCM_SHIFT (default 6) |
| `--amp-span` | `0.0` | FK_XCM_AMP_SPAN (default 0.0) |
| `--window-ms` | `0.3` | FK_XCM_WINDOW_MS (default 0.3) |
| `--refrac-ms` | `2.0` | FK_XCM_REFRAC_MS (default 2.0) |
| `--refrac-thr` | `0.3` | FK_XCM_REFRAC_THR (default 0.3) |
| `--refrac-min-exp` | `5.0` | FK_XCM_REFRAC_MIN_EXP (default 5.0) |
| `--min-n` | `40` | FK_XCM_MIN_N (default 40) |
| `--spk-cap` | `300` | FK_XCM_SPK_CAP (default 300) |
| `--sample-keyed` | `1` | FK_XCM_SAMPLE_KEYED (default 1) |
| `--complexity-scale` | `0.0` | FK_XCM_CX_SCALE (default 0.0) |
| `--band-thr` | `0.5` | FK_XCM_BAND_THR (default 0.5) |
| `--off-thr` | `0.0` | FK_XCM_OFF_THR (default 0.0) |
| `--off-amp-frac` | `0.3` | FK_XCM_OFF_AMP_FRAC (default 0.3) |
| `--merge-align` | `peak` | FK_XCM_MERGE_ALIGN (default peak) |
| `--merge-align-min-score` | `0.1` | FK_XCM_MERGE_ALIGN_MIN_SCORE (default 0.1) |
| `--giqr-thr` | `0.0` | FK_XCM_GIQR_THR (default 0.0) |
| `--giqr-rise` | `0.0` | FK_XCM_GIQR_RISE (default 0.0) |
| `--rvu-thr` | `0.0` | FK_XCM_RVU_THR (default 0.0) |
| `--rvu-rise` | `0.0` | FK_XCM_RVU_RISE (default 0.0) |
| `--rvu-win` | `12` | FK_XCM_RVU_WIN (default 12) |
| `--rvu-knn` | `0` | FK_XCM_RVU_KNN (default 0) |
| `--rvu-knn-k` | `10` | FK_XCM_RVU_KNN_K (default 10) |
| `--rvu-knn-vote` | `0.6` | FK_XCM_RVU_KNN_VOTE (default 0.6) |
| `--rvu-knn-refs` | `8` | FK_XCM_RVU_KNN_REFS (default 8) |
| `--rvu-knn-fold` | `0.9` | FK_XCM_RVU_KNN_FOLD (default 0.9) |
| `--rvu-knn-max` | `20000` | FK_XCM_RVU_KNN_MAX (default 20000) |
| `--emit-drift` | `1` | FK_XCM_EMIT_DRIFT (default 1) |
| `--drift-k` | `6` | FK_XCM_DRIFT_K (default 6) |
| `--drift-chunk-min` | `12.0` | FK_XCM_DRIFT_CHUNK_MIN (default 12.0) |
| `--chunks` | `""` | FK_CHUNKS: process only these 0-based chunks, e.g. 14-16 or 3,7 ('' = all); the other chunks' spikes go to the reserved clusters 16777116+chunk |
| `--chunk-length` | `12.0` | FK_SESSION_CHUNK_MIN: chunk length in minutes that --chunks counts in |
### `fiber-residual-merge`

Confidence-ordered reverse-residual-strip merge (re-template after each merge).

Positional: `session`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` |  |
| `--clu-stage` (`--variant`, `--in`) | `backbone_linked` | input .clu stage tag (e.g. the linker's output) |
| `--in-clu` | — | explicit input .clu path (overrides --clu-method/--clu-stage) |
| `--merge-doubtful` | flag (off) | also merge the clusters the input stage lists as doubtful (fiber-clean's cut, dirty, small, junk); by default they pass through unmerged |
| `--spk-method` (`--spk-variant`) | `standard` | waveform axis for templates and residuals (RAW: the strip was measured there) |
| `--out-stage` (`--out-tag`, `--out`) | `resid_merged` | post-fiber stage tag of the output .clu |
| `--refrac-censor-ms` | `0.0` | detection censor window (ms) |
| `--nsamp` | — | override; default from <session>.yaml |
| `--nchan` | — | override; default from <session>.yaml |
| `--ref-sample` | — | override; default = peak from <session>.yaml |
| `--gt-stage` (`--gt-clu`) | — | post-fiber stage tag (or path) of the curated .clu to score purity+completeness |
| `--seed` | `0` |  |
| `--replay` | — | the .rsm table of an earlier run on the SAME input at a LOWER --acc-thr and otherwise the same settings: this run is that one truncated at --acc-thr (exact), and scores nothing. One run at e.g. 0.4, then any threshold above it for free |
| `--acc-thr` | `0.675` | FK_RSM_ACC_THR (default 0.675) |
| `--cos` | `0.5` | FK_RSM_COS (default 0.5) |
| `--shift` | `2` | FK_RSM_SHIFT (default 2) |
| `--strip-k-on` | `6.0` | FK_RSM_STRIP_K_ON (default 6.0) |
| `--strip-k-off` | `3.0` | FK_RSM_STRIP_K_OFF (default 3.0) |
| `--win` | `0` | FK_RSM_WIN (default 0) |
| `--mingain` | `0.25` | FK_RSM_MINGAIN (default 0.25) |
| `--refrac-ms` | `2.0` | FK_RSM_REFRAC_MS (default 2.0) |
| `--refrac-thr` | `0.3` | FK_RSM_REFRAC_THR (default 0.3) |
| `--refrac-min-exp` | `5.0` | FK_RSM_REFRAC_MIN_EXP (default 5.0) |
| `--min-n` | `40` | FK_RSM_MIN_N (default 40) |
| `--spk-cap` | `1000` | FK_RSM_SPK_CAP (default 1000) |
| `--sample-keyed` | `1` | FK_RSM_SAMPLE_KEYED (default 1) |
| `--merge-align` | `stored` | FK_RSM_MERGE_ALIGN (default stored) |
| `--merge-align-min-score` | `0.1` | FK_RSM_MERGE_ALIGN_MIN_SCORE (default 0.1) |
| `--emit-drift` | `1` | FK_RSM_EMIT_DRIFT (default 1) |
| `--drift-k` | `6` | FK_RSM_DRIFT_K (default 6) |
| `--drift-chunk-min` | `12.0` | FK_RSM_DRIFT_CHUNK_MIN (default 12.0) |
| `--chunks` | `""` | FK_CHUNKS: process only these 0-based chunks, e.g. 14-16 or 3,7 ('' = all); the other chunks' spikes go to the reserved clusters 16777116+chunk |
| `--chunk-length` | `12.0` | FK_SESSION_CHUNK_MIN: chunk length in minutes that --chunks counts in |
### `fiber-psame-merge`

Merge by a calibrated P(same cell) from history-conditioned cell models (docs/methods.md "P(same cell)").

Positional: `session`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` |  |
| `--clu-stage` (`--in`) | `xcorr_merged` | input .clu stage tag |
| `--in-clu` | — | explicit input .clu path (overrides --clu-method/--clu-stage) |
| `--spk-method` (`--spk-variant`) | — | waveform variant the cell models are fitted on (default: the WAVEFORM token of --clu-method, e.g. stderiv_C5_D34 -> stderiv_C5; the shipped coefficients were calibrated on stderiv_C5) |
| `--out-stage` (`--out-tag`, `--out`) | `psame_merged` |  |
| `--cap` | — | spikes per cluster model (default: all) |
| `--seed` | `0` |  |
| `--chunk-min` | `12.0` | chunk length (min) for --per-chunk's fallback partition and --chunk-aware's chunks (default FK_SESSION_CHUNK_MIN) |
| `--theta` | `0.5` | FK_PSAME_THETA (default 0.5) |
| `--cannot-link` | `0.3` | FK_PSAME_CANNOT_LINK (default 0.3) |
| `--knn` | `8` | FK_PSAME_KNN (default 8) |
| `--cos-floor` | `0.75` | FK_PSAME_COS_FLOOR (default 0.75) |
| `--min-n` | `50` | FK_PSAME_MIN_N (default 50) |
| `--sample-keyed` | `1` | FK_PSAME_SAMPLE_KEYED (default 1) |
| `--shift` | `4` | FK_PSAME_SHIFT (default 4) |
| `--w-rc` | `22.2143` | FK_PSAME_W_RC (default 22.2143) |
| `--w-dbic` | `0.6144` | FK_PSAME_W_DBIC (default 0.6144) |
| `--bias` | `-17.773` | FK_PSAME_BIAS (default -17.773) |
| `--geo` | `0` | FK_PSAME_GEO (default 0) |
| `--geo-w-rc` | `21.5792` | FK_PSAME_GEO_W_RC (default 21.5792) |
| `--geo-w-dbic` | `0.5606` | FK_PSAME_GEO_W_DBIC (default 0.5606) |
| `--geo-w-z` | `-0.4395` | FK_PSAME_GEO_W_Z (default -0.4395) |
| `--geo-bias` | `-17.0015` | FK_PSAME_GEO_BIAS (default -17.0015) |
| `--per-chunk` | `0` | FK_PSAME_PER_CHUNK (default 0) |
| `--chunk-aware` | `0` | FK_PSAME_CHUNK_AWARE (default 0) |
| `--min-chunk-n` | `30` | FK_PSAME_MIN_CHUNK_N (default 30) |
| `--max-gap` | `1` | FK_PSAME_MAX_GAP (default 1) |
| `--align-pairs` | `1` | FK_PSAME_ALIGN_PAIRS (default 1) |
| `--scale-veto` | `0` | FK_PSAME_SCALE_VETO (default 0) |
| `--scale-thr` | `0.2` | FK_PSAME_SCALE_THR (default 0.2) |
| `--scale-min-n` | `100` | FK_PSAME_SCALE_MIN_N (default 100) |
| `--w-sresid` | `0.0` | FK_PSAME_W_SRESID (default 0.0) |
| `--sresid-ref` | `split` | FK_PSAME_SRESID_REF (default split) |
| `--sresid-ref-k` | `1.0` | FK_PSAME_SRESID_REF_K (default 1.0) |
| `--sresid-ref-max` | `0.0` | FK_PSAME_SRESID_REF_MAX (default 0.0) |
| `--sresid-min-half` | `8` | FK_PSAME_SRESID_MIN_HALF (default 8) |
### `fiber-cluster`

Sort a group from its waveforms in overlapping energy bands, the top band first (0.103.0) -- an alternative
to fiber-session (+ polish, clean, xcorr-merge, cnn) that needs no input clu.  The spikes are cut into
`--bands` equal-count quantile bands of log energy, each sharing `--overlap` of its width with the next
(4 at 0.5: quantiles 0.6-1, 0.4-0.8, 0.2-0.6, 0-0.4).  Per band, the spikes that are not locked are over-split
by a full-covariance Gaussian mixture (about one component per `--k-per` spikes) and the components are joined
best pair first at a windowed cosine >= `--x-open` (Klusters' Hamming window, norm ratio <= `--amp-ratio`, at
most `--isi-merge` more refractory violations).  Each joined cluster then goes to a locked unit of a band above
(cosine >= `--x-locked`, per band; refractory gate on the unit's spikes outside the cluster), becomes a new
LOCKED unit if it passes the lock test (`--lock-n`, `--lock-rv`, `--lock-isi`, `--lock-energy-q`, isolation
distance >= `--lock-iso`), goes to an open label above (>= `--x-open`), or becomes a new open label.  Locked
spikes keep their identity; spikes merged into a locked unit are not locked; in the overlap the higher band's
label stands; after each band, locked units of one cell join.  The cosine is blind to size, so with `--amp-span` above
0 the components of one unit may not differ in peak-to-peak (their medians, components of 20 spikes or more) by more
than that factor, whichever way they came to it: joins, attachments, locked merges and the last band's assignment.  `--join-band` (0.189.0; 0 = off) asks how
far apart two groups lie: a cell's spikes keep a tight band about their median on every channel, so the medians of their
components, at their real size and best shift, must differ by at most that many widths of the band (interquartile range / 1.349)
on the worst channel, in the mean over the pairs of components (`fiber_bands`).  With `--join-grow` (0.193.0) that width grows with
the amplitude, by this share of the median's root mean square on the channel: a cell's spikes differ in size by a share of their size, so
in noise alone the pieces of a large cell lie further apart than those of a small one.  It holds for joins, attachments and locked
merges; not for the last band's assignment, whose spikes are a cell's smallest.  The last band is assignment only: a Gaussian
fit to each label's spikes in the band above, a chi-square bound and a margin over the runner-up, a refractory
gate per label and a per-spike veto (against the unit and against each other).  Then `--dump-coh` (0.6; 0 = off,
0.103.1) sends incoherent unlocked leaves -- and those under `--dump-min-n` spikes -- to the noise cluster; the last
band's assigned sets are leaves too and most of them go (the dump is that band's quality gate), and the option
`--reassign cnn` gives noise-cluster spikes back by a window CNN (fiber-kit[cnn]; not fiber-cnn: it sees the
.spk windows), trained on every spike or on each cluster's core (`--reassign-core`).

Writes the flat `.clu` at `--out-tag`, the merge history as Klusters children (`.clc/.clp`: the mixture
components and the last band's assigned sets, each under the cluster it ended in) and
`<base>.cluster_tree.<method>.<elec>.<out>.tsv`, one row per history node (leaf, merge, unit; `atom` = the child
id).  Measurements on 0316 group 8 against its curated ground truth are in CHANGELOG.md (0.103.x) and the project's
claude/fiber-cluster-proto-2026-12-07.  Not chunk-aware: fiber-pipeline refuses it while `FK_CHUNKS` is set.  The
same seed on another machine or scikit-learn version can give other clusters.

**Tight first components (`--band-width 2.0`, 0.183.0; on in the `cluster-morpho` profile).**  Right after the
over-split, a component whose spikes spread too far about their median waveform on ANY channel is cut in two along the
3 largest components of that spread, and its pieces again, until every channel's band is within the limit
(`fiber_tight`; the interquartile range as a variance over the channel's noise variance, averaged over the samples about
the peak; 1 = the noise alone).  Components under 50 spikes are not cut, no piece is under 20.  Amplitude counts as
spread here: a bursting cell starts as several clusters, and the joins decide what belongs together -- a joined cluster
can be wider than the limit.  `--band-grow` (0.193.0) lets the limit rise with the component's size on each channel, by the square of this
share of its median's root mean square: at one limit a large cell is cut into levels that a small one of the same relative
variation is not.  g6 0312 -e, top band of three chunks: spikes in a component of another ns2 unit 5.1 % ->
3.6 % at 2.5; a mixture of 160 components 3.9 %, at nine times the time.

**Units that hold two cells (`--levels 0.1`, 0.181.0; on in the `cluster-morpho` profile).**  Last in each chunk, a unit
whose spikes less their median waveform fall in two groups on their 3 largest components -- mostly two energy levels of
one shape -- is cut at the valley between them (`fiber_levels`, as in [`fiber-autosort --levels`](#fiber-autosort)).
Here a unit spans one chunk's minutes, so the drift is small.  The second part is a unit of its own, with leaves of its
own in the tree (`levels`).  For a sort of the whole group at once leave it off: a cell that drifts looks like two.

**Collided spikes set aside (`--collided 1`, the default since 0.178.0).**  Two spikes within a window of each
other are one detection, and the row holds the sum of both.  Before the sort each spike is compared with the 40
spikes of the same 20 minutes (`--collided-min`) that are most like it in the 7 samples about the peak: their
median window is what it should look like further out.  A trough left over 5 samples or more from the peak,
deeper than `--collided-thr` on any channel, marks a second spike.  A second trough alone would not do: some
cells have a late trough of their own.  The marked spikes are in no band, no template and no overlap record.
They end in the reserved cluster 16777215 (R99 in Klusters), which every later stage leaves alone, so they stay
out of all medians, spreads and merges; [`fiber-place-collided`](#fiber-place-collided) gives them to their
units at the end.  Without that step they stay in the reserved cluster.  A second spike less than 5 samples
away is not seen.  On g6 0312 -e, with planted collisions, 82 % are found at a lag of 4-6 samples and 92 % at
7-13, with 5 % of clean spikes marked; 17 % of the group's 1.35 M spikes are marked.

**Artifacts out first, and a clean-up before the joins (0.111.0).**  Before the sort, a spike with a
channel at or near zero for `--zero-run` samples in a row (`--zero-eps` x the channel noise; the rule of
`fiber-autoclean`) is taken out: it is in no band, no template and no CNN training set, and ends in cluster
0, as one child of cluster 0.  In each band, between the over-split and the joins (`--clean 1`, the
default), a component of at least `--clean-min-n` spikes whose quality value on the method `.spk` is at or
above `--clean-q` (0.52) gets the curator's clean-up: one core cut and one residual-outlier strip on the
raw windows.  The spikes taken out are components of their own (`clean-spurious` / `clean-outlier` in the
tree), joined and attached like any other; small ones go with the dump and the CNN can give them back.
The quality value needs the method `.spk` (stderiv): on the raw windows it reads lower and few components
are found messy; the log says which it used.

On sirotaA-jg-000005-20120316-e group 7 (289,991 spikes, seed 0, against the old curated file, which is a
reference and not the truth):

| run | clusters | children | purity | completeness | purity in round 1's 23 mixed clusters | spikes in the noise |
|---|---|---|---|---|---|---|
| `--clean 0 --zero-run 0` (as before) | 47 | 204 | 0.929 | 0.608 | 0.516 | 45,163 |
| the same `--reassign cnn` | 47 | 231 | 0.936 | 0.626 | 0.518 | 35,759 |
| artifacts + clean | 65 | 283 | 0.929 | 0.642 | 0.560 | 42,495 |
| artifacts + clean `--reassign cnn` | 65 | 316 | 0.934 | 0.658 | 0.563 | 36,538 |

3,652 artifacts; 37 components cleaned over three bands, 13,155 spikes taken out.  The clean-up adds 18
clusters -- the taken-out spikes that join nothing -- so the ARI falls from 0.947 to 0.924 while the mixed
clusters get purer.  One session, one group, one seed; the seed alone moved the ARI by about 0.02 on group 8.

**Hybrid features and the per-band realign (0.112.0).**  With `--hybrid 1` (default) and a session that
holds the stderiv `.spk` and the `.pca` of the standard and the stderivex space, the mixture runs on
features of both spaces: the standard features of the raw windows and the stderivex features of the stderiv
windows, projected on the two `.pca` (the `.fet`'s own numbers), cut to the `--hybrid-n` (24) with the
highest median residual variance over a provisional over-split of the group -- each feature in units of
its floor, chosen once.  Without those files the stage logs `hybrid OFF` and sorts on `--fet` as before.

`--hybrid-space standard` (0.112.1) keeps the hybrid's machinery -- the features projected from the
windows, so that a realign changes them -- but runs the mixture on the 24 standard features alone:
"align in stderiv, sort in standard".

`--realign low | all | off` realigns a band's components on their `--realign-topch` (2) largest channels
(Klusters' "Realign top-ch", +- `--realign-maxlag` samples) before the band is sorted: a provisional
over-split gives the components, each spike's shift is applied to its raw and its stderiv window, its
features are projected again, and the band is over-split anew.  `low` (default) does the last, lowest
band, in the RAW windows; `all` also does the bands above it, in the STDERIV windows.  A spike labeled
in a higher band keeps that band's alignment.  The shifts are in memory only: no `.res` or `.spk` is
rewritten.

**The post-operation realign (0.113.0, the default).**  `--realign postop` is Klusters' automatic
realign after an edit, inside the sort: every cluster an operation made or changed is realigned whole on
its largest channels, in the stderiv windows -- the components after the over-split and the clean's
cuts, the joined clusters after the joins, the units that changed after the attach and, in the last
band, after the assignment.  A cluster above `--realign-max-n` (64,000, Klusters' limit) is left alone.
With `--hybrid-space standard`, now the default too, the mixture runs on the standard features of the
realigned raw windows: align in stderiv, sort in standard.

The reference of this group has one unit at 24.7 Hz with 60 % of its unit spikes, so the scores are
given without it (its own completeness in the last column).  Artifacts + clean + CNN in every row:

| filter | features | realign | clusters | ARI, other units | completeness, other units | fast unit kept |
|---|---|---|---|---|---|---|
| 800 Hz | standard | none (`--hybrid 0`) | 65 | 0.926 | 0.651 | 0.956 |
| 800 Hz | standard | `postop` (default) | 66 | 0.930 | 0.617 | 0.975 |
| 800 Hz | both | `low` (0.112.0's default) | 59 | 0.910 | 0.637 | 0.989 |
| 800 Hz | both | `postop` | 54 | 0.923 | 0.614 | 0.978 |
| 1200 Hz | standard | none (`--hybrid 0`) | 57 | 0.864 | 0.599 | 0.912 |
| 1200 Hz | standard | `postop` (default) | 54 | 0.903 | 0.539 | 0.972 |
| 1200 Hz | both | `low` | 55 | 0.902 | 0.577 | 0.929 |
| 1200 Hz | both | `postop` | 52 | 0.862 | 0.548 | 0.860 |

The post-operation realign with standard features has the highest ARI on the other units at both
filter corners and keeps the fast unit whole, but the other units are LESS complete (0.651 -> 0.617,
0.599 -> 0.539).  The differences in ARI are 0.004 to 0.04: one group and one seed do not rank these.
The reference was curated on 800 Hz data.

The table below is 0.112.0's, with the fast unit in the ARI; read it with that in mind.

The same group and reference, artifacts + clean + `--reassign cnn` in every row:

| run | clusters | ARI | purity | completeness | units >= 1000 spikes | purity in the 23 mixed clusters | spikes in the noise |
|---|---|---|---|---|---|---|---|
| `--hybrid 0` (standard `.fet`) | 65 | 0.924 | 0.934 | 0.658 | 0.813 | 0.563 | 36,538 |
| hybrid, `--realign off` | 59 | 0.975 | 0.939 | 0.638 | 0.838 | 0.560 | 34,571 |
| hybrid, `--realign low` (default) | 59 | 0.975 | 0.940 | 0.646 | 0.844 | 0.560 | 32,315 |
| hybrid, `--realign all` | 58 | 0.957 | 0.926 | 0.580 | 0.772 | 0.524 | 39,812 |
| hybrid, stderiv realign only (bands 1-3) | 58 | 0.957 | 0.927 | 0.585 | 0.774 | 0.525 | 39,458 |
| hybrid, `--realign all --realign-maxlag 1` | 63 | 0.958 | 0.930 | 0.610 | 0.796 | 0.533 | 38,961 |

The hybrid chose 13 standard and 11 stderivex features.  The raw realign of the lowest band helps a
little; the stderiv realign of the bands above lowers every score here, at +-1 sample too, which is
why `low` is the default.  Why it does is not established: the components it aligns are mixture components
and may hold more than one unit.  One session, one group, one seed.

**The band overlaps** (0.157.0): `--overlap-record 1` (`FK_CLUSTER_OVERLAP_RECORD`) keeps what the overlap of
two bands says.  A spike the band above labeled and did not lock is sorted again with the band below; its
label from above stands, and the band below's cluster that holds it may also hold spikes the band above
put in other units -- evidence that those units are one cell, lost without the record.  Every such cluster
of a band below is written, with its rows of the `.res` and which of them the band above had labeled, to
`<base>.cluster_overlap.<method>.<g>.<out>.npz` (no pickles).  [`fiber-overlap-merge`](#fiber-overlap-merge)
reads it after the stages that relabel spikes (they keep the rows); the `cluster-morpho` profile writes it
and removes it there.  `--overlap-record 0` (the default) removes an earlier run's record at the tag.

**Time chunks** (0.160.0): `--chunk-min L` (`FK_CLUSTER_CHUNK_MIN`, 0 = the whole group) cuts the group into
chunks of L minutes, neighbours sharing `--chunk-overlap-min` (10), and sorts each alone -- its own bands,
locks, dump and CNN -- one after the other, or `--jobs` at once (0 = one per core; each process holds its
chunk's waveforms; the result does not depend on it).  The clusters stay each chunk's own, numbered past the
chunks before; a spike two chunks sort takes the label of the chunk whose half of the overlap holds it, and
the tree table's `chunk` column says each node's chunk.  With `--overlap-record 1` every chunk's cluster
holding spikes of an overlap is an entry of the record too (its spikes there, those labeled by the
neighbour marked), and [`fiber-overlap-merge`](#fiber-overlap-merge) joins the chunks from it.  On g7 0316
`-e` (79 min, 4 chunks of 30 min sharing 10, the cluster-morpho knobs): 155 clusters; joined, 60 at ARI
0.981, purity 0.914, completeness 0.933 against the curator's sort -- the whole group at once, joined the
same way: 37 at 0.983 / 0.912 / 0.939.  Time on 2 cores: 319 s one chunk after the other, 200 s with
`--jobs 0`, 122 s for the whole group -- each chunk fits its four mixtures on as many spikes as the whole
group's, so a chunk costs nearly what a short group does, and the time comes back from running the
chunks at once on many cores (each worker gets the cores / workers BLAS threads; the same `.clu` whatever
`--jobs`).

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method token the output .clu is filed under (default stderiv) |
| `--out-tag` (`--out`) | `fc_cluster` | output stage tag (default fc_cluster) |
| `--fet` | `standard` | the .fet variant the mixture runs on (default standard; its time column is dropped); '' = 3 principal components per channel of the raw .spk |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--bands` | `4` | energy bands (FK_CLUSTER_BANDS; default 4) |
| `--overlap` | `0.5` | share of a band's width it has in common with the next (FK_CLUSTER_OVERLAP; default 0.5) |
| `--k-per` | `250` | spikes per mixture component (FK_CLUSTER_K_PER; default 250) |
| `--k-min` | `8` | fewest components per band (FK_CLUSTER_K_MIN; default 8) |
| `--k-max` | `60` | most components per band (FK_CLUSTER_K_MAX; default 60) |
| `--band-width` | `0.0` | cut every component of the over-split until its spikes' band about the median -- the robust variance over the noise's -- is within this on every channel (fiber_tight; 1 = the noise alone, 0 = off) (FK_CLUSTER_BAND_WIDTH; default 0) |
| `--band-grow` | `0.0` | --band-width: how much the limit rises with a component's size: by the square of this share of its median's root mean square on each channel (a cell's spikes differ in size by a share of their size; 0 = one limit for every size) (FK_CLUSTER_BAND_GROW; default 0) |
| `--baseline` | `3` | --band-width: samples at a window's start whose mean is subtracted before the band is measured (0 = none: for windows cut from the filtered signal, where that mean is noise put on every sample; the band of the noise alone is then about half as wide) (FK_CLUSTER_BASELINE; default 3) |
| `--gmm-fit-cap` | `20000` | most spikes a band's mixture is fitted on (FK_CLUSTER_GMM_FIT_CAP; default 20000) |
| `--x-open` | `0.97` | windowed cosine to join components and to attach to an open label (FK_CLUSTER_X_OPEN; default 0.97) |
| `--amp-ratio` | `1.3` | largest template-norm ratio of an open join (FK_CLUSTER_AMP_RATIO; default 1.3) |
| `--amp-span` | `0.0` | largest over smallest peak-to-peak among the components of one unit, however it was put together: joins, attachments, locked merges (0 = no limit) (FK_CLUSTER_AMP_SPAN; default 0) |
| `--join-band` | `0.0` | farthest two groups of components may lie apart to be one unit, in widths of their spikes' band about the median, on the worst channel at the real size (fiber_bands): joins, attachments, locked merges (0 = no limit) (FK_CLUSTER_JOIN_BAND; default 0) |
| `--join-grow` | `0.0` | --join-band: the band those widths are counted in grows with the amplitude, by this share of it (fiber_bands; 0 = in noise alone) (FK_CLUSTER_JOIN_GROW; default 0) |
| `--isi-merge` | `0.001` | refractory violations a join may add (FK_CLUSTER_ISI_MERGE; default 0.001) |
| `--x-locked` | `0.98,0.98,0.97` | windowed cosine to attach to a locked unit, per band; the last value for later bands (FK_CLUSTER_X_LOCKED; default 0.98,0.98,0.97) |
| `--lock-n` | `50` | lock: fewest spikes (of those it takes) (FK_CLUSTER_LOCK_N; default 50) |
| `--lock-rv` | `1.5` | lock: largest per-channel residual variance over the edge noise (FK_CLUSTER_LOCK_RV; default 1.5) |
| `--lock-isi` | `0.005` | lock: most refractory violations (FK_CLUSTER_LOCK_ISI; default 0.005) |
| `--lock-energy-q` | `0.35` | lock: the cluster's median log energy at or above this quantile of the group's (FK_CLUSTER_LOCK_ENERGY_Q; default 0.35) |
| `--lock-iso` | `70.0` | lock: smallest isolation distance in the band's standardized features, per 24 features: the cut is lock_iso x d / 24 for d features (the squared distance grows with d; 70 was set on 24) (FK_CLUSTER_LOCK_ISO; default 70) |
| `--last-band` | `assign` | assign: the last band only joins existing labels; cluster: sort it like the others (FK_CLUSTER_LAST_BAND; default assign) — choices: `assign`, `cluster` |
| `--assign-chi2` | `0.99` | last band: chi-square quantile a spike's Mahalanobis distance must be inside (FK_CLUSTER_ASSIGN_CHI2; default 0.99) |
| `--assign-margin` | `2.0` | last band: log-likelihood margin over the runner-up (FK_CLUSTER_ASSIGN_MARGIN; default 2) |
| `--refrac-ms` | `2.0` | refractory period, ms (FK_CLUSTER_REFRAC_MS; default 2) |
| `--window-ms` | `0.3` | half-width of the cosine's Hamming window, ms (FK_CLUSTER_WINDOW_MS; default 0.3) |
| `--shift` | `6` | cosine shift, samples (FK_CLUSTER_SHIFT; default 6) |
| `--dump-coh` | `0.6` | send unlocked leaves whose spikes' median cosine to the leaf template is below this to the noise cluster -- the last band's assigned sets included (0 = off) (FK_CLUSTER_DUMP_COH; default 0.6) |
| `--dump-min-n` | `20` | with the dump on, unlocked leaves of fewer spikes go to the noise cluster too (0 = only the cosine decides) (FK_CLUSTER_DUMP_MIN_N; default 20) |
| `--hybrid` | `1` | 1 = run the mixture on hybrid features: standard features of the raw windows and stderivex features of the stderiv windows, projected on the session's .pca; needs the stderiv .spk and both .pca, else the stage says so and sorts on --fet as before (0 = off) (FK_CLUSTER_HYBRID; default 1) |
| `--hybrid-space` | `standard` | hybrid: the features the mixture runs on -- both: the --hybrid-n best of standard + stderivex; standard: the standard features alone, projected from the (realigned) raw windows (FK_CLUSTER_HYBRID_SPACE; default standard) — choices: `both`, `standard` |
| `--hybrid-n` | `24` | hybrid: the number of features kept, those with the highest median residual variance (FK_CLUSTER_HYBRID_N; default 24) |
| `--realign` | `postop` | hybrid: realign clusters on their largest channels and project the features again -- low: the components of the last (lowest) band, in the raw windows, before it is sorted; all: the bands above it too, in the stderiv windows; postop: Klusters' automatic realign after an edit -- every cluster an operation made or changed (over-split and clean, join, attach, assign) is realigned whole, in the stderiv windows (FK_CLUSTER_REALIGN; default postop) — choices: `off`, `low`, `all`, `postop` |
| `--realign-max-n` | `0` | realign postop: a cluster above this many spikes is left as it is; 0 = no limit (Klusters' 64000-spike limit on its automatic realign keeps the GUI responsive; a stage run has no reason for it) (FK_CLUSTER_REALIGN_MAX_N; default 0) |
| `--realign-topch` | `2` | realign: channels that vote (the largest of the component's median; 0 = all) (FK_CLUSTER_REALIGN_TOPCH; default 2) |
| `--realign-maxlag` | `3` | realign: largest shift, samples (FK_CLUSTER_REALIGN_MAXLAG; default 3) |
| `--zero-run` | `8` | before the sort, a spike with a channel at or near zero for this many samples in a row is an artifact: out of the sort, into cluster 0 (0 = off) (FK_CLUSTER_ZERO_RUN; default 8) |
| `--zero-eps` | `0.05` | a sample is near zero when its magnitude is at most this fraction of the channel noise (0 = exactly zero) (FK_CLUSTER_ZERO_EPS; default 0.05) |
| `--collided` | `1` | 1 = before the sort, a spike with a second spike in its window (a trough 5 samples or more from the peak that the spikes like it at the peak do not have, fiber_collided) is set aside: out of the sort, into the reserved cluster 16777215, for fiber-place-collided (0 = off) (FK_CLUSTER_COLLIDED; default 1) |
| `--collided-thr` | `9.4` | collided: smallest such trough, in noise SD (of the windows' first differences) (FK_CLUSTER_COLLIDED_THR; default 9.4) |
| `--collided-min` | `20.0` | collided: minutes of the stretch the look-alikes are taken from (FK_CLUSTER_COLLIDED_MIN; default 20) |
| `--clean` | `1` | 1 = clean each band's messy components before they are joined: one core cut, one residual-outlier strip, the spikes taken out as components of their own (0 = off) (FK_CLUSTER_CLEAN; default 1) |
| `--clean-q` | `0.52` | a component is messy at this quality value or above, on the method .spk (FK_CLUSTER_CLEAN_Q; default 0.52) |
| `--clean-min-n` | `100` | smallest component that is cleaned (FK_CLUSTER_CLEAN_MIN_N; default 100) |
| `--reassign` | `none` | cnn: a window CNN trained on the clusters gives noise-cluster spikes back (needs fiber-kit[cnn]) (FK_CLUSTER_REASSIGN; default none) — choices: `none`, `cnn` |
| `--reassign-p` | `0.9` | CNN probability to reassign (FK_CLUSTER_REASSIGN_P; default 0.9) |
| `--reassign-core` | `1.0` | train the CNN on each cluster's core: this fraction of its spikes closest to its template (1 = every spike, up to 1500 at random) (FK_CLUSTER_REASSIGN_CORE; default 1) |
| `--levels` | `0.0` | last, split a unit that holds two cells, mostly two energy levels: two gaussians on the 3 components of its spikes less their median, cut when the valley between them is at least this deep (0..1; 0 = off). For time chunks: over hours a drifting cell looks like two (FK_CLUSTER_LEVELS; default 0) |
| `--seed` | `0` | random seed (FK_CLUSTER_SEED; default 0) |
| `--chunk-min` | `0.0` | sort the group in time chunks of this many minutes, each alone (0 = the whole group at once); neighbouring chunks share --chunk-overlap-min, and the clusters stay each chunk's own: fiber-overlap-merge links them from the record (--overlap-record 1) (FK_CLUSTER_CHUNK_MIN; default 0) |
| `--chunk-overlap-min` | `10.0` | minutes two neighbouring chunks share (sorted in both; each spike's label comes from the chunk whose half of the overlap it lies in) (FK_CLUSTER_CHUNK_OVERLAP_MIN; default 10) |
| `--jobs` | `1` | time chunks sorted at once, each in a process of its own holding its chunk's waveforms (1 = one after the other; 0 = one per core) (FK_CLUSTER_JOBS; default 1) |
| `--overlap-record` | `0` | 1 = write the band overlaps' evidence for fiber-overlap-merge: each cluster of a band below that holds spikes the band above had labeled, with its spikes (<base>.cluster_overlap.<method>.<elec>.<out>.npz) (FK_CLUSTER_OVERLAP_RECORD; default 0) |
| `--hierarchy` | `1` | 1 = also write the .clc/.clp (default) |
### `fiber-relink`

Geometry-aware re-bundling/re-linking of a .fibers run (no re-run needed).

Positional: `fibers`

| flag | default | description |
|---|---|---|
| `--clu` | — | existing .clu to remap (the .fibers' clu_id names each fiber's cluster; 0=noise) |
| `--out` | — | output .clu (default <clu>_relinked) |
| `--report` | — | per-unit drift report TSV |
| `--prof-thr` | `0.1` |  |
| `--tcorr-min` | `0.96` |  |
| `--prof-gate` | `0.18` |  |
| `--tdist-gate` | `0.055` |  |
| `--depth-gate` | `0.12` |  |
| `--q-half` | `300.0` |  |
| `--thr` | `0.14` |  |
| `--margin` | `0.7` |  |
| `--max-gap` | `2` |  |
| `--consec-guard` | `0.08` |  |
| `--e2e-guard` | `0.35` |  |
| `--refrac-ms` | `0.0` | DEFAULT OFF. >0 enables a curation-independent refractory cross-correlogram veto on every bundle/link: a merge whose two trains coincide at chance level on their temporal overlap (two neurons, no refractory dip) is blocked. Needs --res. Power-aware: ABSTAINS at low firing rates, only ever removes false linkages. |
| `--res` | — | per-spike .res (sample times) aligned to --clu; required for --refrac-ms |
| `--sr` | — | sample rate (Hz) for --refrac-ms (e.g. 32552) |
| `--refrac-thr` | `0.3` | coincidence ratio above which the overlap is 'two neurons' (default 0.3) |
| `--refrac-min-exp` | `5.0` | min expected coincidences for the test to be powered (default 5) |
| `--refrac-censor-ms` | `0.0` | censor window (ms) to drop duplicate detections of the same spike (default 0) |
### `fiber-refiber`

Re-fiber microfiber atoms (.clc) into fibers by raw-position + template-shape co-gating; write the .clu/.clc/.clp triple.

Positional: `base`, `group`

| flag | default | description |
|---|---|---|
| `--method` (`--variant`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 (default stderiv) |
| `--stage` (`--tag`) | `microfiber` | post-fiber stage tag of the input atom layer |
| `--out-stage` (`--out-tag`) | — | output tag (default: same as --tag, i.e. overwrite in place with .bak) |
| `--session` | — |  |
| `--probe` | — |  |
| `--channels` | — | comma-separated global channel ids |
| `--nsamp` | — |  |
| `--nchan` | — |  |
| `--dy-um` | `6.0` | max depth disagreement (um) |
| `--dlogA` | `0.25` | max log-amplitude disagreement |
| `--dz-um` | `8.0` | max distance disagreement (um) |
| `--min-cos` | `0.85` | min template cosine similarity |
| `--clique` | flag (off) | require an atom to gate to ALL members of a fiber (stricter; no shape chaining) |
| `--max-spikes` | `2000` | cap per-atom spikes for templates |
| `--no-renumber` | flag (off) |  |
| `--no-backup` | flag (off) |  |
| `--dry-run` | flag (off) |  |
### `fiber-microfiberize`

Lift a flat .clu fiber sort into the microfiber triple (.clc atom layer + .clp child->parent map) so it opens in the Klusters hierarchical / fiber-refiberize machinery.

Positional: `base`, `group`

| flag | default | description |
|---|---|---|
| `--method` (`--variant`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 (default stderiv) |
| `--stage` | `refine_linked` | pipeline stage of the input .clu (default refine_linked) |
| `--out-stage` | — | pipeline stage for the output triple (default: same as --stage) |
| `--atoms-stage` (`--atoms`) | — | stage of a FINER per-spike .clu to use as the atom (.clc) layer; omit for the identity lift (each fiber = one microfiber) |
| `--write-clu` | flag (off) | also (re-)write the derived .clu; by default only .clc/.clp are written (the input .clu is left untouched unless --out-stage differs) |
| `--no-renumber` | flag (off) | keep original fiber ids (leave gaps) instead of compacting to consecutive |
| `--no-backup` | flag (off) | do not write .bak copies of overwritten files |
| `--dry-run` | flag (off) | report only; write nothing |
### `fiber-refiberize`

Edit the fiber<-microfiber hierarchy and regenerate the aligned .clu/.clc/.clp from the child->parent map.

Positional: `base`, `group`

| flag | default | description |
|---|---|---|
| `--method` (`--variant`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 (default stderiv) |
| `--stage` (`--tag`) | `microfiber` | post-fiber stage tag of the input triple (default microfiber) |
| `--out-stage` (`--out-tag`) | — | post-fiber stage tag for the output triple (default: overwrite --stage) |
| `--ops` | — | edit-script file to apply before refiberizing |
| `--no-renumber` | flag (off) | keep original fiber ids (leave gaps) |
| `--no-backup` | flag (off) | do not write .bak copies |
| `--dry-run` | flag (off) | report only; write nothing |
### `fiber-defrag`

De-fragment an over-clustered sort: reunite a neuron's drift/amplitude fragments by mutual-nearest-neighbour template merging, gated by cosine AND the time-warp (spike width) so distinct same-shape cells are held apart.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--clu-method` | `stderiv` | feature space before the group (default stderiv) |
| `--clu-stage` (`--variant`) | `refine` | fiber stage after the group (default refine; '' = none) |
| `--in-clu` | — | explicit .clu path (overrides --clu-method/--variant) |
| `--cos-thr` | `0.92` | template cosine merge candidate (default 0.92) |
| `--warp-max` | `0.06` | \|alpha-1\| width gate; above this keep separate (default 0.06) |
| `--amp-gate` | `1.4` | \|delta log\|F1\|\| energy gate (default 1.4, wide) |
| `--min-cluster` | `40` | fragments smaller than this are left untouched |
| `--var-budget` | — | path to a fiber-calibrate .npz; adds a curated PC-variance stopping gate (merge rejected once a merged cluster would be more spread than a real unit) |
| `--var-scale` | `1.0` | multiply the loaded variance allowance (dial the operating point: >1 looser/more merging, <1 tighter; floor is conservative, ~1.5-2x reaches the baseline) |
| `--out-stage` (`--out-tag`) | — | post-fiber stage tag for the merged result (default 'defrag', single token) |
| `--ccg-refrac-ms` | `0.0` | refractory cross-correlogram veto window (ms); 0 disables. ~1.5 to enable. Power-aware: abstains where firing rates are too low to show a dip (e.g. g5). |
| `--ccg-thr` | `0.3` | cross-CCG ratio above which a powered pair is vetoed |
| `--ccg-min-exp` | `5.0` | min expected coincidences for the veto to act |
| `--ccg-censor-ms` | `0.3` | duplicate censor band for the cross-CCG (ms) |
| `--gt-clu` | — | ground-truth .clu to score before/after the merge against |
| `--gt-res` | — | .res for the ground truth (timestamp alignment if it covers a window) |

## Positions & geometry

### `fiber-cpos`

Write a per-spike cluster-position sidecar (.cpos) by localizing each cluster's median RAW template (monopole+dipole).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--peak` | `16` | peak sample index within the window |
| `--spk` | — | path to a STANDARD/raw .spk (preferred over .fil); never the stderiv .spkD |
| `--spk-method` | `standard` | method of the raw .spk to resolve: <base>.spk.<spk-method>.<elec> |
| `--fil` | — | path to raw .fil (fallback if no standard .spk) |
| `--fil-offset` | `0` | first absolute sample of the .fil (0 for full recording) |
| `--clu-method` (`--method`) | `stderiv` | source-clu feature space BEFORE the group (standard\|stderiv\|...) |
| `--clu-stage` (`--in`) | `refine` | source-clu fiber STAGE AFTER the group: read <base>.clu.<clu-method>.<elec>.<clu-stage> |
| `--in-clu` | — | explicit .clu path (overrides --clu-method/--clu-stage) |
| `--out-method` | — | cpos method BEFORE the group (default: mirror --clu-method) |
| `--out-stage` (`--out`) | — | cpos fiber STAGE AFTER the group (default: mirror --clu-stage) |
| `--min-spikes` | `15` |  |
| `--max-spikes` | `20000` | spikes per cluster its template and position are taken from (seeded random sample; 0 = all). Bounds memory: a 380k-spike cluster in float64 alone is ~1.3 GB |
| `--no-dipole` | flag (off) |  |
| `--no-templates` | flag (off) | skip per-cluster median templates in the .clusters.npz |
| `--amp-algo` (`--amp-method`) | `pc1` | per-channel amplitude profile for the position inverse: pc1=rank-1 denoised template (default, sharpest footprint + most precise), wave=median-waveform ptp, ptp=median per-spike ptp (legacy; ~4-sigma noise floor on far channels flattens the footprint). — choices: `pc1`, `wave`, `ptp` |
| `--amp-basis` | `auto` | amplitude basis the gate-facing positions use: 'pca'=read .pca.standard.<elec> (PC1 score per channel = the .fet amplitude); 'fit'=group basis from .spk; 'auto'=pca if present else fit; 'none'=per-cluster SVD — choices: `auto`, `pca`, `fit`, `none` |
| `--no-amp-basis` | flag (off) | alias for --amp-basis none (per-cluster SVD) |
| `--nboot` | `0` | bootstrap draws for the depth/distance percentile CIs (z_lo/z_hi/y_lo/y_hi). This loop is ~5x the rest of the cost (the dominant runtime); positions (x0,y0,z0,A) and the energy-tercile depth-shift do NOT use it. Use --nboot 0 for identical positions ~5x faster (analytic sig_y is still written; the percentile CIs become NaN). |
| `--probe` | — | probe file(s) for geometry (else from chunk xy via YAML) |
### `fiber-localize`

Localize fibers (distance + depth + orientation) from raw waveform spread.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--nchan` | — | override: channels in this group (default from YAML) |
| `--probe` | — | NeuroSuite .probe YAML(s), in global-channel order (default: the probe named in <session>.yaml) |
| `--channels` | — | comma-separated global channel ids of this group (else read <session>.yaml) |
| `--session` | — | session for channel/probe lookup if --channels/--probe omitted |
| `--clu` | — | cluster file (pass the re-linked .clu) |
| `--no-dipole` | flag (off) |  |
| `--min-n` | `50` |  |
| `--nboot` | `0` | spike bootstrap draws for depth/distance CIs; 0 (default) uses the analytic Gaussian sigma (matches the bootstrap on isolated clusters, ~Nx cheaper). |
| `--amp-algo` (`--amp-method`) | `pc1` | per-channel amplitude profile: pc1=rank-1 denoised template (default, sharpest + most precise); wave=median-waveform ptp; ptp=median per-spike ptp (legacy, carries a ~4-sigma noise floor on far channels). — choices: `pc1`, `wave`, `ptp` |
| `--max-resid` | `0.1` |  |
| `--amp-basis` | `auto` | amplitude denoising basis: 'pca' = read .pca.standard.<elec> eigenvectors (PC1 score per channel = the .fet amplitude); 'fit' = fit one group-wide basis from .spk; 'auto' = pca if present else fit; 'none' = per-cluster SVD — choices: `auto`, `pca`, `fit`, `none` |
| `--no-amp-basis` | flag (off) | alias for --amp-basis none (per-cluster SVD; unstable at low n) |
| `--out` | — |  |
### `fiber-position`

Per-spike drift-independent position along the fiber manifold (from a .fibers file).

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--fibers` | — | <base>.fibers.<method>.<elec> (the estimated manifold) |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--nchan` | — | override: channels in this group (default from YAML) |
| `--ntotal` | — | override: total channels in the .fil (default from YAML) |
| `--channels` | — | comma-separated global channel ids (else from --session/.fibers) |
| `--session` | — | session .yaml for channel/sr/sdiffPairs lookup |
| `--sdiff-pairs` | — | override: the group's sdiffPairs pattern, which a stderiv_C<n> .spk was built with (default from --session) |
| `--sr` | — |  |
| `--clu` | — | cluster file (the re-linked .clu) |
| `--no-relink` | flag (off) | use raw .fibers gid units instead of re-linked tracks |
| `--min-nspk` | `60` | min spikes for a chunk-curve to enter a manifold |
| `--n-u` | `64` | manifold arc-length resolution |
| `--chunk-min` | `20.0` |  |
| `--min-n` | `20` |  |
### `fiber-drift`

Track probe drift over time from the fiber files of a probe's groups.

Positional: `fibers`

| flag | default | description |
|---|---|---|
| `--no-relink` | flag (off) | use raw .fibers gid instead of re-linked units |
| `--min-nspk` | `60` |  |
| `--min-span` | `3` |  |
| `--pitch` | `20.0` | site pitch in µm (depth is in channel units) |
| `--out` | — | drift table TSV |
| `--npy` | — | save the drift curve D(c) in µm as .npy |
### `fiber-cfiber`

Complex-fiber drift/identity test: per curated unit, bin by time and report whether the affine-invariant loop SHAPE stays flat (identity) while the AFFINE rotation/scale drift.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--peak` | `16` | peak sample index within the window |
| `--clu-method` | `stderiv` | source .clu feature space before the group |
| `--clu-stage` | `refine_linked` | source .clu stage after the group |
| `--in-clu` | — | explicit curated .clu path (overrides method/stage) |
| `--spk-method` | `standard` | raw .spk variant to read (.spk.<m>.N) |
| `--bins` | `8` | time bins across the session |
| `--min-spikes` | `200` |  |
| `--min-bins` | `5` | require a unit populate >= this many time bins |
| `--win-pre` | `10` |  |
| `--win-post` | `12` |  |
| `--no-align` | flag (on) | skip per-unit realign before building the loop |
| `--modes` | `2,3,4,-1,-2,-3` | comma list of Fourier modes for the shape |
| `--out` | — | write per-unit metrics .tsv (default <base>.cfiber.<elec>.tsv) |
| `--fig` | — | write a shape_flatness vs rotation_drift summary figure |
### `fiber-chan-svd`

Per-channel SVD/PCA of cluster mean templates: which channels are invariant vs vary across the clusters (a merge/curation aid).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--in-clu` | — | sort to analyze (default canonical .clu) |
| `--clu-method` (`--variant`) | — | method the staged .clu stems from (e.g. stderiv, stderiv_C5) instead of --in-clu |
| `--clu-stage` (`--stage`) | — | post-fiber stage tag of the staged .clu (e.g. refine); pair with --clu-method |
| `--clusters` | — | comma list of .clu ids to include (default: all ids >= 2 with >= --min-n spikes) |
| `--spk` | `standard` | waveform space (default standard = the RAW waveform curation sees) — choices: `standard`, `stderiv` |
| `--n-comp` | `3` | components plotted per channel (default 3) |
| `--min-n` | `30` | skip clusters below this many spikes (noisy template) |
| `--sig-cap` | `2000` | spikes sampled per cluster for the template |
| `--within` | — | examine ONE cluster: split its spikes into --bins time-ordered sub-templates and run the per-channel SVD across them (single-unit view, not across clusters) |
| `--bins` | `12` | --within: time-ordered sub-templates (default 12) |
| `--local-frac` | — | --within: use only a contiguous central fraction of the cluster's timespan (drift-minimal -> the residual per-channel variation is physiological, not drift) |
| `--normalize` | flag (off) | p2p-normalize each template first -> SVD sees SHAPE variation, amplitude drift removed |
| `--out` | — | output PNG path or directory (default next to the session) |
| `--tsv` | — | also write the per-channel metric table here |
### `fiber-pca`

neurosuite-3 .pca/.pcaD basis: fit a per-channel PCA basis from .spk+.clu and write the binary, or inspect one.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--info` | — | print the header of an existing .pcaD and exit |
| `--clu-method` | `stderiv` |  |
| `--clu-stage` | `refine` |  |
| `--data2use` | — | PCA window length (default: nSamples) |
| `--rec-shift` | — | window start sample (default: peak - data2use//2) |
| `--ncomp` | `3` |  |
| `--centered` | flag (off) | store centered flag (projection subtracts the mean) |
| `--stderiv` | flag (off) | fit on .spkD (stderiv) instead of .spk |
| `--out` | — | output .pcaD path (default <base>.pca<D>.<group>) |
### `fiber-adlp`

Amplitude-dependent low-pass of the spike snippets, written as a new waveform variant: every spike gets a zero-phase low-pass whose cutoff is a power law of its amplitude, `fc = clip(fc_ref * (A / A_ref) ** gamma, fc_min, fc_max)`, so small, noise-dominated spikes are smoothed and large ones keep their detail.  Writes `.spk.<out>.<g>`, a `.pca.<out>.<g>` fitted on the filtered snippets in the input basis's window, and `.adlp.<out>.<g>.npz` (per-spike amplitude and cutoff).  Sort the variant with `fiber-session --method <out> --whiten-source spk`: the noise of a per-spike filtered variant is not that of any `.fil` or `.nst`.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--in-variant` | `standard` | waveform variant to filter (exact token; default standard) |
| `--out-variant` | `standard_ADLP` | variant token to write |
| `--fc-ref` | `9000.0` | cutoff (Hz) at A = A_ref. Default 9000: where the median g7 standard spike's spectrum meets the pre-peak noise floor |
| `--a-ref` | — | reference amplitude (default: file median ptp) |
| `--gamma` | `1.2` | cutoff exponent: fc ~ A**gamma (0 = uniform low-pass at --fc-ref) |
| `--fc-min` | `2500.0` | lowest cutoff (Hz) |
| `--fc-max` | — | highest cutoff (Hz); default Nyquist, so large spikes pass unfiltered |
| `--order` | `2` | Butterworth order (applied forward+backward) |
| `--scope` | `spike` | spike = one cutoff from the largest channel; channel = a cutoff per channel — choices: `spike`, `channel` |
| `--amp-lo` | `-6` | amplitude window start, samples from peak |
| `--amp-hi` | `10` | amplitude window end, samples from peak |
| `--block` | `40000` | spikes per processing block |
| `--no-pca` | flag (off) | do not fit/write .pca.<out>.<g> |
### `fiber-branch`

Flag units whose spikes branch off the single fiber d(r) (a second, energy-independent, depth-coherent waveform class).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--clu` | — | unit-defining .clu (e.g. the .intrachunk or .linked clu); default resolves the canonical sort |
| `--clu-method` | `stderiv` |  |
| `--clu-stage` | `refine_linked` |  |
| `--min-n` | `400` | skip units with fewer spikes (branch test needs samples) |
| `--pitch` | `20.0` | probe site pitch (um) for the depth-coherence gate |
| `--depth-um` | `8.0` |  |
| `--sep-min` | `2.2` |  |
| `--ecorr-max` | `0.25` |  |
| `--dbic-min` | `20.0` |  |
| `--out` | — | write a per-unit branch report .npz |

## Curation, QC & scoring

### `fiber-refit`

Refit the fiber model (per-unit, per-chunk templates / positions / signatures) to a MANUALLY CURATED .clu, taking the curator's grouping as final (no re-merge/split).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--clu-method` (`--method`) | `stderiv` | feature space of the curated clu |
| `--clu-stage` (`--variant`, `--in`) | `curated` | stage tag of the curated .clu to refit (e.g. 'curated') |
| `--in-clu` | — | explicit curated .clu path |
| `--cpos-method` | — | cpos method for positions (default: --clu-method) |
| `--cpos-stage` | — | cpos stage for positions (default: --variant) |
| `--relocalize` | flag (off) | re-localize the curated units here from raw .spk/.fil instead of reading a cpos table |
| `--spk-method` | `standard` | raw .spk method for --relocalize |
| `--gate` | `cfiber` | shape descriptor to attach to each signature (default cfiber) — choices: `cfiber`, `wave`, `none` |
| `--chunk-minutes` (`--chunk-min`) | `12.0` |  |
| `--min-n` | `12` | min spikes for a per-chunk signature |
| `--out-stage` (`--out`) | — | stage tag for the refit units (default '<variant>_refit') |
### `fiber-reject`

Reassign per-cluster outlier spikes to a better-fitting cluster or to noise.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--peak` | `16` | peak sample index within the window |
| `--clu-method` | `stderiv` | variant of the input .clu (before the group) |
| `--clu-stage` | `refine` | stage of the input .clu (after the group) |
| `--feat-method` | `standard` | .pca/.spk variant for the feature space (standard=amplitude, stderiv=clustering) |
| `--spk` | — | explicit .spk path (else <base>.spk.<feat-method>.<group>) |
| `--out-stage` | — | output .clu stage (default: <clu-stage>_reject) |
| `--noise-id` | `1` | cluster id outliers fall to when no cluster fits |
| `--chi2-p` | `0.9999` | per-spike outlier gate (chi^2 quantile) |
| `--shrink` | `0.1` | covariance shrinkage toward diagonal (0=full cov, 1=diagonal) for conditioning |
| `--support-fraction` | `0.75` | MCD clean-core fraction (1 - max contamination the robust cov tolerates) |
| `--no-robust` | flag (off) | use a plain (non-robust) covariance instead of MCD (faster; masks contaminants) |
| `--no-reassign` | flag (off) | send every outlier to noise (skip cross-cluster reassignment) |
| `--min-n` | `50` | min spikes for a cluster to get a robust model |
### `fiber-stats`

Extract per-(chunk,cluster) fiber statistics from an existing sort (no re-clustering).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--sdiff-pairs` | — | override: the group's sdiffPairs pattern, which a stderiv_C<n> .spk was built with (default from YAML) |
| `--clu-method` | `stderiv` | feature space BEFORE the group (standard\|stderiv\|...); default stderiv |
| `--clu-stage` (`--variant`) | `refine` | fiber STAGE AFTER the group: read <base>.clu.<clu-method>.<elec>.<variant> (default: refine; '' = no stage) |
| `--in-clu` | — | explicit .clu path (overrides --clu-method/--variant) |
| `--chunk-min` | `12.0` |  |
| `--overlap-min` | `4.0` |  |
| `--whole-session` | flag (off) | one row per cluster over the whole session (single whitener) |
| `--min-cluster` | `20` | skip clusters smaller than this |
| `--n-grid` | `40` |  |
| `--fibers-stage` (`--method`) | — | post-fiber stage tag of the written .fibers file (<base>.fibers.<clu-method>.<group>.<stage>). Default: mirror --clu-stage, since the stats describe that clu |
| `--out` | — |  |
### `fiber-qc`

Per-group QC report (rate, ISI violation, SNR, amplitude, presence) rendered as an interactive HoloViz/Bokeh HTML, with a metrics CSV.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--clu-method` | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--variant`) | `refine` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path |
| `--refrac-ms` | `1.5` |  |
| `--censor-ms` | `0.3` |  |
| `--presence-bins` | `120` |  |
| `--min-spikes` | `20` |  |
| `--isi-thr` | `0.01` | ISI-violation fraction to flag (default 0.01) |
| `--snr-thr` | `4.0` | SNR below this is flagged lowSNR (default 4) |
| `--presence-thr` | `0.5` | presence below this is flagged intermittent (lower for sparse data; default 0.5) |
| `--gt-clu` | — | ground-truth .clu to score against (fiber-score) |
| `--gt-res` | — | .res for the ground truth (timestamp alignment) |
| `--out` | — | output HTML path (default <base>.qc.<elec>.html) |
### `fiber-score`

Score a candidate .clu against a ground-truth .clu (ARI, V-measure, pairwise precision/recall, per-unit and split/merge diagnostics).

| flag | default | description |
|---|---|---|
| `--candidate` (`--cand`) | — | candidate .clu file |
| `--gt` (`--ground-truth`) | — | ground-truth .clu file |
| `--candidate-res` | — | .res for the candidate (for timestamp alignment) |
| `--gt-res` | — | .res for the ground truth (for timestamp alignment) |
| `--gt-noise` | `0,1` | GT cluster ids to exclude from scope (default 0,1) |
| `--cand-noise` | `""` | candidate cluster ids to drop from scope (default none) |
| `--split-tol` | `0.2` | largest-piece shortfall to call a unit split |
| `--merge-frac` | `0.2` | min share for a GT unit to count in a merge |
| `--top` | `8` | how many worst units / merges to list |
| `--json` | — | also write the full summary as JSON |
### `fiber-contam`

Contamination QC for an existing sort: flag two-cell mixtures that ISI checks miss, via the per-channel derivative-distribution bimodality of the stderiv spikes (amplitude/burst axis rejected).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--clu-method` | `stderiv` | feature space before the group (default stderiv) |
| `--clu-stage` (`--variant`) | `refine` | fiber stage after the group: read <base>.clu.<clu-method>.<elec>.<variant> (default refine; '' = no stage) |
| `--in-clu` | — | explicit .clu path (overrides --clu-method/--variant) |
| `--min-cluster` | `60` | skip clusters smaller than this |
| `--n-pc` | `4` | top within-cluster SVD components scanned |
| `--n-null` | `16` | single-mode surrogate draws for the null |
| `--burst-cos` | `0.92` | sub-template shape cosine at/above this is one bursting cell, not flagged |
| `--seed` | `0` |  |
| `--out` | — | write the ranked table to this TSV path |
| `--split` | flag (off) | write a new staged .clu (tag '<variant>.csplit') with each flagged two-cell cluster recursively QC-split into sub-ids on its bimodal axis |
| `--max-split` | `6` | max sub-clusters a single flagged cluster may be split into (default 6) |
### `fiber-lowmix`

Split low-amplitude units that are mixtures of sources.  After noise whitening a unit at or below
`--amp-quantile` is split into groups; a group that copies the shape of another unit is returned to
it, a group that copies nothing is quarantined (to the noise, kept as `.clc` children, or as a unit
of its own: `--novel`).  Writes `.<in>_lowmix` and the `.lmx` table.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--signal` | — | continuous filtered int16 file (BASE.fil) for the noise |
| `--signal-start` | `0` | absolute sample of the signal's first row |
| `--total-channels` | — |  |
| `--channels` | — | group channels, e.g. 40-47 (default: session yaml) |
| `--clu-method` (`--method`) | `stderiv_C5_D34` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `""` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--spk-variant` | `standard` | waveforms to split on (raw: the amplitude law holds) |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--units` | — | comma-separated units to examine (overrides the amplitude pick) |
| `--amp-quantile` | `0.3333333333333333` | units at or below this quantile of peak-to-peak amplitude (among units with >= --min-n spikes) are examined; 1 = every unit [FK_LOWMIX_AMP_QUANTILE; default 0.3333333333333333] |
| `--min-n` | `150` | spikes a unit needs to be examined [FK_LOWMIX_MIN_N; default 150] |
| `--min-group` | `30` | smallest group acted on; smaller groups stay with the unit [FK_LOWMIX_MIN_GROUP; default 30] |
| `--deg` | `20` | Legendre degree per channel (20 for 42 samples: split-half optimum) [FK_LOWMIX_DEG; default 20] |
| `--k-max` | `4` | most groups per unit [FK_LOWMIX_K_MAX; default 4] |
| `--null-mult` | `2.0` | split only if BIC gain > NULL_MULT * null gain + NULL_ADD [FK_LOWMIX_NULL_MULT; default 2.0] |
| `--null-add` | `0.02` | see NULL_MULT (BIC gain per spike) [FK_LOWMIX_NULL_ADD; default 0.02] |
| `--noise-n` | `20000` | spike-free .fil snippets for the noise covariance [FK_LOWMIX_NOISE_N; default 20000] |
| `--copy-cos` | `0.95` | shape cosine that makes a group a copy of another unit [FK_LOWMIX_COPY_COS; default 0.95] |
| `--novel-cos` | `0.9` | below this a non-core group matches no unit: quarantined (--novel noise) or kept [FK_LOWMIX_NOVEL_COS; default 0.9] |
| `--max-shift` | `6` | +-samples searched when matching templates [FK_LOWMIX_MAX_SHIFT; default 6] |
| `--template-min-n` | `100` | spikes a unit needs to serve as a match template [FK_LOWMIX_TEMPLATE_MIN_N; default 100] |
| `--refrac-ms` | `1.5` | a copy returns only if its coincidences with the target in (0.6, REFRAC] ms stay below max(0.3, 1.5 x the target's own ratio), against the local 3-6 ms rate (0 = off: shape alone decides) [FK_LOWMIX_REFRAC_MS; default 1.5] |
| `--refrac-min-exp` | `3.0` | coincidences that must be expected before the refractory test may veto [FK_LOWMIX_REFRAC_MIN_EXP; default 3.0] |
| `--copy-on-abstain` | `0` | 1 = a shape copy also returns when the refractory test has no power; 0 = it stays its own unit (measured on g6: shape-only copies sit at 0.68 of the local rate against their target -- half of them are not the same neuron) [FK_LOWMIX_COPY_ON_ABSTAIN; default 0] |
| `--novel` | `noise` | noise = novel groups to noise (1), as a reviewable .clc child; keep = each novel group becomes its own unit [FK_LOWMIX_NOVEL; default noise] |
| `--seed` | `0` | seed for subsampling, noise snippets and the GMM [FK_LOWMIX_SEED; default 0] |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_lowmix) |
### `fiber-rdr`

Per-cluster contamination score from the RMS of the residual's temporal derivative, against the clean amplitude line (a QC table; moves no spike).

Each cluster's raw windows are aligned as Klusters' realign does (threshold 0.10), a median template is
taken per `--chunk-min` chunk, and D = RMS over the window of diff(spike − template) is computed per spike
and channel, in units of the noise's derivative RMS (exact from the group's `.nst`, else from the
windows' lead-in).  A clean cell's D still grows with the channel's amplitude A, as
median D² = D0² + k·A² (g6 0316 clean units: 1.105 + 0.00153·A²).  The line is the lower envelope of every
cluster's channels, a quantile regression at `--fit-quantile` (0.25), so it needs no labels and holds when
most clusters are dirty (`--fit clip` is the 0.53.0 least-squares fit; `--line` fixes it).  The score is the largest
observed/expected excess, √(D² − D0²) / (√k·A), over channels of at least `--min-amp` SD; clean
clusters sit near 1.  Measured: g6 0316, dirty units 1.77–2.57 against clean ≤ 1.65; g7 0312 against the
old curation (below vs at least 90% purity), AUC 0.87 / 0.79 / 0.85 on three sorts, and `--thr 2.0` flags
50–78% of the mixed and 9–22% of the pure clusters.  Knobs `FK_RDR_*`; step `rdr` of the exp plan.  Writes
`<base>.rdr.<clu-method>.<group>[.<stage>].tsv`: cluster, n, largest amplitude, score, its channel, flag,
and per-channel amplitude and median D.

Positional: `session`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` |  |
| `--clu-stage` (`--in`) | `""` | post-fiber stage tag of the .clu to score |
| `--in-clu` | — | explicit .clu path (overrides --clu-method/--clu-stage) |
| `--spk-method` | `standard` | waveform axis (raw windows; default standard) |
| `--nst` | — | .nst path (default <base>.nst.<spk-method>.<elec> if present) |
| `--chunk-min` | `12.0` | FK_RDR_CHUNK_MIN: one template per chunk of this length, minutes (0: one per cluster) |
| `--min-n` | `40` | FK_RDR_MIN_N: clusters with fewer spikes are skipped |
| `--cap` | `4000` | FK_RDR_CAP: spikes sampled per cluster |
| `--min-amp` | `4.0` | FK_RDR_MIN_AMP: channels below this amplitude (noise SD) are not scored |
| `--align-min-score` | `0.1` | FK_RDR_ALIGN_MIN_SCORE: Klusters realign threshold (Klusters' own: 0.70) |
| `--fit` | `quantile` | FK_RDR_FIT: clean-line fit -- quantile (lower envelope) or clip (least squares, 3-MAD clip) — choices: `quantile`, `clip` |
| `--fit-quantile` | `0.25` | FK_RDR_FIT_QUANTILE: quantile of the quantile-regression fit |
| `--thr` | `2.0` | FK_RDR_THR: flag clusters whose ratio reaches this |
| `--line` | `""` | FK_RDR_LINE: fixed clean line D0SQ,K instead of fitting it |
| `--out` | — | output TSV (default <base>.rdr.<clu-method>.<elec>[.<stage>].tsv) |
| `--seed` | `0` |  |
| `--chunks` | `""` | FK_CHUNKS: process only these 0-based chunks, e.g. 14-16 or 3,7 ('' = all); the other chunks' spikes go to the reserved clusters 16777116+chunk |
| `--chunk-length` | `12.0` | FK_SESSION_CHUNK_MIN: chunk length in minutes that --chunks counts in |
### `fiber-manifold`

The off-spike-channel field manifold of a unit, in sliding windows, as children and as a feature space
(a refinement stage; moves no spike between units).  After the unit's own template is subtracted,
the channels it has little power on still carry the fields of neighboring cells that fired within the
window (before / with / after the spike) and the unit's own far field -- structure the per-channel PCA
features give no budget.  Per spike one field event is fitted on those channels,
A·g((t−τ)/w)·exp(−|ch−p|/λ) (g the unit's own dominant-channel shape; a matched filter, noise-whitened
on the off channels from the group's `.nst` or `--signal`'s spike-free snippets, a coarse grid of lag ×
position × decay then a refinement), in sliding windows of `--window-min` every `--step-min`, each with
its own template (the per-sample median of the window's best-fitting spikes, so the unit's drift is
followed and a minority's fields do not leak into it).  `--channels-set full` fits the same
model over every channel of the group instead (the unit's own misfit and collisions become fields;
position over the whole group).  Children: time bin × class (plain, or position
bin × before / coincident / after), at most `--max-children` per unit.  Writes `.clu` (unchanged),
`.clc`/`.clp` at `<clu-stage>_manifold` (or `--out-tag`), `.fet.manifold.<g>` -- snr×100 | lag_µs |
position×100 | decay×100 | amplitude | window | class | isi_flag | amp_dom | time, a feature space
Klusters lists under *Space* -- and `.mft.<method>.<g>.<tag>.tsv` (children and windows).  The ISI
flag marks, of each pair closer than `--refrac-ms`, the member farther from the unit's median waveform.
Units run in parallel (`--jobs`, one process each); with the GPU backend on (the default where CuPy sees a
device; `FIBER_KIT_GPU=0` turns it off) the matched-filter products run on the GPU (CuPy).  g6 0312 unit 5 (311k spikes, 67 windows): 19% of spikes carry a field at SNR ≥ 4
(noise 0.7%), 20 s serial.  Knobs `FK_MANIFOLD_*`; profile `klusters-manifold` runs it alone on a
Klusters selection (`fk install klusters-plugin`: the `fiber-kit-manifold` plugin).

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--signal` | — | continuous filtered int16 file (BASE.fil) for per-window noise; default: the group's .nst, else the unit's own baseline |
| `--signal-start` | `0` | absolute sample of the signal's first row |
| `--total-channels` | — |  |
| `--channels` | — | group channels, e.g. 40-47 (default: session yaml) |
| `--clu-method` (`--method`) | `stderiv_C5_D34` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `""` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--units` | — | comma-separated units to examine (default: every unit with >= --min-n) |
| `--off-channels` | — | off-spike channels as group indices, e.g. 3,4,5,6,7 (default: by --off-frac) |
| `--window-min` | `20.0` | sliding window length (minutes) [FK_MANIFOLD_WINDOW_MIN; default 20.0] |
| `--step-min` | `5.0` | window step (minutes); each spike takes the nearest window's fit [FK_MANIFOLD_STEP_MIN; default 5.0] |
| `--min-n` | `2000` | spikes a unit needs to be examined [FK_MANIFOLD_MIN_N; default 2000] |
| `--min-window-n` | `300` | spikes a window needs for its own template; fewer: the neighbor's [FK_MANIFOLD_MIN_WINDOW_N; default 300] |
| `--spk-variant` | `standard` | the waveform space the fields are fitted in: any <base>.spk.<variant>.<g> (standard = the raw waveforms; stderiv, a whitened space...). The noise covariance comes from the matching .nst, else --signal, else white [FK_MANIFOLD_SPK; default standard] |
| `--channels-set` | `off` | channels the field is fitted on: off = the off-spike channels (by --off-frac / --off-channels), full = every channel of the group [FK_MANIFOLD_CHANNELS; default off] — choices: `off`, `full` |
| `--off-frac` | `0.4` | a channel is off-spike when its template trough is below this fraction of the deepest channel's (used when --off-channels is unset) [FK_MANIFOLD_OFF_FRAC; default 0.4] |
| `--min-off` | `3` | at least this many off-spike channels (the shallowest are added) [FK_MANIFOLD_MIN_OFF; default 3] |
| `--snr` | `4.0` | field present when the matched-filter SNR (noise-sd units) is at least this [FK_MANIFOLD_SNR; default 4.0] |
| `--lag-ms` | `0.9` | largest \|lag\| searched (ms) [FK_MANIFOLD_LAG_MS; default 0.9] |
| `--dead-ms` | `0.6` | \|lag\| below this is 'coincident' (the detector's dead time) [FK_MANIFOLD_DEAD_MS; default 0.6] |
| `--pos-bins` | `3` | position bins over the off-channel span (classes = bins x 3 timings) [FK_MANIFOLD_POS_BINS; default 3] |
| `--max-children` | `200` | most children per unit (time bins coarsen to fit) [FK_MANIFOLD_MAX_CHILDREN; default 200] |
| `--time-bins` | `12` | time bins the plain class is split into (0 = one plain child) [FK_MANIFOLD_TIME_BINS; default 12] |
| `--refrac-ms` | `2.0` | ISI below this flags the pair's farther-from-median member (0 = off) [FK_MANIFOLD_REFRAC_MS; default 2.0] |
| `--noise-n` | `20000` | noise snippets for the SNR calibration (drawn from the .nst or the .fil) [FK_MANIFOLD_NOISE_N; default 20000] |
| `--write-fet` | `1` | write the .fet.manifold.<g> feature space (1) or not (0) [FK_MANIFOLD_WRITE_FET; default 1] |
| `--seed` | `0` | random seed (noise draws) [FK_MANIFOLD_SEED; default 0] |
| `--jobs` | `0` | units examined in parallel (processes); 0 = one per CPU, 1 = serial [FK_MANIFOLD_JOBS; default 0] |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_manifold) |
| `--fet-method` | `manifold` | method token of the written feature space |
### `fiber-flag-artifacts`

Flag acquisition artifacts before clustering, from the unwhitened temporal derivative.  Writes an
exclusion mask `.clu` (`<base>.clu.<spk-method>.<elec>.<out-stage>`) with one label per spike of the
`.res`; `fiber-session --exclude-clu` leaves the flagged spikes out of the sort and emits them as
cluster 0.  `fiber-flag-collisions` adds to the same mask, so it runs after this stage.

Positional: `args`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--spk-method` (`--spk-variant`) | `standard` | waveform axis (standard = the unwhitened curation axis these features assume) |
| `--out-stage` (`--out-tag`, `--out`) | `artifact` | stage tag of the emitted mask .clu |
| `--dry-run` | flag (off) | report the flagged count, write nothing |
| `--chunks` | `""` | FK_CHUNKS: process only these 0-based chunks, e.g. 14-16 or 3,7 ('' = all); the other chunks' spikes go to the reserved clusters 16777116+chunk |
| `--chunk-length` | `12.0` | FK_SESSION_CHUNK_MIN: chunk length in minutes that --chunks counts in |
| `--hf-frac` | `0.9` | FK_FLAG_HF_FRAC (default 0.9) |
| `--d-crest` | `0.0` | FK_FLAG_D_CREST (default 0.0) |
| `--sat-adu` | `32000` | FK_FLAG_SAT_ADU (default 32000) |
| `--batch` | `50000` | FK_FLAG_BATCH (default 50000) |
### `fiber-flag-collisions`

Flag probable collisions BEFORE clustering (0.71.0), so the sort does not spend its effort on
windows that hold two spikes -- they sit between their two units and pull the clusters together --
and `fiber-unmix` explains them afterwards against units built without them.

The score needs only the `.spk`: `p(s)` = the noise-normalised energy over the channels at sample
`s`; spikes are binned by their peak energy, and a spike's score is how far, in MADs of its bin,
its `p(s)` rises above the bin's median anywhere more than `--guard` samples from the peak.  A
spike scoring above `--score-min` is flagged; so is, whatever its score, a spike with another
detection within `--neighbour` samples.  The threshold is on the score, not a quantile of it, so it
does not depend on how many collisions a group holds; `--max-share` caps the flagged share.

Measured on sirotaA-jg-000005-20120312 group 8 (815,728 spikes; known two-spike windows = the 7,418
spikes with another detection 9-26 samples away; kept / noise = what `fiber-clean` later made of
the spike), the score alone:

| `--score-min` | of all spikes | of the known pairs | of kept, isolated spikes | of noise |
|---|---|---|---|---|
| 8 | 10.7 % | 81 % | 3.5 % | 16.5 % |
| 12 (default) | 5.8 % | 66 % | 1.5 % | 9.4 % |
| 15 | 3.9 % | 55 % | 0.9 % | 6.5 % |
| 20 | 2.2 % | 41 % | 0.4 % | 3.8 % |

With the neighbor rule 6.2 % of that group is flagged.  Those known pairs are collisions in which
BOTH spikes were detected; how often a collision with a smaller, undetected partner is flagged was
not measured there (on the test fixture, partners at 0.6-1.1 of their template: 99 %).  A partner
within `--guard` samples of the peak is not seen.

What it buys is the flagged spikes kept out of the units, not a better sort of the rest: on
chunks 2-5 of that group `fiber-session` reached 76.5 % time-local purity without the flagged
spikes and 76.4 % when they were sorted along and dropped afterwards (75.0 % with them in).

Output: the exclusion mask `<base>.clu.<spk-method>.<group>.<out-stage>` -- by default the one
`fiber-flag-artifacts` writes, kept and added to (collisions as 2).  With `FK_SESSION_EXCLUDE=1`
`fiber-session` leaves masked spikes out of every chunk and emits them as cluster 0;
`fiber-unmix --noise-ids 0,1` then explains them.  Run it after `fiber-flag-artifacts`.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--spk-method` (`--spk-variant`) | `standard` | waveform file the score is taken on (default standard) |
| `--out-stage` (`--out-tag`, `--out`) | `artifact` | stage tag of the mask .clu (default artifact: fiber-flag-artifacts' mask, which is kept and added to) |
| `--score-min` | `12.0` | a spike whose off-spike score exceeds this is flagged (default 12, in MADs of its peak-energy bin; the module header has the measured rates for 8-20) |
| `--max-share` | `0.0` | most of the spikes the score may flag: the threshold is raised to keep to it (default 0 = no cap) |
| `--guard` | `8` | samples either side of the peak the score ignores |
| `--neighbour` | `-1` | a spike with another detection within this many samples is flagged whatever its score (default -1 = half a window; 0 = off) |
| `--bins` | `20` | peak-energy bins the expected tail is taken in |
| `--dry-run` | flag (off) | report the flagged counts, write nothing |
### `fiber-clean`

Separate the clean part of a sort from what it does not trust (0.69.0; doubtful clusters 0.78.0): the
two Klusters tools as one pass over a flat `.clu`.

1. **Core cut** (`fiber_corecut`, a numpy port of Klusters' "Split Off Spurious Spikes",
   `corecut.h`) on every cluster of at least `--cc-min` spikes, on the RAW `.spk.standard` windows:
   the spikes past the cut become a **cut** cluster, one per source cluster.
2. **Quality value** of what is left (`fiber_corecut.residual_variance`, the waveform view's quality
   dot), on the session's method `.spk`: a cluster at or above `--q-dirty` is **dirty**.
3. A cluster left with fewer than `--min-keep` spikes is **small**; every cluster in `--junk` is **junk**.

**Nothing goes to the noise by default.**  Cut clusters get new ids; dirty, small and junk clusters keep
theirs.  All of them are listed in `<base>.doubtful.<method>.<g>.<out>.tsv` (cluster, kind, source, n,
level; `fiber_doubtful`), which the next stages read: `fiber-xcorr-merge` and `fiber-residual-merge` do
not merge them (`--merge-doubtful` to), `fiber-unmix` explains them against the clean units and leaves
what nothing explains where it is, and `fiber-unmix-children` puts each cut cluster under the unit it
was cut from, as a child.  `--to-noise cut,dirty,small,junk` (any subset) sends those kinds to the noise
cluster as before 0.78.0.  Why: on group 8 the old behavior left 170,063 spikes in clusters 0/1 after
fiber-unmix, and the curator found nearly all of them to be real units' spikes, cut off from the
clusters they came from.

Cluster 0, the noise cluster and reserved clusters are left as they are.  Writes a flat `.clu` (the
`.clc`/`.clp` hierarchy is not rebuilt), `<base>.clean.<method>.<g>.<out>.tsv` (cluster, spikes in,
spikes kept, the cut's channel, quality value, kept | passed | dirty | small | junk, the cut cluster's
id) and the doubtful list.

It trades yield for purity.  On sirotaA-jg-000005-20120312 group 8 (fs_polish, against the curated
file, purity within 10-minute bins): purity 93.0 -> 95.8 %, clusters >= 90 % pure 57 -> 66 %,
curated spikes held 77.1 -> 53.7 %.  The cut took 29 % of the kept clusters' spikes, most of them
spikes of the same unit -- what `fiber-unmix` is for.  The loop:

```yaml
pipeline:
  - {stage: fiber-clean,   in: fs_polish,       out: fs_clean, params: {junk: "<polish residue id>"}}
  - {stage: fiber-unmix,   in: fs_clean,        out: fs_clean_unmix}
  - {stage: fiber-session, in: fs_clean_unmix,  out: round2, params: {exclude-units: "<every id above 1>", exclude-as: noise}}
```

The port gives the header's keep mask spike for spike on the clusters it was compared on
(test/test_clean.py states which).

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fiber_session` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--noise-id` | `1` | the noise cluster (default 1) |
| `--to-noise` | `""` | kinds sent to the noise cluster instead of staying doubtful clusters: any of cut, dirty, small, junk, comma-separated (default none; 'cut,dirty,small,junk' is the behavior before 0.78.0) |
| `--junk` | `""` | clusters marked junk whole (doubtful, or the noise with --to-noise junk): ids, and/or the word `residue` for the residue cluster fiber-polish recorded for the input stage |
| `--keep-ids` | `""` | clusters passed through untouched |
| `--core-cut` | `1` | 1 = core cut per cluster (default), 0 = quality only |
| `--cc-min` | `200` | smallest cluster the core cut runs on (default 200) |
| `--cc-max` | `40000` | most spikes of a cluster that are ordered; above it an evenly spaced subset (default 40000) |
| `--q-dirty` | `0.52` | a cluster whose quality value is at or above this is dirty (default 0.52, the red of Klusters' quality dot; 0 = no quality test) |
| `--q-spikes` | `1000` | spikes per cluster the quality value is taken on |
| `--min-keep` | `50` | a cluster left with fewer spikes is small (doubtful) |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_clean) |
| `--readmit` | `0.0` | after the core cut, return the cut spikes that fit their source's median as well as the kept spikes' Nth percentile does (e.g. 90; default 0 = off) |
| `--jobs` | `0` | worker processes for the core cuts (default 0 = one per core; 1 = in this process). The labels do not depend on it |
### `fiber-autoclean`

The curator's clean-up of messy children, as one pass over a sorted stage (0.110.0).  A child of a
sorted cluster is often one unit with other spikes mixed in; in Klusters it is cleaned with "Split Off
Spurious Spikes", then "Strip Residual Outliers", once or twice each.  The stage does that to every
messy unit and does nothing to the others.

0. **Artifacts.**  A spike whose raw window has a channel at or near zero for `--zero-run` samples in a
   row (a blanked or dropped channel) goes to cluster 0, whatever cluster it was in.  Near zero is a
   magnitude of at most `--zero-eps` (0.05) times the channel's noise; `--zero-eps 0` is exactly zero
   (the rule before 0.110.2).  `--flat-k K`
   sends there, too, the spikes with no signal: largest peak-to-peak on any channel under K times that
   channel's noise (1.4826 x MAD of the window edges).  Off by default, as K has not been settled.
1. **Messy** = a unit of at least `--min-n` spikes whose quality value (`fiber_corecut.residual_variance`,
   the waveform view's dot, on the method `.spk`) is at or above `--q-dirty` (0.52, where the dot turns
   red).  `--q-dirty 0` treats every unit as messy.
2. `--core-cuts` times the **core cut** (`fiber_corecut.analyse`, Klusters' `corecut.h`) on the RAW
   `.spk.standard`, on units of at least `--cc-min` spikes.
3. `--strips` times the **residual-outlier strip** (`fiber_corecut.residual_outliers`: `--strip-k` MAD,
   `--strip-chunk-min` minute chunks).
4. `--kk-out 1` (off by default): the taken-out spikes are sorted with the classic KlustaKwik
   (`klustakwik.py`, no time chunks) on `--kk-features` median-waveform-residual components -- what
   Shift+M does in Klusters; pieces of at least `--kk-min-n` spikes become units of their own.

The units are the stage's **children** when it has a `.clc/.clp` hierarchy (fiber-cluster), else its
clusters.  With `--pieces children` (default) no spike but the artifacts changes cluster: the kept part
keeps its child id and the pieces are new children of the same cluster, so the result opens in Klusters
with the pieces next to what they were cut from.  With `--pieces clusters` the pieces are new clusters,
listed as doubtful (kind `cut`, the source cluster) for the stages that read that list, and no hierarchy
is written.  Cluster 0, the noise cluster and reserved clusters are not examined.

Writes `.clu` (+ `.clc/.clp`) at `--out-tag` and `<base>.autoclean.<method>.<g>.<out>.tsv`: per unit
examined its parent, spikes in, quality value, messy, spikes taken by the cut / the strip / sorted by
KlustaKwik, spikes kept, the kept part's quality value and the pieces (`id:kind:n`).

On sirotaA-jg-000005-20120316-e group 7 (the low-mix children of fc_cluster, 289,991 spikes): 3,125
spikes with a channel at exactly zero to cluster 0 (all between minutes 69.9 and 71.4 and at the end of
the recording; 3,652 with the near-zero rule of 0.110.2, three quarters of the added ones in the same
stretch); 30 of 187 children messy; 5,467 spikes (37.7 % of those children) taken out.  For the eight
children the curator cleaned by hand, the spikes taken out agree with the curator's at
0.90, 0.85, 0.77, 0.74, 0.63, 0.60, 0.55 and 0.53 (measured without the artifact step).  It does not sort the kept part further, and the
curator sometimes does.

**In Klusters** (0.110.1): `fk install klusters-plugin` also installs the descriptor `fiber-autoclean.yaml`.
Select the messy cluster(s) or child(ren) and run *Plugins > fiber-autoclean*: Klusters writes the
selection as a sub-session and runs the stage with `--final-clu` (the seed `.clu` as input, the pieces as
clusters, every selected unit cleaned: the dialog's `q-dirty` is 0).  Each selected unit comes back as its
kept part and its pieces, in the layer the selection came from, as one undo step.  Klusters gives every
id it reads back a new cluster, so the spikes with a zero channel come back as one cluster of their
own, to be moved to the artifact cluster by hand.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fc_cluster` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--noise-id` | `1` | the noise cluster (default 1) |
| `--zero-run` | `8` | a spike with a channel reading exactly zero for this many samples in a row (RAW window) goes to the artifact cluster 0 (default 8; 0 = off) |
| `--zero-eps` | `0.05` | --zero-run counts a sample as zero when its magnitude is at most this fraction of the channel noise (default 0.05; 0 = exactly zero) |
| `--flat-k` | `0.0` | a spike whose largest peak-to-peak over the channels is under this many times the channel noise goes to the artifact cluster 0 too (default 0 = off) |
| `--q-dirty` | `0.52` | a unit whose quality value is at or above this is messy and is cleaned (default 0.52, the red of Klusters' quality dot; 0 = every unit of at least --min-n spikes) |
| `--q-spikes` | `1000` | spikes per unit the quality value is taken on |
| `--min-n` | `100` | smallest unit examined (default 100) |
| `--core-cuts` | `1` | Split Off Spurious Spikes this many times on what is left (default 1; 0 = none) |
| `--strips` | `1` | Strip Residual Outliers this many times on what is left (default 1; 0 = none) |
| `--cc-min` | `200` | smallest unit the core cut runs on (default 200) |
| `--cc-max` | `40000` | most spikes of a unit that are ordered; above it an evenly spaced subset (default 40000) |
| `--strip-k` | `3.0` | the strip's tails: median + k x 1.4826 MAD (Klusters' default 3) |
| `--strip-chunk-min` | `12.0` | the strip scores a unit per this many minutes (Klusters' 12; 0 = the whole session) |
| `--kk-out` | `0` | 1 = sort the taken-out spikes of a unit with the classic KlustaKwik (no time chunks) on their median-waveform residual; its clusters become pieces of their own (default 0) |
| `--kk-features` | `5` | --kk-out: residual components (default 5) |
| `--kk-min-n` | `20` | --kk-out: smallest piece kept apart (default 20) |
| `--pieces` | `children` | children (default): the flat .clu is unchanged and every piece is a new child of the cluster it came out of; clusters: every piece is a new cluster of the flat .clu, listed as doubtful, and no hierarchy is written — choices: `children`, `clusters` |
| `--seed` | `0` | random seed of --kk-out |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_autoclean) |
| `--final-clu` | — | Klusters plugin mode (a sub-session, klusters/fiber-autoclean.yaml): the input is the sub-session's seed .clu (no stage tag), the pieces are clusters, and the result is also written to PATH with the artifacts as one cluster of their own instead of cluster 0 (Klusters gives every id it reads back a new cluster) |
### `fiber-sparse`

Sparse, high-amplitude units that a sort swallowed (0.114.0).  A cell that fires rarely and large leaves a
few dozen spikes; the mixture gives them no component, and they end as the outliers of a large cluster --
about 1 % of it -- or, in pieces, in the noise.  They have no template to match, and extending the host's
template or its amplitude curve to them does not work (their residual on it is 2 to 4 noise sd), so the
fit starts from the outliers themselves:

1. **Candidates**: spikes of amplitude at least `--amp-min` (18; the largest peak-to-peak over the
   channels, in units of the channel noise) that are unlike their cluster -- at least `--rel` (1.5) times
   its median amplitude, or a cosine under `--cos` (0.8) to its template -- and the noise cluster's spikes
   of that amplitude.
2. **Seeds**: the candidates grouped by shape alone (centered windows scaled to unit norm, average
   linkage, cosine distance `--seed-dist` 0.2).  A group of at least `--seed-min` (15) is a seed.  The
   distance has to be tight: at 0.45 different cells run together.
3. **Grow**: each seed gets a line in amplitude on its `--channels` (3) strongest channels -- the waveform
   there as a polynomial of order `--order` (1) in the spike's amplitude on the seed's median.  A spike of
   amplitude at least `--grow-amp` (12) joins the seed it fits best when its amplitude is in the seeds'
   range, its residual is within the `--accept-q` (0.9) quantile of the seeds' own, and it fits the line
   better than its present cluster's template with a free amplitude (`--host-gate`).
4. **Gates**, each dropping the seed and leaving its spikes where they were: `--host-fit` (1.6) -- the
   seeds lie less than that many times farther from their host's template than from their own line, so
   they are the host at another amplitude; `--host-share` (0.05) -- the unit would take more than that
   share of its host, so it splits a cluster and was not swallowed by it; `--max-rate` (0.2 Hz) -- not
   sparse; `--isi-max` (0.02 of the intervals under `--refrac-ms`); `--min-n` (15).  A seed that grows
   beyond `--grow-max` (10) times its seeds ran away and keeps its seeds only.

Each unit kept is a new cluster with one new child.  Nothing else changes; cluster 0 and reserved
clusters are neither searched nor given to.  Report: `<base>.sparse.<method>.<g>.<out>.tsv`, a row per
seed with its sizes, whether it was kept and why not, channel, amplitude, rate and the clusters its spikes
came from.

**Not every new cluster is a cell.**  On sirotaA-jg-000005-20120316-e group 7 at 1200 Hz (fiber-cluster
as of 0.109, 47 clusters) the old curated file has six sparse units of 15 to 73 spikes at 20 to 30 x
noise, each almost whole inside one large cluster.  The stage makes 12 new clusters.  Two are such units:
one holds 44 of a unit's 47 spikes (67 % of the new cluster), one 33 of 65 (94 %).  The other ten are
groups of 18 to 108 odd spikes, most of them from the 24.7 Hz unit's cluster or absent from the reference:
shapes that are not their cluster's, probably collisions.  Four of the six sparse units are not found.
On the 0.113.0 sort of the same group: 10 new clusters, one of them a sparse unit (38 of 65, 88 %).
One group; the reference was curated on 800 Hz data.  The stage is not in any profile.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fc_cluster` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--amp-min` | `18.0` | candidates: smallest amplitude -- the largest peak-to-peak over the channels, in units of the channel noise (default 18) |
| `--rel` | `1.5` | candidates: unlike its cluster when at least this many times its median amplitude (1.5) |
| `--cos` | `0.8` | candidates: ... or when the cosine to its cluster's template is under this (0.8) |
| `--seed-dist` | `0.2` | seeds: cosine distance of the shape grouping (average linkage, unit-norm windows; 0.2) |
| `--seed-min` | `15` | seeds: smallest group that is a seed (15) |
| `--max-candidates` | `8000` | seeds: at most this many candidates are grouped, the largest first (8000) |
| `--channels` | `3` | grow: the seed's strongest channels the line lives on (3) |
| `--order` | `1` | grow: order of the polynomial in amplitude (1 = a line; 0 = the seed's template with a fixed amplitude) |
| `--accept-q` | `0.9` | grow: a spike joins when its residual is within this quantile of the seeds' own (0.9) |
| `--grow-amp` | `12.0` | grow: smallest amplitude of a spike that may join (12) |
| `--grow-max` | `10.0` | gate: a seed that grows beyond this many times its seeds ran away and keeps its seeds only (10) |
| `--host-gate` | `1` | grow: 1 = a spike joins only when it fits the seed's line better than its present cluster's template with a free amplitude (0 = off) |
| `--max-rate` | `0.2` | gate: a unit that fires faster than this (Hz, over the recording) is not sparse -- a part of a larger cluster with another shape -- and is dropped (0.2; 0 = no limit) |
| `--host-fit` | `1.6` | gate: a seed is a cell of its own only when its spikes lie at least this many times farther from their host cluster's template (free amplitude) than from their own line; under it the seed is the host at another amplitude and is dropped (1.6; 0 = off) |
| `--host-share` | `0.05` | gate: a unit that would take more than this share of the cluster most of its spikes are in splits that cluster and is dropped -- a swallowed cell is a sliver of its host (0.05; 1 = off) |
| `--min-n` | `15` | gate: smallest unit kept (15) |
| `--refrac-ms` | `2.0` | gate: the refractory interval, ms (2) |
| `--isi-max` | `0.02` | gate: largest fraction of a unit's intervals under --refrac-ms (0.02) |
| `--noise-id` | `1` | the noise cluster (1) |
| `--seed` | `0` |  |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_sparse) |
### `fiber-recluster`

Klusters' **Recluster Against References** (Actions ▸ Recluster; neurosuite-3
`Data::createFeatureFileAgainst` / `integrateReclusteredClusters(.., against)`), run on every cluster of
`--min-size` (100) to `--max-size` (5,000) spikes, or `--clusters`, or the input stage's doubtful list
(`--doubtful`), in rounds (0.87.0).  Larger clusters are left to the core and noise strips.

A **good** cluster -- a reference, or a cluster a piece can be folded into -- has at least `--good-min-n` (50)
spikes and, on **every** channel, a residual variance around its median waveform of at most `--good-resid`
(1.5) times the channel's noise: the standard `.spk`, the variance over the window without its edges, the noise
the mean square of the edge samples (the first and last tenth), as Klusters' waveform quality dot takes it but
per channel and as a ratio (1 = the background only).  It is taken on the labels at the start of each round.
On 0312 g8 stage X (231 clusters of >= 50 spikes) the worst channel's ratio has a median of 1.05 among the
clusters not on the doubtful list and 2.13 among the doubtful ones; at 1.5, 85 % of the first and 23 % of the
second are good (at 2.0: 94 % and 45 %).

1. **References.**  The good clusters that overlap the mixed one: each spike of the mixed cluster votes
   for its nearest other cluster (Mahalanobis distance in the features, time left out), and a cluster
   with at least `--ref-min-share` (0.05) of the votes overlaps.  `--refs` (3) are drawn at random among them
   (`--ref-pick nearest`: the 3 with the most votes).  `--pairs '5:3,7;9:2'` names them by hand.
   **The references come out exactly as they went in.**
2. **The pool**, as Klusters writes it: the mixed cluster whole; each reference up to max(1000, 3 × the
   mixed cluster) spikes (`--ref-cap`) -- inside the mixed cluster's time span, evenly thinned, or, with
   too few, the span widened to the nearest outside it.
3. **KlustaKwik** on every column of the space's features, time last (the `.fet` of `--spk-method`, else
   the waveforms projected on its `.pca`, else on a 3-component basis per channel fitted here),
   `-MinClusters 2 -MaxClusters 12`, in KiloKlustaKwik's classic two-phase pass (`--kk-chunk-min classic`,
   `-ChunkMinutes 0`).  `one` runs the pool as one chunk of the chunked pass; `sorter` passes no flag, so the
   binary's own default applies -- 7-minute chunks in neurosuite-3 main, and Klusters' default preference.
   **Speed of the classic pass:** every array of KiloKlustaKwik is sized by `-MaxPossibleClusters` (500 by default)
   and cleared on each split it tries; the stage passes `--max-clusters + 3` (`--kk-max-possible`), which never
   binds because splits stop at `-MaxClusters`: the same labels on 16 pools and on the whole slice, 2.0-2.8 times
   faster per pool (30 % of the instructions were that clearing).  The slice still took 314 s, 286 of them one
   pool whose K=3 and K=4 starts collapse to one cluster and cycle (split, deleted, split) to `-MaxIter` 500 --
   which caps every sub-CEM of a split try as well, so the cost multiplies.  `--kk-max-iter 50`: that pool 4 s,
   the slice 58 s; not the same labels (4.8 % of the spikes differ) but the same quality (83.9 % of the spikes in
   a good cluster against 83.8 %, worst-channel *r* 1.37 / 1.92 against 1.38 / 2.04).  Off by default (the
   binary's 500, classic KlustaKwik's).
4. **The new clusters.**  The largest piece keeps the mixed cluster's id.  Pieces under `--min-piece` (25)
   spikes become one doubtful `small` cluster per mixed cluster.  Every other piece is checked by a
   **windowed waveform xcorr**: its median waveform (standard `.spk`) against every cluster's, the best
   cosine over ±`--xcorr-shift` (6; 4 before 0.87.6) samples under Klusters' Hamming correlation window
   (±`--xcorr-window-ms` 0.3 ms around the peak), DC removed per channel.  Non-circular since 0.87.6:
   the other template's window is cut at peak + shift from its own samples (`fiber_lib.wcos_*`), never
   wrapped round by `np.roll`, and the shift is cut so the window stays inside the record; with the
   window inside the record the score is the former one exactly.  The best match at or above
   `--xcorr-thr` (0.98) whose refractory CCG with the piece (±`--refrac-ms` 2) is not a veto:
   - the mixed cluster's kept part, or another new cluster of the round: the piece **joins** it;
   - an existing good cluster, reference or not: the piece is **folded into it** (`--fold`, the default) once every piece of the round has been
     checked -- the sort and the checks see the references and every other cluster as they went in, and
     only the fold adds to them.  `--no-fold`: the piece stays a cluster of its own, the match reported
     (doubtful `cut`); so does a match to a cluster that is not good;
   - none: it stays a cluster of its own.

   A messy target's (a group's) kept part is folded the same way.  Any other kept part is checked for the
   report only: a match is a possible same-cell pair, left to the merge step.
5. **Messy clusters are grouped** before each round: the pairs of messy clusters (not good) at a windowed
   xcorr of at least `--group-thr` (0.95; a messy cluster's best partner on the slice below: median 0.98,
   10th percentile 0.96), best first, join while both groups are under `--group-size` (300) spikes, and
   each group is reclustered as one cluster -- an ordinary cluster too small to recluster can join one.
   Round 1 looks at every cluster up to `--max-size` (or the ones named); each later round (`--rounds` 2)
   at what the round before touched -- its pieces, kept parts, crumbs, the clusters it folded into -- that
   is still messy; after the last round the messy ones are grouped once more and left so.  At the end every
   cluster the stage made and every group is in the doubtful list: `cut` when good, `small` under
   `--good-min-n` spikes, `dirty` otherwise.
6. **The pool is capped** at `--pool-max` (6,000) spikes: past it each reference's share is cut evenly
   below Klusters' cap; the mixed cluster always goes in whole.  Uncapped, one KiloKlustaKwik pass on a pool
   of ~16,000 spikes took 158 s and another more than 18 minutes.
7. **Collisions.**  The spikes still in a messy cluster after every round (`--collision-min-rounds`, default
   `--rounds`) are fitted, with a gain and a shift of up to 2 samples, to their own cluster's median and to
   its 5 nearest good clusters' (standard `.spk`), and ranked by the residual left at their center: the
   Hamming-weighted mean of residual^2 / channel noise over the peak +- `--xcorr-window-ms`.  Those at or above
   the `--collision-q` (0.99) quantile of the same score on 3,000 spikes of good clusters (each fitted to its
   own and 4 nearest) go to one **collision cluster** -- doubtful `collision`, so fiber-unmix explains it on
   the `.fil` against the good clusters -- and every candidate is ranked in
   `<base>.collisions.<method>.<g>.<out>.tsv` (rank, row, time, cluster, rounds, score, center, outer,
   best template, gain, shift, collision).  The own cluster's median is a candidate so that a real cell left
   messy is not taken for collisions whole.  On 0312 g8 (synthetic: a good spike plus another good cluster's
   at 0.3-1x): recall at the threshold 31 % at 0-4 samples (46 % for a partner >= 0.6x), 30 % at 5-8, 12 % at
   9-16; AUC 0.91 against clean spikes (center minus outer 0.83: a collision's tail reaches outside the
   window).  On the slice (stage X, `--kk-max-iter 50`): 16,848 candidates, threshold 2.36, 3,208 to the
   collision cluster; no source cluster had more than 80 % of its candidates flagged (median 16 %).  A
   second good template, fitted to what the best single one leaves (any template, +-16 samples), explains a
   median 23 % of it for the collision cluster, 14 % for the candidates below the threshold and 10 % for clean
   spikes (the floor of fitting noise); more than half in 7 %, 2 % and 0 %: enriched, but most partners are
   not among the good clusters.

Each mixed cluster is reclustered against the labels at the start of its round, so the runs are independent
(`--jobs`).  Writes `.clu` + `.clc` + `.clp` (`<in>_recluster`; `--no-emit-hierarchy`: the `.clu` only): a child per
(input child, recluster piece) -- the input's `.clc` when it has one, else its clusters -- so a folded or joined
piece is a child of its own under the cluster it went into, and a following fiber-xcorr-merge carries the
hierarchy.  Also `<base>.recluster.<method>.<g>.<out>.tsv` (a row per
piece and round: the references with their vote shares, the spikes pooled per reference, the reference the
piece sorted with, its xcorr match, score and CCG verdict, what was done) and the doubtful list (the
input's, carried, and the new clusters).

The xcorr threshold, on the slice below (standard `.spk`, clusters of ≥ 200 spikes): random halves of one
cluster score ≥ 0.98 in 96.8 % of clusters with the ±0.3 ms window (91.5 % without a window). The 39
pairs that a powered refractory CCG shows to be two cells score up to 0.992, and the CCG vetoes those that
pass. 1 % of all pairs of distinct clusters score above 0.9875.

**The sorter.**  `--sorter kk` (default) is Klusters' recluster: KiloKlustaKwik on the space's features.
`--sorter rkk` is fiber-session's fine splitter (`fiber_session._rkk_realign`): fiber-kit's CEM with a noise
cluster on the top `--rkk-dims` (6) PCs of the masked waveforms of the clu's space, each cluster realigned to
its own median and the pool re-clustered `--rkk-iters` (2) times, starting at `--max-clusters`; its reserve
is a piece of its own.  A mixed cluster's small pieces, together, are judged by the xcorr like any piece
once they reach `--min-piece` spikes.  The stage ends with a summary: time per round, the pieces and their
spikes by outcome, the spikes that changed cluster, and the good and messy clusters before and after.

On the 0312 group 8 slice (minutes 146-206, stage X, stderiv_C5; every cluster up to 5,000 spikes; 2
cores; KiloKlustaKwik_cpu), all defaults but the sorter and KiloKlustaKwik's mode.  Measures on the raw `.spk.standard`: *r*, the
worst channel's residual variance over noise (the stage's measure); the misfit, each spike's gain-fitted
residual to a median in noise units (`.fil` off-spike windows); for a set of spikes that changed cluster,
its misfit to the receiving cluster's median (built without them) over its misfit to its own median (1 =
as good as it gets), against a random cluster's as the negative control.

| | `--sorter kk` (classic, the default) | `--sorter kk --kk-chunk-min one` | `--sorter rkk` |
|---|---|---|---|
| time | 451 s (314 s with `--kk-max-possible`, now the default; 58 s with `--kk-max-iter 50`) | 18 s | 525 s |
| clusters of >= 50 spikes (input 231) | 165 | 147 | 193 |
| good clusters (input 106) | 105 | 86 | 121 |
| spikes in a good cluster (input 79.6 %) | 83.8 % | 81.1 % | 83.2 % |
| worst-channel *r*, median over the clusters (input 1.64) | 1.38 | 1.39 | 1.38 |
| spikes that changed cluster | 15.3 % | 12.0 % | 20.3 % |
| reclustered clusters that lost spikes / median share lost | 60 of 145 / 8.1 % | 35 of 145 / 0.9 % | 73 of 145 / 32 % |
| ... misfit improved (as many removed at random) | 46 (32) | 30 (22) | 60 (41) |
| sets moved into an existing cluster: spikes; fit ratio 25/50/75 % (random cluster) | 19,168; 1.03/1.07/1.15 (1.89) | 19,296; 1.02/1.07/1.22 (1.78) | 19,214; 1.02/1.05/1.11 (1.85) |
| sets moved into a new cluster: spikes; fit ratio 25/50/75 % | 6,825; 1.05/1.10/1.16 | 1,025; 1.14/1.23/1.69 (4 sets) | 15,356; 1.04/1.10/1.20 |
| groups of messy clusters (round 1 + 2) | 74 | 47 | 128 |
| ... their spikes ending in a good cluster | 29.2 % | 15.1 % | 30.1 % |
| existing clusters that received spikes, with ISIs < 2 ms | 3 -> 9 of 59 | 2 -> 8 of 50 | 4 -> 9 of 80 |
| references neither reclustered nor folded into, changed | 0 of 8 | 0 of 9 | 0 of 6 |

- The classic pass ends with the most spikes in good clusters and the lowest worst-channel *r*, at 25 times
  the one-chunk time (it sweeps 2..12 clusters per pool).  rkk splits harder (a reclustered cluster loses a
  median 32 % of its spikes, most of them joined back or folded); kk in one chunk merges most (231 -> 147).
- The folds fit: a median 1.05-1.07 times the floor against 1.8-1.9 for a random cluster.  The upper quartile
  in one chunk (1.22) and the new refractory violations (every run) show some joins of two cells: the
  refractory CCG abstained on every match on these 60 minutes, so nothing vetoed them.
- The thresholds (good, grouping, matching) are on the standard windows; before 0.87.0 shipped the stage read
  the clu space's windows for them by mistake, and the earlier numbers of this section were on those.

In `fiber-kit.yaml` (0.87.1) the plan ends with it and a second xcorr merge, both hierarchical.  Since
0.87.4 the main line has no clean, no first merge and no unmix: the recluster reads the polish output
(fc_unmix before), and the PCA branch follows the two steps:

```yaml
pipeline:
  # ... flag, flag-collisions, session, polish ...
  - {stage: fiber-recluster,   name: recluster, in: fc_polish, out: fc_rc}
  - {stage: fiber-xcorr-merge, name: merge-rc,  in: fc_rc,     out: fc_rc_xcm}
  # ... the PCA branch ...
```

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fiber_session` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--clusters` | `""` | recluster only these clusters (ids; default every cluster) |
| `--doubtful` | flag (off) | recluster only the clusters of the input stage's doubtful list |
| `--pairs` | `""` | mixed clusters and their references by hand: '5:3,7;9:2' (in place of --clusters and the chosen references) |
| `--keep-ids` | `""` | clusters never reclustered and never references |
| `--noise-id` | `1` | the noise cluster (default 1) |
| `--min-size` | `100` | a cluster under this many spikes is not reclustered (default 100) |
| `--good-min-n` | `50` | a GOOD cluster (a reference, a cluster a piece can be folded into) has at least this many spikes (default 50) ... |
| `--good-resid` | `1.5` | ... and a residual variance around its median waveform of at most this many times the noise on EVERY channel (default 1.5; standard .spk, the noise from the window's edge samples as Klusters' quality dot). On 0312 g8 stage X: 85 %% of the clusters not on the doubtful list pass, 23 %% of the doubtful ones |
| `--max-size` | `5000` | a cluster over this many spikes is not reclustered (left to the core and noise strips; default 5000); it can still be a reference |
| `--min-piece` | `25` | a piece under this many spikes is not checked: the small pieces of a mixed cluster become one doubtful `small` cluster (default 25) |
| `--refs` | `3` | references per mixed cluster (default 3) |
| `--ref-pick` | `random` | random (default): --refs drawn at random among the good clusters that overlap the mixed one (>= --ref-min-share of its nearest-cluster votes); nearest: the --refs with the most votes — choices: `random`, `nearest` |
| `--ref-min-share` | `0.05` | a cluster overlaps the mixed one when it gets at least this share of the mixed cluster's nearest-cluster votes (default 0.05) |
| `--ref-cap` | `0` | most spikes pooled per reference (default 0 = Klusters' rule: max(1000, 3 x the mixed cluster)) |
| `--pool-max` | `6000` | most spikes in a pool: past it each reference's share is cut evenly below Klusters' cap, the mixed cluster always whole (default 6000; 0 = Klusters' cap only). One KiloKlustaKwik pass on a pool of ~16,000 spikes took 158 s on 0312 g8, another over 18 minutes |
| `--ref-hold` | `0.5` | report a piece as 'sorted with' a reference when that reference's spikes are at least this share of its sorter cluster (default 0.5) |
| `--xcorr-thr` | `0.98` | windowed waveform xcorr at which a new cluster matches another (default 0.98) |
| `--xcorr-window-ms` | `0.3` | half-width of the Hamming correlation window around the peak sample, in ms (default 0.3) |
| `--xcorr-shift` | `6` | largest shift of the xcorr, in samples (default 6; 4 before 0.87.6). Non-circular: the other template's window is taken at peak + shift from its own samples, and the shift is cut so the window stays inside the record |
| `--refrac-ms` | `2.0` | refractory window of the CCG veto on a match (default 2.0 ms) |
| `--fold` / `--no-fold` | flag (on) | fold a new cluster that matches a good existing cluster (a reference or any other) into it, after the round's sort and checks (default on; --no-fold: it stays a cluster of its own, the match reported) |
| `--group-thr` | `0.95` | before each round, and once after the last, messy clusters (not good) whose windowed xcorr is at least this are folded together, best pair first, into groups of about --group-size spikes; a group is reclustered as one cluster (default 0.95; a messy cluster's best partner on 0312 g8 stage X: median 0.98, 10th percentile 0.96) |
| `--group-size` | `300` | a group of messy clusters stops growing at this many spikes (default 300; 0 = no grouping) |
| `--collision-q` | `0.99` | collisions: the spikes still in a messy cluster after --collision-min-rounds rounds are fitted to their cluster's 5 nearest good clusters and ranked by the residual left at their center (Hamming +- --xcorr-window-ms around the peak, in noise units); those at or above this quantile of the same score on spikes of good clusters go to one collision cluster (doubtful `collision`, for fiber-unmix to explain against the good clusters). Default 0.99 (about 1 %% of clean spikes would pass); 0 = off. All are ranked in <base>.collisions.<method>.<g>.<out>.tsv |
| `--collision-min-rounds` | `-1` | rounds a spike's cluster must have been reclustered in (default -1 = --rounds: all of them) |
| `--emit-hierarchy` / `--no-emit-hierarchy` | flag (on) | write the output as .clu + .clc + .clp (default on): a child per (input child, recluster piece) -- the input's .clc when it has one, else its clusters -- so a folded or joined piece is a child of its own under the cluster it went into; the next stage (fiber-xcorr-merge) carries it |
| `--rounds` | `2` | rounds: a new cluster that matches no cluster is reclustered again against references of its own, up to this many rounds in all (default 2) |
| `--sorter` | `kk` | the pool's sorter: kk (default: KlustaKwik on the space's features, as Klusters) or rkk (fiber-session's fine splitter: fiber-kit's CEM with a noise cluster on the top --rkk-dims PCs of the masked waveforms of the clu's space, each cluster realigned to its own median and the pool re-clustered --rkk-iters times; its reserve is a piece of its own) — choices: `kk`, `rkk` |
| `--rkk-dims` | `6` | rkk: PCs (default 6, fiber-session's) |
| `--rkk-iters` | `2` | rkk: realign-and-recluster passes (default 2) |
| `--kk` | `auto` | the KlustaKwik: auto (default: $FK_KK_BIN, else KiloKlustaKwik_cpu on the PATH, else python), python (fiber-kit's klustakwik.py), or a path |
| `--min-clusters` | `2` | KlustaKwik -MinClusters (default 2, as Klusters) |
| `--max-clusters` | `12` | KlustaKwik -MaxClusters (default 12, as Klusters) |
| `--kk-chunk-min` | `classic` | KiloKlustaKwik's mode: classic (default: -ChunkMinutes 0, the classic two-phase KlustaKwik pass), one (the pool as one chunk of the chunked pass, -ChunkMinutes 1000000), sorter (no flag: the binary's own default, 7-minute chunks in neurosuite-3 main, which is also Klusters' default preference), or minutes. On 0312 group 8 the 7-minute chunks cut the mixed clusters into pieces per chunk |
| `--kk-max-possible` | `-1` | KiloKlustaKwik -MaxPossibleClusters (default -1 = --max-clusters + 3; 0 = the binary's own, 500). Every array of the sorter is sized by it and cleared on each split it tries; its splits stop at -MaxClusters, so the cap never binds. On 16 pools of 0312 g8 the classic pass gave the same labels at 15 as at 500, 2.0-2.8 times faster |
| `--kk-max-iter` | `0` | KiloKlustaKwik -MaxIter (default 0 = the binary's, 500). It caps the main CEM and every sub-CEM of a split try, so a CEM that cycles (a start collapsing to one cluster, split and deleted again) costs up to 500 x 500 iterations: one pool of 0312 g8 took 278 s, 4 s at 50, the same labels (and on 16 other pools). A cap can change a CEM that needs the iterations |
| `--spk-method` | `""` | the space whose .fet / .pca / waveforms give the features (default the .clu's method) |
| `--seed` | `0` |  |
| `--jobs` | `0` | worker processes, one mixed cluster each (default 0 = one per core; 1 = in this process). The labels do not depend on it |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_recluster) |
### `fiber-cells`

The cells built from the children (0.192.0).  At the end of the plan the children are clean; which cluster they are under is the weaker
part: a second cell's children in a large cluster, one cell in several clusters.  This stage takes the clusters apart where their children
disagree and puts whole children together.  No child is cut and no spike leaves its child.

A child is compared as pieces, its median and band (`fiber_bands`) in each stretch of `--window-min` minutes, from the spikes that no
collision in the `.eap` holds, `--min-piece` or more.

1. **the cores**: the children of one shape.  Each piece is cut in two along what its spikes differ in most (their size left out); a child is a
   core when the halves lie no further apart than 95 of 100 children of one cell have them (`--core-split` times that), at least 40 % of its spikes
   are free of collisions and it does not fire inside its own refractory period;
2. **inside each cluster** (`--agree`): its cores are joined by average linkage, the nearest first, by the band distance of pieces of the same
   and the next stretch.  What stays apart is another cell and leaves; what fired at other hours, so that nothing compares, stays;
3. **the rest** (`--place`, `--place-ratio`): each other child is compared with what each cell looks like at that child's drift position and time, and goes
   to one that fits clearly better than the next;
4. **across the clusters** (`--join`): the cells and the children still left are joined the same way.  Pieces that no stretch holds together are compared where
   the shank stood within 3 um of the same place, the distance counted 1.4 times;
5. **the review** (`--review`): every child against every cell, itself left out.  One that lies under 0.7 of the distance to its own cell from another moves
   there, unless its spikes keep its cell's refractory period;
6. **small ones**: children too small to compare go with the largest compared child of their old cluster; clusters under `--min-cell` spikes go to the nearest cell within 2
   bands, else to one gathered cluster (`--gather`), their children as they were.

**The timing** counts pairs of spikes 0.8-2.5 ms apart against the number that two cells firing independently would have (from the pairs at 3-15 and
50-150 ms).  More than 20 % of it, and more than a tenth would give by chance (1 in 100): the two are never joined.  The spikes of children too small
to compare count with the child they follow (0.192.4).  So few that the true share is under 20 % at 99 in 100 (0 of 24 expected, 1 of 34): they fire in each other's bursts and keep one refractory period, and
the distance counts 0.6 times, because a burst's later spikes are smaller and out of the band.

**The size** (`--grow`, 0.193.0): the band those distances are counted in grows with the amplitude, by this share of it, for `--agree`, `--place`,
`--join` and the review: a cell's spikes differ in size by a share of their size.  Judged on g6 0312 `-e` by the close pairs alone, no sort
as a guide: of pairs of pyramidal pieces under a limit of 1.8 without it and under 1.62 with 0.15 (24,115 either way), the 990 that only the
second lets through have 2 ± 2 % of the close pairs of two separate cells, the 990 that only the first does 53 ± 15 %.

**The drift** (`--drift`, the tag of the sort `fiber-morpho-drift` measured it on).  Without a table the stage goes by time alone and joins nothing across
a silence.

Writes the stage `<out>` (default `<clu-stage>_cells`): `.clu/.clc/.clp`, the `.eap` with the cells' numbers, and `<base>.cells.<method>.<g>.<out>.tsv`, a row
per child: from, cell, split (above 1: two shapes), distance to its cell and to the next, close pairs found and expected, what to look at.  A cell keeps the
number of the cluster most of its spikes come from.

g6 0312 `-e`, the full session after `fiber-place-collided` (1.35 M spikes, 8,460 children; two cores, 5 min, 2.7 GB).  Refractory: close pairs inside
the pyramidal clusters over those of independent cells, summed (0 = every cluster one cell).  Guide: the 12 pyramidal units of ns2's sort with a clean
refractory period of their own (six others hold two cells by that measure).

| sort | clusters of 300+ | pyramidal | refractory | pieces per guide unit | F1 |
|---|---|---|---|---|---|
| `fiber-place-collided` | 150 | 100 | 0.20 | 2.08 | 0.817 |
| `fiber-cells` as `cluster-gates` runs it (`--grow 0.15 --agree 1.6 --join 1.8 --place 1.2`) | 72 | 54 | 0.22 | 1.58 | 0.864 |
| `fiber-cells` 0.192.0-0.192.3 | 59 | 48 | 0.45 | 1.58 | 0.831 |

What is still mixed was mixed in the input: clusters of small spikes.  One session.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from |
| `--clu-stage` (`--in`) | `fc_cluster_placed` | the sort: <base>.clu.<method>.<g>.<stage>, with its .clc |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_cells) |
| `--drift` | `""` | fiber-morpho-drift's table: a file, or the tag of the sort it was measured on; '' = by time alone [FK_CELLS_DRIFT; default ''] |
| `--drift-missing` | `skip` | no table: go by time alone, or stop [FK_CELLS_DRIFT_MISSING; default 'skip'] — choices: `skip`, `error` |
| `--window-min` | `20.0` | stretch in which children are compared, min [FK_CELLS_WINDOW_MIN; default 20.0] |
| `--min-piece` | `25` | fewest clean spikes of a child in a stretch to be compared there [FK_CELLS_MIN_PIECE; default 25] |
| `--core-split` | `1.0` | a child is a core when its two halves lie at most this many times as far apart as one cell's do [FK_CELLS_CORE_SPLIT; default 1.0] |
| `--agree` | `1.8` | cores of one cluster stay together up to this many bands apart [FK_CELLS_AGREE; default 1.8] |
| `--place` | `1.3` | another child goes to a cell it lies within this many bands of ... [FK_CELLS_PLACE; default 1.3] |
| `--place-ratio` | `0.75` | ... and at most this share of the distance to the next cell [FK_CELLS_PLACE_RATIO; default 0.75] |
| `--join` | `2.0` | cells of any cluster are joined up to this many bands apart [FK_CELLS_JOIN; default 2.0] |
| `--grow` | `0.0` | the band that --agree, --place and --join are counted in grows with the amplitude, by this share of it (fiber_bands; 0 = in noise alone) [FK_CELLS_GROW; default 0.0] |
| `--sizes` | `0.0` | above 0: channels that do not keep their proportions within this share count as distance too, the size of the whole free (fiber_bands.size_gap; 0.07 is one cell's; 0 = the band alone) [FK_CELLS_SIZES; default 0.0] |
| `--coburst` | `0.0` | above 0: children that burst alone but surely not with each other, under this share of what one cell gives, are never put together (0 = not asked) [FK_CELLS_COBURST; default 0.0] |
| `--review` | `1` | 1 = every child is asked again among the finished cells; 0 = not [FK_CELLS_REVIEW; default 1] |
| `--min-cell` | `100` | smallest cell, spikes; smaller ones go to the nearest cell [FK_CELLS_MIN_CELL; default 100] |
| `--gather` | `1` | 1 = small clusters near no cell become one cluster; 0 = they stay clusters [FK_CELLS_GATHER; default 1] |
| `--drift-um` | `4.0` | how far in drift position a cell's pieces still tell of a child, um [FK_CELLS_DRIFT_UM; default 4.0] |
| `--spkc` | `0` | 1 = write the stage's .spkc too (fiber-sift writes its own) [FK_CELLS_SPKC; default 0] |
| `--jobs` | `0` | threads (0 = every CPU) [FK_CELLS_JOBS; default 0] |
| `--seed` | `0` |  |
### `fiber-divide`

The look-alike units inside a parent taken apart, then the children moved to the parent they are linked to (0.195.0).  A parent isolates a small
part of the space: two cells that look alike in the whole session's features stand apart in features made from that parent alone, along the drift.

1. **two shapes**: the parent's spikes, their sizes free, less what the parent looks like at that time, are parted along the directions they differ in
   most, and towards each child that differs from it.  Each part gets its shape in moving windows of `--window-min`.  The shapes are made from one half of the
   spikes and tried on the other.  Distances count in the noise between samples and channels, taken from the spikes themselves;
2. **two units?**  All must hold: the spikes lie in two heaps, the count between them falling by `--dip` of the smaller one or more; the spikes of a burst
   keep to one heap (`--flips`: how often they change, over a coin); and the two take turns within the minute (0.6 of a coin at least), which one cell that drifts
   faster than the windows follow does not;
3. **by stretches** (`--stretch-min`, 0.197.0).  Two units may share only a part of the recording, and the one that fires alone the rest of the time then leads
   the search.  A parent that stays whole is asked again of overlapping stretches, half of one apart.  Many are asked, so more is asked of each: 20 burst pairs, two
   thirds of `--flips`, and, near the limit, two of three random halves of its spikes must agree.  The two must take turns while both are there, for long enough
   (60 changes of side expected).  Stretches that overlap and agree are put together; from there both shapes are carried along the drift, window by window, and the
   children of a window go to the nearer one;
   and **again** in each part, until nothing parts;
4. **the children**: a child goes with the side most of its spikes are on; a clean spike surely on another side goes to that side's child of the same minutes;
5. **the migration** (`--migrate`): all children are linked to all others along the drift (as in `fiber-cells`, with the drift table), and a child goes to the parent
   whose nearest five children lie within `--move-within` bands and `--move-ratio` of the distance to those of its own.  A child that keeps its parent's refractory
   period stays, and none goes where the timing refuses it;
6. **one cell in two parents** (`--carry-on`, 0.197.0).  Where two parents meet, in the same minutes and the next, the children of each lie within so many bands of the
   other's nearest three, and the children that link them, without the known collisions, keep one refractory period: they are put together.  `--join` takes the
   average over all children instead, and a cell that one parent leaves and another takes up has drifted elsewhere by then.

**Spikes with a second spike** (the `.eap`) shape nothing.  Where the `.spkc` of `--spkc-from` holds them less the second spike they are judged all the
same, that one fitted together with the two units.  Second spikes planted on clean ones of eight look-alike pairs, spikes given to the wrong unit: raw
16.5 %, taken off 2.5 %, its channels and samples weighted down 2.4 %, fitted together 1.7 %, no second spike 0.8 %.  Records that no longer lie on
their raw spikes (a realignment moved those) are not used, and the log says how many.

**The proportions** (`--sizes`): one cell's spikes grow and shrink on all channels together (7.5 % of their size), and what is left on a channel is
hardly more than the noise; two look-alikes differ by a quarter to a half on several channels while they lie within the band limit of a join.  Channels out of
proportion therefore count as distance between children.

Writes the stage `<out>` (default `<clu-stage>_divided`): `.clu/.clc/.clp`, the `.eap` with the parents' numbers, and `<base>.divide.<method>.<g>.<out>.tsv`, a row
per parent asked: dip, flips, turns, divided or not, into which sizes.  The larger part keeps the number.

g6 0312 `-e`, the full session (1.35 M spikes, two cores, 3-4 min, 3 GB).  None of 13 cells with a clean refractory period was divided.  Of 24 pairs of alike
ones put together 19 were found, 18 of them parted right.  The curator's two units in one cluster, which 2 close pairs of 22.6 had passed as one cell, came apart as he had
cut them (96 and 90 of 100 spikes).  Of children put under the most similar wrong parent 93 of 100 came back; by each parent's average 76.

| sort | clusters of 300+ | pyramidal | refractory | pieces per guide unit | F1 |
|---|---|---|---|---|---|
| `fiber-cells` (`--coburst 0.5`) | 76 | 59 | 0.22 | 1.17 | 0.854 |
| `fiber-divide` (0.195.0) | 85 | 67 | 0.22 | 1.08 | 0.864 |

**By stretches and carried on** (0.197.0; about 5 min for the stage on two cores).  The same session: parents 5, 36, 37, 611, 632, a part of 14 and more of 472 come
apart, after `fiber-sift` and `fiber-collide` 65 -> 72 pyramidal clusters of 300 or more, F1 0.865 -> 0.867, close pairs among the spikes in no known collision
0.082 -> 0.081 of chance.  Of two cells the curator named in one cluster, sharing an hour of six, 99 and 87 of 100 spikes come to their own; of two in another 86
and 81.  Two random seeds give the same parent to 98 of 100 spikes.  Three pairs of parents are one cell where they meet, 0.45-0.58 bands apart; of 204 pairs whose timing says
two cells the nearest lies at 0.87, and the parts of a divided parent at 0.83 or more.  Without the 60 changes of side a cell that drifted fast at the end was cut in two.
It does not help a parent that holds small shares of many cells: those make no second heap.  The limits were set on this one session.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from |
| `--clu-stage` (`--in`) | `fc_cluster_cells` | the sort: <base>.clu.<method>.<g>.<stage>, with its .clc |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_divided) |
| `--drift` | `""` | fiber-morpho-drift's table, for the links between children: a file, or the tag of the sort it was measured on; '' = by time alone [FK_DIVIDE_DRIFT; default ''] |
| `--drift-missing` | `skip` | no table: go by time alone, or stop [FK_DIVIDE_DRIFT_MISSING; default 'skip'] — choices: `skip`, `error` |
| `--spkc-from` | `""` | the stage whose .spkc holds the collided spikes less their second spike ('' = the input's) [FK_DIVIDE_SPKC; default ''] |
| `--window-min` | `70.0` | length of the moving window a unit's shape is made in, min [FK_DIVIDE_WINDOW_MIN; default 70.0] |
| `--stretch-min` | `90.0` | a parent that stays whole is asked again by overlapping stretches of this many minutes, for units that share a part of the recording only (0 = not) [FK_DIVIDE_STRETCH_MIN; default 90.0] |
| `--dip` | `0.3` | two units: the count falls by this share of the smaller heap between the two, or more [FK_DIVIDE_DIP; default 0.3] |
| `--flips` | `0.45` | two units: successive spikes of a burst lie on different sides at most this often, over what a coin gives [FK_DIVIDE_FLIPS; default 0.45] |
| `--min-unit` | `100` | smallest unit parted from a parent, clean spikes [FK_DIVIDE_MIN_UNIT; default 100] |
| `--migrate` | `1` | 1 = the children then move to the parent whose children they are linked to; 0 = not [FK_DIVIDE_MIGRATE; default 1] |
| `--move-ratio` | `0.6` | a child moves when the other parent's nearest children lie at this share of the distance to its own parent's, or less ... [FK_DIVIDE_MOVE_RATIO; default 0.6] |
| `--move-within` | `1.2` | ... and within this many bands [FK_DIVIDE_MOVE_WITHIN; default 1.2] |
| `--carry-on` | `0.65` | parents whose children lie within this many bands of the other's nearest where the two meet, and that keep one refractory period, are one cell: put together (0 = not) [FK_DIVIDE_CARRY_ON; default 0.65] |
| `--join` | `0.0` | above 0: parents are joined up to this many bands apart after that [FK_DIVIDE_JOIN; default 0.0] |
| `--grow` | `0.15` | the band grows with the amplitude, by this share of it (fiber_bands) [FK_DIVIDE_GROW; default 0.15] |
| `--sizes` | `0.07` | channels that do not keep their proportions within this share count as distance too (fiber_bands.size_gap; 0 = the band alone) [FK_DIVIDE_SIZES; default 0.07] |
| `--coburst` | `0.5` | children that burst alone but surely not with a parent, under this share of what one cell gives, never go to it (0 = not asked) [FK_DIVIDE_COBURST; default 0.5] |
| `--jobs` | `0` | threads (0 = every CPU) [FK_DIVIDE_JOBS; default 0] |
| `--seed` | `0` |  |
### `fiber-sift`

The noisy children of the units sorted spike by spike, and the children tidied (0.190.0).  A finished unit (`--min-unit` clean spikes)
holds clean children and noisy ones: the spikes its `.eap` says are collisions, children under `--min-child` spikes, and children
that lie, the size free, more than `--child-band` bands from the unit's other spikes near in time or are `--child-width` times as
wide (`fiber_bands`), and with `--child-split` those that hold two shapes: cut in two, their halves lie further apart than that many times
what one cell's do.  A clustering cannot sort these: they differ by what lies on them.  The clean children can.

In stretches of `--block-min` minutes (clean spikes from up to `--within-min` outside), each noisy spike is asked which cell it is, its
own unit or one of the `--rivals` units nearest to it there, within `--near-band` bands:

1. **the fit**: as each cell's shape (the median of its 300 spikes nearest in time and those of its three largest clean children there)
   alone, and with a second spike of any other unit at a lag up to `--lag`.  From a score of `--min-score` (as `fiber-collide`'s), its
   size `--b-min`..`--b-max`, the second spike is taken off;
2. **the neighbours**: the mean distance to the `--k` nearest clean spikes of each cell, in the principal components of those minutes;
3. **the history** (`--history`): when each cell fired last and next, and how often within 0.1, 1, 10, 120 and 600 s: one classifier for
   the group, learnt on clean spikes against their look-alikes.

2 and 3 are weighed by a logistic rule learnt on other clean spikes, half of them with a second spike added and taken off.  A spike goes to
another unit when that is at least `--sure` likely and none of that unit's clean spikes lies within 1 ms.  Nothing leaves the units and
no clean spike moves.  A cluster that is two units firing together is left to `fiber-collide`.

**The children** (`--children`): a unit's noisy spikes are one child per time stretch (`--stretch-min`) and kind -- alone, with a second
spike, unclear (no cell sure enough), misfit (left over above `--misfit` times the 99 % quantile of the cell's clean spikes) --, and the clean
children of a unit and stretch within `--join-children` bands of each other, at the real size (`--join-grow` as `fiber-cells --grow`), are joined.  Burst spikes are out of that band
and stay a child of their own, and so does a cell that drifted.

Writes the stage `<out>` (default `<clu-stage>_sifted`): `.clu/.clc/.clp`, its `.eap` made anew (a sifted spike names its unit and the second
spike; one that was named and not found again stays named), the `.spkc`, and `<base>.sift.<method>.<g>.<out>.tsv`.

Run it after `fiber-place-collided` and before `fiber-collide`, which takes the known collisions from its `.eap` and, from its table, leaves
the unclear and misfit spikes out of the units' shapes (it still fits them).  A table that no longer matches the sort is not used.

g6 0312 `-e`, one hour of the `cluster-gates` sort (245,169 spikes, 56 units; 97 s with the `.spkc`): 70,848 noisy spikes, 763 of them to
another unit; 2,150 children became 576.  With another unit's median added to 2,214 clean spikes at up to 14 samples, half of them handed
to the unit's nearest look-alike:

| look-alike 1.5 bands away or more | put right | unclear | right one kept | sure and right |
|---|---|---|---|---|
| the stage | 49 % | 41 % | 99.8 % | 97 % |
| shape alone (`--history 0`) | 43 % | 50 % | 100 % | 99 % |
| the second spike left in | 33 % | 60 % | 99.8 % | 94 % |

Of all look-alikes, many of them pieces of one cell in that sort, 35 % are put right and 56 % stay unclear.  One hour of one session.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from |
| `--clu-stage` (`--in`) | `fc_cluster_placed` | the sort: <base>.clu.<method>.<g>.<stage> |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_sifted) |
| `--min-unit` | `100` | smallest cluster that is a unit, clean spikes [FK_SIFT_MIN_UNIT; default 100] |
| `--min-child` | `30` | a child under this many clean spikes is noisy [FK_SIFT_MIN_CHILD; default 30] |
| `--child-band` | `1.5` | a child is noisy when its median, the size free, lies more than this many bands from its unit's other spikes near in time [FK_SIFT_CHILD_BAND; default 1.5] |
| `--child-width` | `1.3` | ... or when its own band is this many times as wide as theirs [FK_SIFT_CHILD_WIDTH; default 1.3] |
| `--child-split` | `0.0` | ... or when it holds two shapes: cut in two, its halves lie further apart than this x what 95 of 100 children of one cell stay under (0 = not asked) [FK_SIFT_CHILD_SPLIT; default 0.0] |
| `--block-min` | `20.0` | stretch sifted at once, min |
| `--within-min` | `15.0` | clean spikes from up to this far outside the stretch, min |
| `--rivals` | `3` | look-alike units asked beside a spike's own (0 = none: no spike changes its unit) [FK_SIFT_RIVALS; default 3] |
| `--near-band` | `4.0` | how far apart in bands two units still are look-alikes [FK_SIFT_NEAR_BAND; default 4.0] |
| `--lag` | `20` | largest lag of a second spike, samples (four fifths of it must lie inside the window) |
| `--min-score` | `0.4` | a second spike is taken off from this score (fiber-collide's) [FK_SIFT_MIN_SCORE; default 0.4] |
| `--b-min` | `0.6` | smallest size of a second spike (1 = a whole one) |
| `--b-max` | `1.5` | largest |
| `--k` | `10` | clean neighbours per cell |
| `--history` | `1` | 1 = the cells' firing history too, 0 = the shape alone [FK_SIFT_HISTORY; default 1] |
| `--sure` | `0.95` | likelihood from which a spike is a cell's [FK_SIFT_SURE; default 0.95] |
| `--misfit` | `1.5` | left over above this x the clean spikes' 99 %% quantile: fits no cell |
| `--children` | `1` | 1 = tidy the children, 0 = the moved spikes as new children, the others as they were [FK_SIFT_CHILDREN; default 1] |
| `--join-children` | `1.0` | clean children of a unit and stretch within this many bands are joined (0 = none) [FK_SIFT_JOIN_CHILDREN; default 1.0] |
| `--join-grow` | `0.0` | --join-children: the band grows with the amplitude, by this share of it (fiber_bands; 0 = in noise alone) [FK_SIFT_JOIN_GROW; default 0.0] |
| `--stretch-min` | `90.0` | time stretch of a child, min [FK_SIFT_STRETCH_MIN; default 90.0] |
| `--spkc` | `1` | 1 = write the stage's .spkc (fiber-spkc) [FK_SIFT_SPKC; default 1] |
| `--seed` | `0` |  |
### `fiber-collide`

The second spikes inside the units, down to a lag of 0 (0.136.0; the fit of 0.187.0).  Two spikes within a few samples are
one detection, so the second spike is only part of the first one's waveform.  `fiber-unmix` explains the noise cluster's
detections, [`fiber-place-collided`](#fiber-place-collided) the spikes `fiber-cluster` set aside (a second spike 5 samples or
more away); `fiber-collide` fits every spike of every unit (a cluster with `--min-unit` spikes, not in `--skip`), in raw
windows and noise SD:

1. as its unit alone.  The unit is the median of its `--local-n` spikes nearest in time (`--bucket-s`; nearest in the probe's
   position with a drift table, `--drift auto`) and the medians of its children (`.clc`) that fire within `--within-min`
   minutes, up to `--max-children` of `--min-child` spikes or more.  The shape that leaves least is taken, with one shift (steps
   of half a sample) and one size near 1;
2. as its unit plus the local median of another unit that fires then (20 spikes within `--within-min` minutes) at a lag of up to
   `--lag` samples, its size near 1 too.  The score is
   ln(left by one / left by both) x the second spike's size (at most 1): a clean spike asks for about a quarter of a second spike;
3. with `--any-cell`, as its unit plus a spike of any cell: one time, on each channel a shape the units' medians show, at any
   size.  It finds a partner the sort does not have;
4. with `--mislabeled`, as each other unit alone.

**The limit** is one for the group: the `--null-q` quantile of the scores of a unit's residuals played backwards (their noise and
power stay, no real spike in them lines up with a template), the median over the units, and at least `--min-score`.  A limit per
unit would hide the collisions of a cluster that holds many.  A known partner that leaves e^`--unnamed-gap` times more than any
cell would is not named; that spike, and one where only step 3 passes, is **unnamed** (partner -1 in the table; the `.eap` cannot
hold it).

**Two cells in one cluster.**  A cluster that has no cell of its own, only two others firing together, is named in the log and the
table and is nobody's partner.  Two ways to tell:

* its median is two other units' medians added (at most 3 % of its energy left, three times less than one unit leaves), it has
  fewer spikes than either and is as refractory with both as one cell;
* or, where other spikes blur that median (0.196.0), its clean spikes show it.  First the timing: a larger unit is *silent* around
  them, with at most 0.35 of the spikes 1-2 ms away that chance gives (10 or more expected), because it fires in them.  Then the shapes: children with
  half or more of the clean spikes are that unit plus one other, both at 0.7 of their size or more, with at most 5 % left and 2.5 times less than any one unit
  leaves.  The other may differ from child to child.  The timing alone is not enough, since two pieces of one cell are silent around
  each other too; nor are the shapes, since two of eighty units can be found that imitate a third to 2-3 %.

Its spikes go to the larger of the two units with the smaller one as their partner (`--move-two-cells`, 0.188.0), each at the lag its
own fit gives: the larger spike has the most influence on the alignment.  Of several pairs a spike takes the one that leaves least.  A
spike goes when the two units leave at most 1.1 times what the cluster's own shapes leave of it, no more than all but 1 in 100 of
the larger unit's own spikes leave, and both sizes are within `--b-min` and `--b-max`; with no second spike but the larger unit alone fitting as well, it goes
without a partner.  Then the timing has the last word: moved spikes with the same unit and partner go back when one of the two has
more than half of the spikes 1-2 ms away that chance gives (10 or more expected).

Any other spike of the cluster is no cell's.  It goes to the reserved cluster 16777215 (R99 in Klusters), with the collided spikes that
no unit took, and names nothing in the `.eap`.  The cluster's collisions from the `.eap` go the same way; a third unit
they name is taken off first and stays named.  A row of another unit that named the cluster as its partner names its two units, each
where it is in the cluster's spikes, or only the silent one when no pair has most of the cluster.  In the `.clc`/`.clp` a child that goes whole keeps its id under the new unit; the moved spikes of
a split child are a new child.

**Collided spikes without a unit** (`--give-back`, 0.198.0).  The reserved cluster, as `fiber-place-collided` left it and with what the
two-unit clusters above leave, is asked once more, now against the finished units.  No unit is given here, so any may be the first: each spike is
fitted as every unit alone, and as two units added.

* **Two units** when they leave e^0.4 times less than any one alone, and e^0.1 times less than two of which the second has its channels in reverse
  order, which no cell looks like.  The second test takes off what two shapes gain by their freedom alone.  The spike goes to the larger with the smaller as its partner;
* else **one unit** when it leaves e^0.1 times less than any other, at 0.75 to 1.5 of its size.

Either leaves at most 1.3 times what all but 1 in 100 of that unit's own spikes do.  The pairs are of many kinds, a few spikes each, so the timing is asked of all the
spikes that name a unit as the larger, or alone, and of all that name it as the smaller: where the unit is not silent around them they stay.  What
fits nothing stays in the reserved cluster and names nothing.  No other spike changes its cluster.

g6 0312 `-e`: 23,875 spikes were without a unit.  3,137 are two units', 2,368 one unit's, 18,370 stay.  Around the 5,505 given back their unit
has 12 spikes 1-2 ms away for 211 expected.

g6 0312 `-e`, 6 h, 76 units: three clusters are named by their children, with 83, 95 and 100 % of the clean spikes in such children;
three others that a larger unit is silent around have 0 %.  8,577 of their 12,409 spikes move, 3,832 are left over.  Around the pairs
the two interneurons have 73 spikes 1-2 ms away for 611 expected.  The small partners fire too seldom for that test: their names rest on the shape.

On the hour below: 3,469 of the 3,874 spikes of clusters 8, 14, 792 and 927 went to clusters 2 and 6, 2,742 of them with a partner;
with the smaller unit's channels reversed 1,218 (419 with a partner) would have gone, with cluster 4 as the larger unit 391.  Of the 3,157 whose partners the `.spkc` takes off, what is left about the new unit falls from 1.6-1.7 to 0.9-1.0 noise
variances (its own spikes: 0.6); 1-2 ms from the new unit's other spikes there are 19 pairs for 288 expected.  35 as the partner
of 6 is then named 20 times as often as independent firing gives (2,402 for 118): open.

Collisions the input stage's `.eap` already names stay as they are, are not fitted again and are in no template.  So the stage
runs after `fiber-place-collided`, and its `.eap` holds both.

Writes the stage `<out>` (default `<clu-stage>_coll`): the `.clu`, `.clc` and `.clp` (the sort with the moved spikes); the `.eap` made anew (each row its
unit's class at its shift, a collision also the partner's class at its lag; `.tcl` shared); the `.spkc` of each space
(`fiber-spkc`: the partner subtracted); `<base>.collide.<method>.<g>.<out>.tsv`, the second spikes (`fiber_collide.read_table`)
with, per pair, found vs the count independent firing gives within the lag; and `<base>.mislabeled.<method>.<g>.<out>.tsv`, the
spikes another unit fits e^`--mislabeled` times better.  A pair far above independent firing is locking or a small partner that
stands for others: `--cap N` keeps at most N times that many (highest scores), which would also cut a pair that does lock.  The
partners' hidden spikes are not rows.

g6 0312 `-e`, one hour of the `cluster-gates` sort (245,169 spikes, 45 units; 63 s with the `.spkc`), collisions made by adding
another unit's median to real spikes of 39 units at lags of 0 to 8 samples:

| | found, pyramidal units | lag up to 4 | right partner | clean spikes flagged (median unit) |
|---|---|---|---|---|
| 0.186 | 40 % | 28 % | 55 % | 0.4 % |
| 0.187 | 79 % | 75 % | 76 % | 1.3 % |

The fit of 0.186 with its limit loosened (`--null-q 0.98 --min-gain 0`) found 45 %.  Without the children (`--max-children 0`)
the new one finds about one point less.  A partner taken out of the sort is still found, but
mostly under a look-alike's name.  The four clusters known to be two cells (8, 14, 792, 927) are the ones named.  One hour of one
session.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from |
| `--clu-stage` (`--in`) | — | the sort: <base>.clu.<method>.<g>.<stage> |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_coll) |
| `--drift` | `auto` | auto = <base>.morpho-drift.<method>.<g>.<clu-stage>.tsv when it is there; a path; none |
| `--lag` | `10` | largest lag of a partner, samples [FK_COLLIDE_LAG; default 10] |
| `--own-shift` | `2` | largest shift of the row's own unit |
| `--b-min` | `0.6` | smallest partner size (1 = a whole spike) |
| `--b-max` | `1.5` | largest partner size |
| `--null-q` | `0.995` | the group's limit: this quantile of the scores of a unit's residuals played backwards, the median over the units [FK_COLLIDE_NULL_Q; default 0.995] |
| `--min-score` | `0.4` | ... and at least this score [FK_COLLIDE_MIN_SCORE; default 0.4] |
| `--min-unit` | `200` | smallest cluster that is a unit [FK_COLLIDE_MIN_UNIT; default 200] |
| `--local-n` | `300` | spikes per local median of a unit |
| `--max-children` | `5` | children of a unit used as its shapes beside its local median, the largest there (0 = the median alone) [FK_COLLIDE_MAX_CHILDREN; default 5] |
| `--min-child` | `30` | fewest spikes of such a child near the time |
| `--child-n` | `100` | spikes per child's median, the nearest in time |
| `--within-min` | `10.0` | how near a child's spikes, minutes each side |
| `--bucket-s` | `300.0` | time block of the shapes, s |
| `--any-cell` | `1` | 1 = also look for a second spike of a cell the sort does not have (partner -1 in the table; not in the .eap) [FK_COLLIDE_ANY_CELL; default 1] |
| `--unnamed-gap` | `0.3` | a known partner that leaves e^this times more than any cell would is not named |
| `--mislabeled` | `0.4` | list the spikes another unit fits e^this times better (0 = off) [FK_COLLIDE_MISLABELED; default 0.4] |
| `--move-two-cells` | `1` | 1 = the spikes of a cluster that is two units firing together go to the larger of the two, the smaller one their partner, and what no such pair explains to the reserved cluster of the collided spikes without a unit; 0 = they stay (the cluster is only named) [FK_COLLIDE_MOVE_TWO_CELLS; default 1] |
| `--give-back` | `1` | 1 = the collided spikes without a unit (the reserved cluster) go to a unit where two units, or one, explain them; 0 = they stay [FK_COLLIDE_GIVE_BACK; default 1] |
| `--skip` | `0,1` | clusters that are neither units nor partners (noise) |
| `--cap` | `0.0` | keep at most this many times the collisions independent firing gives a pair (highest scores first); 0 = no cap (a pair that locks would be cut) |
| `--spkc` | `1` | 1 = write the stage's .spkc (fiber-spkc) [FK_COLLIDE_SPKC; default 1] |
| `--seed` | `0` |  |
### `fiber-autosort`

Small fragments of a sort grouped by their median waveforms (0.137.0): the curator's loop on low-amplitude
units, automated.  Each cluster of `--min-n` spikes or more (not in `--skip`, its median trough not deeper
than `--max-depth` when that is set) is realigned to its own median -- shifts up to `--max-shift` in
`--shift-step` steps, the Fourier shift of the mirror-padded window, an amplitude scale in
`--amp-lo`..`--amp-hi` -- on `--half-win` samples each side of the trough, and its spikes beyond median +
`--prune-k` MAD of the residual are left out of its median (no spike is dropped).  Then the two clusters
whose medians agree best are merged, the group realigned and pruned again, and so on, while their
relative difference -- the residual energy of one median fitted by the other at the best shift and scale,
over its own energy, the larger of the two ways -- is under `--thr` and their trough ratio over
`--min-ratio`; with `--amp-span` above 0 the troughs of all the clusters of a group must also lie within that factor,
as several steps that each pass `--min-ratio` can chain.  With `--spread` above 0 the two groups' spikes together may
not be wider (interquartile range) than that many times either one's own, compared within `--spread-min` minutes, as the
drift widens a cell over longer stretches; groups that never fire in one stretch pass.
The samples compared are `--spread-before` (6) before the peak to `--spread-after` (8) after it.  The comparison is on the `--top-ch` deepest channels of the larger median, or on
`--channels`.  The other channels can veto: when the two medians differ there by more than `--veto-k`
standard errors of a median difference and by more than `--veto-frac` of the larger trough, they are two
cells alike only where the spike is largest.  A measure scaled by the noise of a median is not used: it
stops merging as a group grows.

**The spike times veto** (0.164.0): two groups whose spikes fall within `--refrac-ms` of each other more than
`--refrac-thr` times as often as their rates predict are two cells, however alike their medians.  The whole
groups are judged, at the moment they would merge, and only where `--refrac-min-exp` pairs or more are expected;
a refused pair is tried again once one of the two has grown.  `--refrac-ms 0` turns it off.  On g6 0312 `-e`
(1.35 M spikes, 5.9 h, drifting; the curator's original sort without its three large interneurons) the stage
took the ARI from 0.634 to 0.465 without the veto, and to 0.638 with it (59 merges, 18 refused).  It needs the
`.res` and the sampling rate; the Klusters plugin warns and goes on without.

Writes the stage `<out>` (default `<clu-stage>_autosort`): the `.clu` with each group under the smallest
id of its members; the `.clc` of the sort kept (whole clusters merge, so its children stay nested) or,
with no hierarchy, one child per original cluster; the `.clp`; and `<base>.autosort.<method>.<g>.<out>.tsv`
(the groups, the merges in order with their difference and trough ratio, and the merges the refractory period
refused, with its ratio).

**Drift** (0.140.0): `--drift <tag>` (or a path) reads the `fiber-morpho-drift` table of the sort at `<tag>`
(`FK_AUTOSORT_DRIFT`), and every spike is brought back to the cells' average place first -- each site is
scaled by what the cell's one fixed place predicts for the shank's shift (the `.morpho-moves` file beside the
table, `--drift-by places`, 0.179.0; `sites` = the value d um further along the shank, interpolated between the
sites, as before) -- so fragments of one cell from different times compare as one.  A table of an earlier version
has no such file: run `fiber-morpho-drift` again.  A missing table stops the stage unless `--drift-missing skip`.
On g7 0316, interpolated: 226 merges instead of 212, ARI against the old curation 0.855 vs 0.847; the drift's sign
flipped, 0.758.  The `cluster-morpho` profile measures the drift on its joined sort, fc_cluster_lowmix_overlap
(0.161.0; on fc_cluster before, when that sort was not in time chunks), and passes it here.

**Two energy levels in one cluster** (0.180.0): `--levels 0.1` takes such a cluster apart before the merges.  Its
spikes less their median waveform are projected on their 3 largest components, two gaussians are fitted, and the
cluster is cut at the bottom of the valley between them when the valley is at least that deep; the parts are tried
again, 3 deep.  Only clusters brought back to one place (`--drift`, `--drift-by places`) are tried: as recorded, a cell
that drifts looks like two (g6 0312 -e: its largest unit was cut in two).  The parts go through the merges like any
other cluster.  The report lists them as `split`.

**The spread in both spaces** (0.180.0): `--spread-raw` asks the limit of `--spread` in the raw windows too, and a merge
must pass both; `--spread-aligned 1` realigns every spike to its own group's median first.  On 284 pairs of clean
clusters (g6 0312 -e), at limits that refuse a tenth of the right pairs, the method's windows refuse 50 % of the wrong
ones, the raw ones 70 %, both aligned 75 %.  F1 against the ns2 sort, 3 seeds: 0.609 with the split and both limits
(1.4, 1.5), 0.597 before; the split alone 0.603, the limits alone 0.586 (one seed each).

**One median for both** (0.182.0): `--residual 0.4` refuses a merge when a shared median waveform would fit the two
groups' spikes worse than each group's own median does -- on any channel of the raw windows, by more than that many
noise variances.  The medians are taken on half the spikes and judged on the other half, so two medians are not better
just for being two.  Asked within `--spread-min` minutes, as the drift moves the median; it needs no reference sort.
On in the `cluster-morpho` profile, in place of the interquartile limits.

g6 0312 -e, 43,787 spikes without the three large interneurons, the same ones in every sort, each against the median of
its own cluster in the same 10 minutes (that spike left out), mean over 8 channels in noise variances (1 = the noise
alone): 1.937 at 89 clusters of 100 spikes or more with 0.4, 1.950 at 77 with 0.75, 1.957 at 75 with the interquartile
limits (paired differences beyond their 95 % intervals); the ns2 sort 2.087 at 35.

**As a plan step** (0.139.0): `{stage: fiber-autosort, name: autosort, in: fc_cluster_lowmix, out:
fc_cluster_lowmix_autosort}` -- the last step of the `cluster` profile.  `FK_AUTOSORT_<FLAG>` (THR, MIN_RATIO,
VETO_K, VETO_FRAC, REFRAC_MS, REFRAC_THR, REFRAC_MIN_EXP, MAX_DEPTH, TOP_CH, CHANNELS, MIN_N, HALF_WIN, MAX_SHIFT, PRUNE_K, MAX_SPIKES, SKIP, JOBS, SEED)
sets a flag's default from the environment or `$FK_CONFIG`.

**In Klusters**: `fk install klusters-plugin` also installs `fiber-autosort.yaml`.  Select the small
clusters (and the clusters they may belong to) and run *Plugins > fiber-autosort*: the groups replace the
selection (one undo step) and the selected clusters come back as their children (the `.clc` written
beside `%final`).

On g7 0316 `-e` (a lowmix sort; the 168 clusters of 10 spikes or more in the amplitude range of four units
the curator then built by hand from 20 of them): the curator's pairs come out at precision 1.00 and
recall 0.49 at `--thr` 0.12 (0.66 at 0.16, 0.79 at 0.20), joining 11 (27, 53) other clusters the curator
had kept apart or not reached; without the veto, precision 0.62 and recall 0.34 at 0.12.

Speed (0.138.0): 14 s for 421 clusters on one core (65 s in 0.137.0, the same groups).  `--jobs` spreads the
first realignment of every cluster over processes (the merges stay sequential); `--gpu` realigns on CuPy.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from |
| `--clu-stage` (`--in`) | `""` | the sort: <base>.clu.<method>.<g>.<stage> ('' = no stage tag) |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_autosort) |
| `--final-clu` | — | Klusters plugin mode (klusters/fiber-autosort.yaml): the input is the sub-session's seed .clu; the groups are written to PATH (one id per group, from 2) with a .clc beside it whose children are the selected clusters |
| `--min-n` | `10` | smallest cluster that is compared [FK_AUTOSORT_MIN_N; default 10] |
| `--max-depth` | `0.0` | clusters whose median trough is deeper than this (ADC units) are left as they are; 0 = all [FK_AUTOSORT_MAX_DEPTH; default 0.0] |
| `--channels` | `""` | channels compared, 1-based within the group ('1,2,3'); '' = the --top-ch deepest of the larger median [FK_AUTOSORT_CHANNELS; default ''] |
| `--top-ch` | `3` | channels compared when --channels is not given [FK_AUTOSORT_TOP_CH; default 3] |
| `--half-win` | `8` | samples each side of the trough compared [FK_AUTOSORT_HALF_WIN; default 8] |
| `--max-shift` | `2.0` | largest realignment shift, samples [FK_AUTOSORT_MAX_SHIFT; default 2.0] |
| `--shift-step` | `0.25` | shift step, samples |
| `--amp-lo` | `0.8` | smallest amplitude scale of a fit |
| `--amp-hi` | `1.25` | largest amplitude scale of a fit |
| `--prune-k` | `3.0` | spikes beyond median + k x 1.4826 MAD of the realignment residual are left out of the median (0 = none) [FK_AUTOSORT_PRUNE_K; default 3.0] |
| `--thr` | `0.12` | largest relative difference of two medians that merge [FK_AUTOSORT_THR; default 0.12] |
| `--min-ratio` | `0.75` | smallest trough ratio of two medians that merge [FK_AUTOSORT_MIN_RATIO; default 0.75] |
| `--amp-span` | `0.0` | largest over smallest trough among all the clusters of a group (0 = no limit) [FK_AUTOSORT_AMP_SPAN; default 0.0] |
| `--spread` | `0.0` | largest interquartile range of two groups' spikes together over the larger of their own, within --spread-min minutes (0 = no limit) [FK_AUTOSORT_SPREAD; default 0.0] |
| `--residual` | `0.0` | the most one median waveform may fit the spikes of two groups worse than each group's own does, on any channel of the raw windows, in noise variances, within --spread-min minutes (0 = no limit) [FK_AUTOSORT_RESIDUAL; default 0.0] |
| `--baseline` | `3` | samples at a window's start whose mean is subtracted before spikes are compared, in the realignment, --spread and --residual (0 = none: for windows cut from the filtered signal, where that mean is noise put on every sample) [FK_AUTOSORT_BASELINE; default 3] |
| `--spread-raw` | `0.0` | the same limit as --spread on the raw (standard) windows; a merge must pass both (0 = off). The raw windows tell neighbouring cells apart that the spatial derivative makes alike [FK_AUTOSORT_SPREAD_RAW; default 0.0] |
| `--spread-aligned` | `0` | --spread, --spread-raw: 1 = every spike realigned to its own group's median first (sub-sample) [FK_AUTOSORT_SPREAD_ALIGNED; default 0] |
| `--spread-min` | `20.0` | --spread: minutes of a stretch; drift widens a cell over longer ones [FK_AUTOSORT_SPREAD_MIN; default 20.0] |
| `--spread-before` | `6` | --spread: samples compared before the peak [FK_AUTOSORT_SPREAD_BEFORE; default 6] |
| `--spread-after` | `8` | --spread: samples compared after the peak [FK_AUTOSORT_SPREAD_AFTER; default 8] |
| `--veto-k` | `4.0` | a channel outside the comparison vetoes a merge above this many standard errors (0 = no veto) [FK_AUTOSORT_VETO_K; default 4.0] |
| `--veto-frac` | `0.25` | ... and above this fraction of the larger trough [FK_AUTOSORT_VETO_FRAC; default 0.25] |
| `--refrac-ms` | `2.0` | refractory veto: period, ms, on the .res of the sort (0 = no veto) [FK_AUTOSORT_REFRAC_MS; default 2.0] |
| `--refrac-thr` | `0.3` | refractory veto: largest observed/expected ratio of the two groups' pairs in it [FK_AUTOSORT_REFRAC_THR; default 0.3] |
| `--refrac-min-exp` | `5.0` | refractory veto: fewest expected pairs to judge [FK_AUTOSORT_REFRAC_MIN_EXP; default 5.0] |
| `--max-spikes` | `3000` | spikes per cluster or group its median is taken on [FK_AUTOSORT_MAX_SPIKES; default 3000] |
| `--skip` | `0,1` | clusters left as they are (noise) [FK_AUTOSORT_SKIP; default '0,1'] |
| `--seed` | `0` | None [FK_AUTOSORT_SEED; default 0] |
| `--jobs` (`-j`) | `1` | processes for the first pass, one realignment per cluster (0 = one per core). The merges that follow are sequential; the result does not depend on it [FK_AUTOSORT_JOBS; default 1] |
| `--drift` | `""` | correct every spike for the shank's drift first: a fiber-morpho drift table (a path), or the tag of the sort it was measured on (<base>.morpho-drift.<method>.<g>.<tag>.tsv); '' = none [FK_AUTOSORT_DRIFT; default ''] |
| `--drift-by` | `places` | --drift: places = each site's amplitude scaled by what the cell's fixed place predicts for the shift (the morpho-moves file beside the table; no site is mixed with another); sites = interpolated between the sites along the shank [FK_AUTOSORT_DRIFT_BY; default 'places'] — choices: `places`, `sites` |
| `--levels` | `0.0` | before the merges, split a cluster that holds two cells (two energy levels, mostly): two gaussians on the 3 components of its spikes less its median, cut when the valley between them is at least this deep (0..1; 0 = off). Only with --drift and --drift-by places [FK_AUTOSORT_LEVELS; default 0.0] |
| `--levels-min` | `300` | --levels: smallest cluster tried [FK_AUTOSORT_LEVELS_MIN; default 300] |
| `--drift-missing` | `error` | a --drift table that is not there stops the stage, or the stage runs without it [FK_AUTOSORT_DRIFT_MISSING; default 'error'] — choices: `error`, `skip` |
| `--gpu` | flag (off) | realign on the GPU (CuPy, the [gpu] extra; FIBER_KIT_GPU as for the other stages); the CPU without a device |
### `fiber-place-collided`

The collided spikes [`fiber-cluster --collided 1`](#fiber-cluster) set aside in the reserved cluster 16777215,
given to their units (0.177.0).  It runs when the units are final, after the merges.

Each spike is fitted, in the raw windows, as two units: one at the peak (the `--own-top` closest about the peak are
tried, shifted by up to `--own-shift`) and one at a lag of 4 samples or more, or none.  The pair that leaves the
least over the window is the spike's.  Templates are local: the median of a unit's `--local-n` spikes nearest in
time, for the units with at least `--min-local` spikes within `--within-min` minutes.

The spike goes to the unit at its peak when, the partner taken off, it fits that unit there as well as the unit's own
spikes do: its rest is at most their `--accept-q` quantile.  The others stay in the reserved cluster.

Writes the `.clu`, the `.clc`/`.clp` (a unit's placed spikes are one new child of it, so they can be looked at and
taken out together) and `.place_collided.<method>.<g>.<out>.tsv`.

The pairs are also the stage's collision record (0.186.0), in the two files Klusters reads (`--eap 1`, `--spkc 1`):

- `<base>.eap.<g>.<out>`, made anew at every run.  A spike of a unit (a cluster of `--min-unit` spikes or more) names
  that unit's class at offset 0.  A placed spike names its unit's class at the shift it was fitted with and, when the
  fit has a partner, the partner's class at its lag.  A spike that stays in the reserved cluster names none, nor does
  one of a smaller cluster or of the noise.  The classes are the group's `.tcl`, shared by its stages.  The table is
  one int8 per spike and class, the classes in steps of 128.
- `<base>.spkc.<space>.<g>.<out>`, for the raw records and for the method's own when they are there: the placed
  spikes with the partner taken off.  The subtraction is [`fiber-spkc`](#fiber-spkc)'s, the one Klusters makes from
  the same `.eap`: the partner is fitted anew within 4 samples of the stored lag, to a fraction of a sample and with
  its size free, together with the unit's own template (the mean of its 300 spikes nearest in time that name no
  partner).  It is taken off when its size is 0.3 to 2.5 of its template's and it removes 5 % of the rest or more;
  a spike whose partner fails that is left as recorded.  The `.spk` is not changed.

A sort without collided spikes is copied and gets no collision record; one an earlier run left under the tag is made
anew, so that it never names the classes of an older sort.  With `--eap 0` nothing of the record is written or
replaced, and with `--spkc 0` no `.spkc`: files an earlier run left under the tag then stay as they are.

On g6 0312 `-e` (the whole group: 352 min, 1,354,419 spikes of 48 samples, 149 units; two cores), of 374,682 collided
spikes 355,294 are placed, 347,078 with a partner.  The `.eap` has 256 classes (347 MB).  The `.spkc` holds 332,470 of
the 347,078 (95.8 %: 98.3 % where the partner lies inside the window, 81.2 % where it sits at either end of it; 258 MB).
Over the units, the rest of those spikes about their unit's median falls from 19.1 to 11.8 noise variances (the unit's
own spikes: 8.2), and Klusters' realign puts 7.8 % of them 2 samples or more off their unit's alignment where it puts
15.9 % of the raw records (own spikes: 6.3 %).  The stage takes 189 s where it took 47 s (46 s with `--spkc 0`) and
3.9 GB at its peak where it took 2.3 GB.

A partner's name is the unit that fits best, not a proof of who fired.  In that run the two fast interneurons are named
as often as independent firing gives (1.0 and 0.7 times that), the 101 units of under 1,000 spikes a median 61 times as
often, and those hold 42 % of the names.  The small partners are not calibrated: read their names as "a second spike
of about this shape".

Not in the record: a second spike less than 5 samples away ([`fiber-collide`](#fiber-collide) fits those inside a
cluster); a partner that is no unit; the partner's own spike, which is no row of its unit.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from |
| `--clu-stage` (`--in`) | `fc_cluster` | the sort: <base>.clu.<method>.<g>.<stage> |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_placed) |
| `--min-unit` | `50` | smallest cluster that is a unit [FK_PLACE_COLLIDED_MIN_UNIT; default 50] |
| `--min-local` | `20` | fewest spikes of a unit near the time for it to be tried [FK_PLACE_COLLIDED_MIN_LOCAL; default 20] |
| `--within-min` | `10.0` | how near, minutes each side [FK_PLACE_COLLIDED_WITHIN_MIN; default 10.0] |
| `--local-n` | `300` | spikes per local template, the nearest in time [FK_PLACE_COLLIDED_LOCAL_N; default 300] |
| `--own-top` | `8` | units tried as the spike at the peak [FK_PLACE_COLLIDED_OWN_TOP; default 8] |
| `--own-shift` | `1` | largest shift of that unit's template, samples [FK_PLACE_COLLIDED_OWN_SHIFT; default 1] |
| `--accept-q` | `0.99` | placed when its rest about the peak is within this quantile of the unit's own spikes (1 = all but those worse than the worst) [FK_PLACE_COLLIDED_ACCEPT_Q; default 0.99] |
| `--eap` | `1` | 1 = write the stage's .eap (the group's .tcl is shared): a spike of a unit names its class, a placed spike also its partner's at the lag; 0 = neither it nor the .spkc [FK_PLACE_COLLIDED_EAP; default 1] |
| `--spkc` | `1` | 1 = with the .eap, write the stage's .spkc: the placed spikes with the partner taken off (fiber-spkc); the .spk is not changed [FK_PLACE_COLLIDED_SPKC; default 1] |
| `--seed` | `0` |  |
### `fiber-overlap-merge`

The clusters fiber-cluster's lower bands kept together, merged (0.158.0).  It reads the band-overlap record
of `--overlap-from` (`FK_OVERLAP_FROM`, default `fc_cluster`; [`fiber-cluster --overlap-record 1`](#fiber-cluster)
writes it) and the sort `--clu-stage`, any stage after it that kept the rows (fiber-autoclean, fiber-sparse
and fiber-lowmix relabel spikes).

**Votes.**  Each recorded cluster's spikes are counted per cluster of the sort (noise 0 and 1 and the
reserved chunk clusters left out).  Two clusters it holds at least `--min-pair` spikes each, the smaller at
least `--min-share` of the two, get min(count) votes from it.  A pair whose votes reach `--min-votes` and
`--min-frac` of the smaller cluster's spikes is a candidate.

**Time chunks** (0.160.0): after `fiber-cluster --chunk-min`, the record also holds each chunk's cluster with
spikes in an overlap with a neighbour, so a cell's clusters in two neighbouring chunks can each be given back the
spikes their chunk put in them, and hold the same ones.  This stage is where the chunks are joined.  With a
record of several chunks (`--chunks join`, the default since 0.165.0) the votes and gates below are not used:

1. **Inside each chunk** the clusters of one cell are joined, the most alike pair first (windowed cosine at least
   `--join-cos`), the median taken again after each join, unless the refractory gate refuses the two trains or the
   clusters of the joined group would differ in size by more than `--amp-span` (peak-to-peak; the cosine is blind to it), or
   the two sides' spikes together are wider than `--spread` times either side's own (interquartile range per sample and
   channel, the mean of the five largest ratios, equal numbers of both): two cells side by side are wider than either.
   Compared are the `--spread-before` (6) samples before the peak to the `--spread-after` (8) after it, on every channel.
   `--spread-raw` asks the same in the raw windows, and `--spread-aligned 1` realigns every spike first (0.181.0); in both
   passes a merge must keep every limit.  `--join-band` (0.189.0) limits how far apart the two sides' medians lie, in widths of
   their spikes' band on the worst channel of the raw windows, at the real size (`fiber_bands`): a small cell beside a large one
   hardly widens the two together, but lies out of the large one's band.  `--join-grow` as in `fiber-cluster`.
   A cell's burst spikes are smaller and leave its band too.  `--bursts` then gives a piece to the larger piece it follows: at
   least that share of it 3-30 ms after one of its spikes, less what chance gives, twice as many after as before, hardly any
   inside the refractory period, and in its band with the size free (step `burst` of the report).
2. **From one chunk to the next** each piece gets at most one partner before and one after it, in three passes:
   mutual best by shared spikes (at least `--link-shared`, cosine at least `--link-cos`); of what is left, mutual best by
   cosine at least `--alone-cos`; and at `--gap-cos` across one chunk where the cell has nothing,
   or across a silence of any length (chunks without spikes).  The refractory gate
   is asked on the overlap's spikes, for every pair but those sharing `--link-sure` or more of the smaller
   piece's: there it refused 45 right pairs and 8 wrong ones (cells that burst within 2 ms, pieces with a few foreign
   spikes).  `--spread` is asked on the shared minutes' spikes, and `--join-band` too (with under 25 there, on
   the 300 spikes of each nearest the other), without the burst spikes given to a piece.  One piece that holds two cells would
   chain them over the recording.  `--amp-span` holds for the two pieces of a link, not for a chain, whose cell may drift over hours.

The order follows the rest of fiber-kit: fiber-anchor-link checks before it picks a mutual best and never gives a
cell two pieces of a chunk, and joining inside the chunks before linking them was the better order on g6 0316 too.
The medians are the method's (stderiv) windows (`--wave method`; raw when there is no such `.spk`).  There is no
place gate: positions fitted to one chunk's spikes scatter as far as the next cell (g6 0312: 15 um would
refuse 196 of 636 right pairs and 25 of 81 wrong ones).  The report then has a row per pair judged: the step
(`chunk`, `burst`, `shared`, `alone`, `gap`), the shared spikes, cosine, refractory verdict and what was done.
`--chunks votes` joins chunks as before 0.165.0: every candidate pair, a cluster to several of the next chunk's,
so that one wrong link joins two cells for good; the report's `chunk_votes` column is the chunk overlaps' share.

On g6 0312 `-e` (5.9 h, 18 chunks, 1,245 clusters of 4 bands) against the curator's original sort, 8 s:

| | ARI | ARI without the 3 large interneurons | mean best F1 per unit | units at recall and purity >= 0.8 |
|---|---|---|---|---|
| `--chunks votes` | 0.900 | 0.661 | 0.505 | 6 |
| `--chunks join` | 0.888 | 0.762 | 0.573 | 7 |
| joined by the curator's sort (the ceiling) | 0.910 | 0.805 | 0.688 | 10 |

`--join-cos` 0.95-0.98 and `--link-cos` 0.85-0.9 stay within 0.01 of these.

**Gates.**  Candidates are merged best supported first, each into the group the earlier merges made, when
  * PLACE: the candidate's two clusters lie within `--max-um` (depth, lateral, in-plane offset of
    [`fiber-morpho-localize`](#fiber-morpho-localize)'s fit of the sort read, `<base>.fk-cpos.<method>.<g>.<in>`,
    or `--positions`; a fit above `--max-rmse` is not a place) -- the pair, not the groups (0.160.0): a cell
    joined over many chunks drifts.  A cluster with no place passes (`--unplaced allow`) or stops the merge
    (`veto`); with no positions file the gate is off (`--positions-missing skip`);
  * SHAPE: the windowed cosine of the two clusters' medians on the raw `.spk` (Klusters' Hamming window,
    +-`--window-ms`, best shift within `--shift`) is at least `--cos`;
  * REFRACTORY: the two groups' cross-correlogram is not a powered one without a dip
    (`fiber_ccg.refractory_gate`): cells that fire at the same time are not joined, however the chain of
    pairs runs.

Each group takes the smallest id of its members; the `.clc` is kept and the `.clp` rebuilt.  The report
`<base>.overlap_merge.<method>.<g>.<out>.tsv` has a row per candidate: its votes, the clusters that voted,
the distance, the cosine, the refractory verdict and what was done (merged, or the gate that stopped it).
`--remove-overlap 1` deletes the record once the output is written; without a record the stage stops, or
with `--overlap-missing skip` copies its input to its output.  Not chunk-aware: `fiber-pipeline` refuses it
while `FK_CHUNKS` is set.

**In the `cluster-morpho` profile** (0.159.0; time chunks 0.161.0): fiber-cluster sorts 30-min chunks sharing 10
(`FK_CLUSTER_CHUNK_MIN`, a process per chunk) and writes the record (`FK_CLUSTER_OVERLAP_RECORD 1`),
and `{stage: fiber-overlap-merge, name: overlap, in: fc_cluster_lowmix, out: fc_cluster_lowmix_overlap}` joins
the chunks and deletes the record (`FK_OVERLAP_REMOVE 1`; no positions are fitted before it since 0.166.0); the drift is measured on the joined sort, and fiber-autosort (with it) and
fiber-xcorr-merge (`FK_XCM_COS_THR 0.99`) follow, into fc_cluster_final.

Without chunks, on g7 0316 `-e` (fiber-cluster with that profile's knobs: 39 clusters; 62 recorded clusters of bands 2
and 3): 150 voted pairs, 21 candidates.  With the positions, 1 merge -- 2 + 25 (106,571 + 13,567 spikes,
5 um apart, cosine 0.972), one unit in the curator's sort of that session -- 10 candidates stopped by the
place gate, among them 8 + 38 at 43 um (two units in the curator's sort; cosine 0.958, so the shape gate
alone merges them), and 10 by the shape gate, most of them pairs with a mixed cluster (27, 16 % one unit).
fiber-xcorr-merge at 0.99 then merged nothing.  One session; 2 s.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from |
| `--clu-stage` (`--in`) | `fc_cluster_lowmix` | the sort: <base>.clu.<method>.<g>.<stage> |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_overlap) |
| `--overlap-from` | `fc_cluster` | the fiber-cluster stage whose band-overlap record is read (<base>.cluster_overlap.<method>.<g>.<stage>.npz), or a path [FK_OVERLAP_FROM; default 'fc_cluster'] |
| `--overlap-missing` | `error` | no record: stop, or copy the input to the output [FK_OVERLAP_MISSING; default 'error'] — choices: `error`, `skip` |
| `--remove-overlap` | `0` | 1 = delete the record once the output is written (a temporary file) [FK_OVERLAP_REMOVE; default 0] |
| `--min-pair` | `5` | votes: spikes a recorded cluster holds in each of the two [FK_OVERLAP_MIN_PAIR; default 5] |
| `--min-share` | `0.1` | votes: smallest share of the smaller of the two [FK_OVERLAP_MIN_SHARE; default 0.1] |
| `--min-votes` | `20` | candidate: fewest votes over the recorded clusters [FK_OVERLAP_MIN_VOTES; default 20] |
| `--min-frac` | `0.05` | candidate: votes over the smaller cluster's spikes [FK_OVERLAP_MIN_FRAC; default 0.05] |
| `--positions` | `""` | fiber-morpho-localize's positions: a path, or the tag of the sort they were fitted on (<base>.fk-cpos.<method>.<g>.<tag>); '' = the sort read here [FK_OVERLAP_POSITIONS; default ''] |
| `--positions-missing` | `skip` | no positions file: stop, or merge without the place gate [FK_OVERLAP_POSITIONS_MISSING; default 'skip'] — choices: `error`, `skip` |
| `--max-um` | `15.0` | place: largest distance of two members, um [FK_OVERLAP_MAX_UM; default 15.0] |
| `--max-rmse` | `0.06` | place: a fit above this rmse is not a place [FK_OVERLAP_MAX_RMSE; default 0.06] |
| `--unplaced` | `allow` | place: a member with no place [FK_OVERLAP_UNPLACED; default 'allow'] — choices: `allow`, `veto` |
| `--cos` | `0.95` | shape: smallest windowed cosine of the two medians [FK_OVERLAP_COS; default 0.95] |
| `--window-ms` | `0.3` | shape: half-width of the Hamming window, ms |
| `--shift` | `6` | shape: largest shift of the cosine, samples |
| `--refrac-ms` | `2.0` | refractory: period, ms [FK_OVERLAP_REFRAC_MS; default 2.0] |
| `--refrac-thr` | `0.3` | refractory: largest observed/expected ratio [FK_OVERLAP_REFRAC_THR; default 0.3] |
| `--refrac-min-exp` | `5.0` | refractory: fewest expected coincidences to judge [FK_OVERLAP_REFRAC_MIN_EXP; default 5.0] |
| `--amp-span` | `0.0` | size: largest over smallest median peak-to-peak among the clusters joined, inside a chunk over the whole group, across chunks for the two pieces linked (0 = no limit) [FK_OVERLAP_AMP_SPAN; default 0.0] |
| `--spread` | `0.0` | chunks: largest interquartile range of the two sides' spikes together over the larger of their own, inside the chunk or the shared minutes (0 = no limit) [FK_OVERLAP_SPREAD; default 0.0] |
| `--spread-raw` | `0.0` | chunks: the same limit as --spread in the raw (standard) windows; a merge must pass both (0 = off) [FK_OVERLAP_SPREAD_RAW; default 0.0] |
| `--spread-aligned` | `0` | --spread, --spread-raw: 1 = every spike realigned to its own side's median first (sub-sample) [FK_OVERLAP_SPREAD_ALIGNED; default 0] |
| `--baseline` | `3` | --spread-aligned: samples at a window's start whose mean is subtracted before the spikes are realigned (0 = none: for windows cut from the filtered signal) [FK_OVERLAP_BASELINE; default 3] |
| `--join-grow` | `0.0` | --join-band: the band grows with the amplitude, by this share of it (fiber_bands; 0 = in noise alone) [FK_OVERLAP_JOIN_GROW; default 0.0] |
| `--join-band` | `0.0` | chunks: farthest two pieces may lie apart, in widths of their spikes' band about the median, on the worst channel of the raw windows at the real size, within the chunk or at the border of two (0 = no limit) [FK_OVERLAP_JOIN_BAND; default 0.0] |
| `--bursts` | `0.0` | chunks: with --join-band, a smaller piece goes to the piece it follows as burst spikes do: at least this share of it 3-30 ms after a spike of the other, less what chance gives (0 = off) [FK_OVERLAP_BURSTS; default 0.0] |
| `--spread-before` | `6` | --spread: samples compared before the peak [FK_OVERLAP_SPREAD_BEFORE; default 6] |
| `--spread-after` | `8` | --spread: samples compared after the peak [FK_OVERLAP_SPREAD_AFTER; default 8] |
| `--chunks` | `join` | a record of several time chunks: join = inside each chunk, then link one to one; votes = every candidate pair, as without chunks [FK_OVERLAP_CHUNKS; default 'join'] — choices: `join`, `votes` |
| `--wave` | `method` | chunks: the windows compared, the method's .spk (raw when there is none) or the raw ones [FK_OVERLAP_WAVE; default 'method'] — choices: `method`, `raw` |
| `--join-cos` | `0.97` | chunks: cosine to join two clusters of one chunk [FK_OVERLAP_JOIN_COS; default 0.97] |
| `--link-cos` | `0.85` | chunks: cosine to link two pieces that share spikes [FK_OVERLAP_LINK_COS; default 0.85] |
| `--link-shared` | `20` | chunks: fewest shared spikes of such a link [FK_OVERLAP_LINK_SHARED; default 20] |
| `--link-sure` | `0.1` | chunks: share of the smaller piece's overlap spikes above which the refractory gate is not asked [FK_OVERLAP_LINK_SURE; default 0.1] |
| `--alone-cos` | `0.97` | chunks: cosine to link without shared spikes (0 = off) [FK_OVERLAP_ALONE_COS; default 0.97] |
| `--gap-cos` | `0.97` | chunks: cosine to link across one empty chunk (0 = off) [FK_OVERLAP_GAP_COS; default 0.97] |
| `--seed` | `0` |  |
### `fiber-spkc`

Write a stage's sparse `.spkc` (0.70.0): every collision row -- two or more template classes in
its `.eap` row -- with its partners' fitted templates subtracted.  The `.spk` is not changed; a
reader that wants the corrected waveform of row *i* takes it from the `.spkc` when the row is
listed (neurosuite-3 `doc/ndmanager-plugins/formats/spkc.md`), which is what Klusters shows for it.

The `.eap` says which partners and about where; the amplitude and the exact shift are fitted,
jointly with the row's own template, within `--radius` samples of the stored offset.  A partner is
subtracted only for an amplitude in `--amp-min`..`--amp-max` that removes at least `--min-gain` of
the residual energy.  Templates are the mean of the 300 rows of a unit that are not collisions,
nearest in time.  Which cluster a class is: the one its `.tcl` entry was made from while that still
holds 30 rows naming only the class, else the cluster holding most of them.  A row whose own unit
has no template is left as it is.  One file per waveform
variant (`--variants`, default `standard` and the clu method).  `--write-offsets` writes the
fitted whole-sample offsets back to the stage's `.eap`.

`fiber-unmix` writes the file itself (`--spkc 1`); run this after a stage's `.clu` or `.eap` was
changed by something else.  The numpy fit mirrors neurosuite-3's `core/decollide_fit.hpp`: the
same offsets, accept decisions and int16 records on 2,000 random cases, and the same file as
Klusters on a synthetic session (measured 2026-11-23, outside the test suite).

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` | `fiber_session` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--variants` | — | waveform variants to write a .spkc for (default: standard and the clu method) |
| `--write-offsets` | flag (off) | write the fitted whole-sample offsets of the subtracted partners back to the stage's .eap (from the FIRST variant listed) |
| `--radius` | `4` | samples searched either side of the stored offset |
| `--amp-min` | `0.3` |  |
| `--amp-max` | `2.5` |  |
| `--min-gain` | `0.05` | least share of the residual energy a partner must remove to be subtracted |
### `fiber-unmix`

Explain the spikes OUTSIDE the kept units (0.68.0).  Input: a stage whose noise cluster holds what a
cleaning pass removed (`--noise-ids`, default 0 and 1); every other non-reserved cluster is a kept
unit -- except the clusters the input stage lists as doubtful (0.78.0, `--doubtful auto`): they are
explained like the noise, give no template, and keep the rows nothing explains.  The flagged
collisions fiber-session left in cluster 0 that nothing explains go to a cluster of their own
(`--collision-mask`, the `.clu.standard.<g>.artifact` mask's value 2), so cluster 0 keeps only
artifacts.  Kept spikes are a mask: never pursued, never relabelled, they only supply the templates.  Each
noise detection is pursued on the continuous `.fil` with `fiber_deconv` (noise-whitened, sub-sample
phases, amplitude priors, joint refit) over a segment that also covers its neighbors; templates,
noise model, pursuit threshold and the residual bound are taken per `--block-min` of recording.
Nothing is subtracted from any file.

Each pursued detection gets a kind:

| kind | meaning | `.clu` |
|---|---|---|
| `one` | one kept unit explains it, with a residual no larger than that unit's own spikes leave | `--one-as`: one new cluster, one per unit, or into the unit |
| `collision` | a kept unit plus a second, non-equivalent kept unit in the same waveform (detected itself, or hidden) | `--collision-as`: into the unit on the detection when the label is confident (default), or one new cluster |
| `shadow` | no unit on the detection; its window is explained by neighboring spikes | one new cluster |
| `partial` | a kept unit on it and a remainder: a candidate collision with a cell that has no template | keeps its label |
| `unexplained` | nothing known fits | keeps its label |

A collision that goes into its unit is that unit's spike with a partner in it: the `.eap` names the
partner, and the stage's sparse `.spkc` (`--spkc 1`, see `fiber-spkc`) holds the row with the
partner subtracted, for the standard and the method `.spk`.

`--children 1` (0.71.8) also writes the stage as a hierarchical session under `<out>_h`
(`fiber-unmix-children`, which runs on a finished stage too):

```
fiber-unmix-children <base> <g> --method stderiv_C5 --stage fc_unmix     # -> .clu/.clc/.clp ...fc_unmix_h
```

In the `.clu` every `one` spike is in the unit it was named for; in the `.clc` the unit's own
spikes are its self child (unit + 10000) and the `one` spikes a second child (20000 and up), so
Klusters shows each unit with what unmix would add to it as one child -- to keep, cut or move.
The result does not depend on `--one-as`.  A row no longer where fiber-unmix put it (moved by hand)
is left alone; `--collisions` adds the parked collision spikes as a third child; the stage's
`.eap` / `.spkc` are copied under the new tag (hard links until 0.71.21: Klusters writes its
stage's `.eap` and `.spkc` in place, so a Save of `<tag>_h` rewrote the flat stage's files too).

`--spkc 2` (0.71.7) writes the cleaned rows the way YASS and DARTsort do instead: **residual
add-back**.  The pursuit has already placed every spike it found in the segment; a row's cleaned
window is the raw window with every OTHER placement subtracted -- any number of them, at the
pursuit's own sub-sample times and amplitudes, with templates taken in the raw signal at those
placements.  It covers every row the pursuit saw that has another placement in its window (kept
spikes near a noise detection included), needs no `.eap`, and is written for the raw waveforms
only (`.spkc.standard`).  On the synthetic recording the error against the record before the
partner is 1.9 % of the raw row's (median).  Klusters does not read this file: it rebuilds its own
corrected rows from the `.eap`.  Not yet compared with the two-template fit on a real session.

So the next round's sort (`fiber-session --in-stage <out> --exclude-units ... --exclude-as noise`)
sees only `partial` and `unexplained`.  Outputs: the flat `.clu` (the `.clc`/`.clp` hierarchy is not
rebuilt), `<base>.unmix.<method>.<g>.<out>.tsv` (one row per pursued detection: kind, first and
second unit with amplitude and offset in samples, gain, margin, residual, whether the second unit
was detected), and with `--eap all` the stage's `.eap`/`.tcl`: every kept spike holds its own class
at offset 0, every explained detection the classes found in it.  The table is made anew by each run:
what an earlier run left under the tag is not kept (0.71.20; before, a second run under the same
tag added its cells to the old ones, and after a re-sort every kept row named two classes).  The `.eap` is spikes x classes
bytes (one class per kept unit, in steps of `--n-cells`): about 0.6 GB for 800,000 spikes and 660
units; `--eap resolved` writes the explained rows only, `--eap off` none.  `--skip-marked` leaves
out the noise rows the input stage's `.eap` already explains.

Limits: only DETECTED events are examined (a spike under a kept spike that never crossed the
threshold needs a subtraction from the recording); two spikes within a few samples are mostly read
as `one`; an impure kept unit explains what it should not.  Checked on synthetic recordings only
(test/test_unmix.py) -- not yet run on a real session.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fiber_session` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--signal` | `""` | the filtered recording (default <base>.fil) |
| `--noise-ids` | `0,1` | clusters whose spikes are explained (default 0,1); every other non-reserved cluster is a kept unit |
| `--doubtful` | `auto` | auto (default): the clusters the input stage lists as doubtful (fiber-clean) are explained like the noise, give no template, and keep what nothing explains; off: they are kept units — choices: `auto`, `off` |
| `--collision-mask` | `auto` | exclusion mask whose collisions (value 2) left unexplained in cluster 0 go to a cluster of their own: auto (<base>.clu.standard.<g>.artifact if present), off, or a path |
| `--skip-marked` | flag (off) | leave out the noise rows the INPUT stage's .eap already holds a class for |
| `--block-min` | `30.0` | minutes per block: templates, noise model and thresholds are per block (default 30) |
| `--blocks` | `""` | run only these 0-based blocks, e.g. 0-2,7 (default all) |
| `--jobs` | `0` | worker processes, one block each (default 0 = one per block up to the core count; 1 = in this process). The result does not depend on it |
| `--start-method` | — | how the workers start (default spawn: a forked worker of a parent that has run threaded BLAS can hang at zero CPU under MKL / Intel OpenMP) — choices: `spawn`, `forkserver`, `fork` |
| `--phases` | `4` | sub-sample phases per template (1 = whole samples) |
| `--order` | `4` | order of the VAR noise-whitening filter |
| `--refrac-ms` | `1.0` | a unit is not placed twice within this |
| `--floor` | `16.0` | lowest pursuit gain threshold |
| `--null-q` | `0.995` | quantile of the off-spike gain taken as threshold |
| `--min-n` | `30` | spikes a kept unit needs in a block for a template |
| `--equiv-cos` | `0.93` | templates at least this similar count as one unit (a second component must differ) |
| `--resid-q` | `0.95` | a fit is clean when its residual is within this quantile of the kept spikes' own |
| `--extend` | `8` | samples the templates reach beyond the .spk window on each side (default 8) |
| `--calib-n` | `300` | kept spikes per block the residual bound is measured on |
| `--one-as` | `cluster` | where one-unit spikes go: one new cluster (default), one new cluster per unit, or into the unit itself when --margin-min is met — choices: `cluster`, `units`, `assign` |
| `--collision-as` | `unit` | where collision spikes go: into the unit on the detection when --margin-min is met (default; the .eap names the partner and the .spkc subtracts it), or all to one new cluster — choices: `unit`, `cluster` |
| `--margin-min` | `10.0` | --one-as assign / --collision-as unit: least gain margin over the best other unit |
| `--spkc` | `1` | 1 = write the stage's sparse .spkc (fiber_spkc: collision rows with the partner subtracted) for the standard and the method .spk (default); needs --eap. 2 = residual add-back instead: every row the pursuit covered with ALL other placements subtracted in the raw signal (the standard .spk only; kept spikes included). 0 = none — choices: `0`, `1`, `2` |
| `--eap` | `all` | the stage's .eap membership: every kept spike (own class, offset 0) and the explained detections (default); resolved = the explained detections and the kept spikes of the units they name (fewer classes, a narrower matrix); or none. The matrix is spikes x template classes bytes — choices: `all`, `resolved`, `off` |
| `--n-cells` | `128` | template-class columns a fresh .eap starts with / grows by |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_unmix) |
| `--children` | `0` | 1 = also write the stage as a hierarchical session under <out-tag>_h (fiber-unmix-children: .clu + .clc + .clp, every one-unit spike under its unit as a child of its own). The flat .clu is written as always — choices: `0`, `1` |
### `fiber-cnn`

The question `fiber-unmix` answers -- which kept units, at which lags, make up the window of each
detection in the noise cluster (and the doubtful clusters, `--doubtful auto`) -- answered by a small
1-D CNN instead of a greedy pursuit (0.89.0).  Needs `fiber-kit[cnn]` (JAX + optax, on the CPU) or
`fiber-kit[cnn-gpu]` (an NVIDIA GPU with a CUDA 13 driver; `fiber-kit[cnn-gpu-cuda12]` for CUDA 12).  Per block of `--block-min` minutes:

- **classes**: every kept cluster with `--min-n` spikes in the block; clusters whose templates are at
  least `--equiv-cos` alike are one class, named as the largest of them.
- **training windows** (128 samples): a real detection-free noise window of the block plus 0-3 clean
  spikes of the classes (isolated, the better half by misfit, denoised by the unit's 8 principal
  components) at random times -- the others at a lag of ±8 (half) or ±30 samples from the first --
  each with a random sub-sample shift and an amplitude scale of 0.8-1.15.  Spikes of clusters too
  small for a class go in unlabelled.  Target: a Gaussian bump (σ 1 sample) per class at the trough.
- **net**: conv 7, 8 residual blocks of two dilated convs (width 5, dilations 1 2 4 8 1 2 4 8), a 1x1
  conv to the classes; weighted binary cross-entropy, Adam, cosine decay, `--steps` × `--batch`.
- **explain**: the output's peaks ≥ `--thr` per class near the detection.  **Residual check**: the
  named classes' templates (sub-sample time from the net, a gain of 0.6-1.6) are subtracted, and the
  answer counts only when the residual over the detection's `.spk` window is within the
  `--resid-q` quantile of what the same check leaves on kept spikes of the block.  Without it the net
  names the nearest known unit for most spikes of a unit it never saw (70-90 % in the reference test).

| kind | meaning | `.clu` |
|---|---|---|
| `one` | one class on the detection (within `--on-dt` samples), residual clean | `--one-as`: one new cluster (default), one per unit, or into the unit |
| `collision` | two or more classes, one on the detection, residual clean | `--collision-as`: into the unit on the detection (default) or one new cluster |
| `shadow` | residual clean, no class on the detection | one new cluster |
| `unexplained` | nothing named, or the residual not clean | keeps its label |

Kept spikes are never moved.  Outputs: the flat `.clu` and `<base>.cnn.<method>.<g>.<out>.tsv`, one
row per explained detection (kind, up to three units with offset in samples and the net's
probability, `n_net` = units the net named before the residual check, the residual and the block's
bound).  No `.eap`/`.spkc` yet.  JAX does not reserve the GPU's memory up front
(`XLA_PYTHON_CLIENT_PREALLOCATE=false` unless set; 0.90.2), and the startup line names the card.

`--children 1` (default, 0.89.2) also writes the stage as a hierarchy under `<out>_h`
(`.clu`/`.clc`/`.clp`): every explained detection under ONE new collision cluster, as a child per
kind and unit -- the one-unit spikes named for unit k, the collisions whose first unit (the one on
the detection) is k -- and one child for the shadows.  Kept and unexplained spikes keep their
cluster as their self child.  In Klusters each child can be looked at beside the unit it names and
moved onto it, or left.  `<base>.cnn.<method>.<g>.<out>_h.children.tsv` names every child (id,
parent, kind, unit, spikes).  Numbering as fiber-unmix-children: self child p + 10000, other
children 20000 and up.

**Tidying the units** (0.96.0).  `--tidy core|resid|both` runs Klusters' two clean-ups on every training
unit before the net is trained, on the `.spk` Klusters shows: Split Off Spurious Spikes (the core cut,
`fiber_corecut.analyse`, the whole unit) and Strip Residual Outliers (`fiber_corecut.residual_outliers`,
per `--block-min` chunk, both tails at `--tidy-k`).  Both agree with Klusters' own code spike for spike.
What they take out is no class example and does not calibrate the residual bound; it is explained like
the noise.  Named as its own unit, it stays where it was.  Named as another unit, or as a collision or a
shadow, it goes where any explained spike goes.  Unexplained, it stays in its unit as a `spurious` /
`outlier` child.  The cuts propose, the net decides -- the core cut errs on the side of splitting.
`.cnn.<method>.<g>.<out>.tidy.tsv` gives per unit what was taken out and what became of it.

**The loop.**  Curate in Klusters (it realigns on every merge) ->
`fiber-realign <session> <g> --clu <curated .clu> --align-algo klusters --reextract --refeaturize --variants all`
(re-centres every unit, including the spikes the last round put into it, and rewrites the shared `.res`,
`.spk`, `.fet`) -> `fiber-cnn --in <curated stage> --auto-quality --tidy both --accept-p 0.9` -> Klusters.

**Spikes already turned down** (0.101.0).  Each round fiber-cnn explains the noise again, so it named
the same group the curator kept deleting -- on 0316 group 8, 30 of the 32 spikes it gave unit 68 in round
3 were spikes it had given the same small unit in round 2, deleted to the artifact cluster both times.
By default (`--skip-rejected auto`) a run on a curated stage reads the manifest of the run that stage
curates (`<stage>.tsv`, or `<stage less _h>.tsv`): what that run named as one-unit, collision or shadow
and the curator has since put in a noise cluster is not explained again and stays where it is.  The list
is written to `<out>.rejected.tsv` and read by the next round, so a rejection lasts while the spike stays
in the noise; a spike the curator moves onto a unit leaves it.  A manifest whose rows no longer sit at
the spike they named (re-detected) is not used, with a note.  `--skip-rejected off` explains them again;
`--rejected-from` adds a manifest or list by hand.  On round 3 of 0316 group 8 it would have skipped 73
of 447 named spikes: 30 went to the artifact cluster again, 21 into the review parent, 15 into the
shadow parent, 4 onto small parents.

**Accepting confident answers** (0.95.0).  `--accept-p 0.9` puts one-unit spikes and collisions the
net named with p1 >= 0.9, on a unit of at least `--accept-min-n` (500) spikes, straight under that unit
in the hierarchy -- a child of it, `one accepted` / `collision accepted` in the children table -- instead
of under the collision cluster.  On 0316 group 7 the curator moved 90 % (round 2) and 96 % (round 4) of
the one-unit spikes this picks onto the unit (60 % and 86 % of all of them).  Undo in Klusters by moving
the child back to the collision cluster.

**Overlapping blocks** (0.94.0).  Each block's net is trained on that block's spikes and noise, so a
spike near a block's edge is judged by a net centered up to half a block away.  `--block-step S`
(minutes, below `--block-min`) splits the detections into steps of S minutes and trains each step's
net on the `--block-min` minutes centered on it (shifted inward at the recording's ends): every
detection is judged by the net centered nearest it.  The cost is one net per step -- `--block-min 30
--block-step 10` trains three times as many nets as the plain tiling.  `--blocks` counts steps, and
the manifest's `block` is the step.

**Curated input** (0.93.0).  After a pass in Klusters, run again on the curated stage with the good
units as the only classes and the messy units' spikes explained like the noise:

| flag | the units that |
|---|---|
| `--auto-quality` (or `--auto-quality yellow`) | train: green (or the color given); every other unit is explained -- no marks needed, a `.cli` when there is one still decides (good trains, messy is explained) |
| `--train-dot green` (or `yellow`, `orange`) | train: Klusters' quality dot this color or better, measured as Klusters does (residual variance about the median over the background, on up to `--dot-n` spikes spread over the session, of the method's `.spk`; thresholds `--dot-levels`) |
| `--train-quality good` | train: the Quality field set in Klusters (saved in the stage's `.cli`) |
| `--explain-quality messy` | are explained: their Quality field |
| `--train-ids` / `--explain-ids` | train / are explained: cluster ids and ranges (`2,5,10-14`) |
| `--explain-rest` | are explained: every unit that does not train |

A mark is the curator's word over the dot's: a green unit marked messy is explained, a yellow one
marked good trains (as a unit whose waveform adapts in bursts, read high by the dot, should).  Units
that neither train nor are explained keep their spikes and are no class.  With only `--explain-*`
given every other unit trains; with the dot on and no `.cli`, `--train-quality` / `--explain-quality`
are ignored with a note.  The doubtful clusters are explained as before (`--doubtful off` to
curate them too).  The good units also set the residual bound.  In the hierarchy the messy units'
spikes the net names go under the collision cluster as a child per kind and unit, the rest stay in
their messy cluster; `<base>.cnn.<method>.<g>.<out>.curation.tsv` gives each unit's role, dot,
color and mark.

Reference (0312 group 8, analysis/cnn-collision; claude/cnn-collision-test-2026-12-04): on spikes
added to minutes 186-196 the net alone found both spikes of a pair in 80 % against fiber-unmix's
54 %, at fewer wrong extras.  Checked on the synthetic group of test/test_cnn.py; one block of a
real session takes about 25 minutes to train on 2 CPU cores, a minute or two on a GPU.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fiber_session` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--signal` | `""` | the filtered recording (default <base>.fil) |
| `--noise-ids` | `0,1` | clusters whose spikes are explained (default 0,1) |
| `--doubtful` | `auto` | auto (default): the input stage's doubtful clusters are explained too and give no class — choices: `auto`, `off` |
| `--block-min` | `30.0` | minutes per block: one net per block (default 30) |
| `--block-step` | `0.0` | minutes between overlapping blocks: one net per step, trained on the --block-min minutes centered on it, so a detection is judged by the net centered nearest it (0: no overlap, step = --block-min); --blocks then counts steps |
| `--blocks` | `""` | run only these 0-based blocks, e.g. 0-2,7 (default all) |
| `--min-n` | `30` | spikes a kept unit needs in a block to be a class |
| `--equiv-cos` | `0.97` | units whose templates are at least this alike are one class, named as the largest |
| `--steps` | `3000` | training steps per block (default 3000) |
| `--batch` | `64` | windows per training step (default 64) |
| `--width` | `64` | channels of the net's hidden layers (default 64) |
| `--thr` | `0.7` | output probability a class must reach (default 0.7) |
| `--resid-q` | `0.95` | an answer is clean within this quantile of the kept spikes' own residual (default 0.95) |
| `--on-dt` | `3.0` | samples a class may be off the detection and be on it |
| `--calib-n` | `400` | kept spikes per block the residual bound is measured on |
| `--seed` | `0` |  |
| `--one-as` | `cluster` | one-unit spikes: one new cluster (default), one new cluster per unit, or into the unit — choices: `cluster`, `units`, `assign` |
| `--collision-as` | `unit` | collisions: into the unit on the detection (default) or one new cluster — choices: `unit`, `cluster` |
| `--accept-p` | `0.0` | hierarchy: put one-unit and collision spikes the net named with p1 >= this straight under their unit, as a child of it, instead of under the collision cluster (0: off; 0.9 kept 90-96%% of what the curator accepted on 0316 group 7) |
| `--accept-min-n` | `500` | --accept-p only for units of at least this many spikes (default 500) |
| `--tidy` | `none` | clean the training units first with Klusters' Split Off Spurious Spikes (core) and/or Strip Residual Outliers (resid), on the .spk Klusters shows: what they take out is no class example and is explained like the noise -- named as its own unit, it stays where it was; unexplained, a 'spurious' / 'outlier' child of its unit in the hierarchy (default none) — choices: `none`, `core`, `resid`, `both` |
| `--tidy-k` | `3.0` | --tidy resid: both tails at median + k * 1.4826 MAD (Klusters' default 3) |
| `--skip-rejected` | `auto` | auto (default): spikes an earlier fiber-cnn run named (one-unit, collision, shadow) and the curator then put in a noise cluster are not explained again -- read from the run whose output the input stage curates (its .tsv manifest, and its .rejected.tsv, carried from round to round); the list is written as <out>.rejected.tsv. off: explain them again — choices: `auto`, `off` |
| `--rejected-from` | `[]` | also skip what this earlier manifest (.tsv) or .rejected.tsv names, if in a noise cluster now (repeatable) |
| `--children` | `1` | 1 (default) = also write the stage as a hierarchy under <out-tag>_h: every explained detection under one new collision cluster, a child per kind and unit (and one for the shadows), to move onto their units in Klusters; 0 = the flat .clu only — choices: `0`, `1` |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_cnn) |
| `--train-quality` | `""` | comma list of Quality values whose units train the net, e.g. good (default: every kept unit trains) |
| `--explain-quality` | `""` | comma list of Quality values whose units' spikes are explained, e.g. messy,mua |
| `--train-ids` | `""` | comma list / ranges of clusters that train (with or instead of --train-quality) |
| `--explain-ids` | `""` | comma list / ranges of clusters to explain |
| `--explain-rest` | flag (off) | explain every unit that does not train |
| `--auto-quality` | `""` | no marks needed: units whose quality dot is green (or the color given) train, every other unit is explained (--train-dot green --explain-rest); a .cli, when there is one, still decides (good trains, messy is explained) — choices: ``, `green`, `yellow`, `orange` |
| `--train-dot` | `""` | units whose Klusters quality dot is this color or better train (green: residual variance under 0.12); marks and ids add to it, an explain mark takes a unit out — choices: ``, `green`, `yellow`, `orange` |
| `--dot-levels` | `0.12,0.27,0.52` | the dot's yellow, orange and red thresholds (Klusters' defaults, for stderiv_C5) |
| `--dot-n` | `1000` | spikes per unit the dot is measured on, spread over the session (default 1000) |
| `--spk` | `""` | the .spk the dot is measured on (default: the method's, the one Klusters shows) |
| `--cli` | `""` | the cluster-information file (default: the input stage's .cli) |
### `fiber-rounds`

Cleaning rounds (0.106.0), for neurosuite-3's two-round cleaning: round 1 is sorted and curated on a
signal base (`rat01-e`), `ndm_stripdat` subtracts its units and the recording carries on as
`rat01-es1`, where round 2 detects what round 1 missed.  Run on round 2's base; round 1's base is the
same name less its last code (`--r1-base` names another), its curated `.clu` the one recorded in
the session's `.lineage` (neurosuite-3's `ndm_gate` records it when the round's gate is released), else
the newest one of the method and group that labels its `.res` (`--r1-stage`; the merge's own output
there is skipped).  Knobs `FK_ROUNDS_*`; the `rounds` profile runs this stage alone.

**`--do assign`** (before round 2 is curated) asks of each round-2 spike: is it one of round 1's
units?  The examples are round 1's clean spikes, cut from its raw `.spk` (round 1's `.fil` is gone once
its round is subtracted): isolated from both rounds' detections, the better half by misfit, denoised by
8 principal components, per block of `--block-min` minutes.  The noise is round 2's `.fil`, where the
spikes are judged.

- `--assign cnn`: fiber-cnn's net, trained per block on these examples, names the units in each
  round-2 spike's window.  The answer counts only when subtracting them leaves a residual within the
  `--resid-q` quantile of a held-out round-1 spike's own (placed in held-out noise windows).
- `--assign template`: the nearest round-1 template (lag ±2, gain 0.6-1.6) under the same bound;
  no JAX.  `auto` (default): cnn when JAX is installed.
- **Guards** (from neurosuite-3's process_shadowcluster):
  - a spike given to unit k within `--refractory-ms` of one of k's round-1 spikes, or of a
    better-fitting round-2 spike given to k, is a residue;
  - a unit is given at most max(`--cap-min`, `--cap-ratio` × its round-1 spikes); beyond that, the
    worst-fitting stay new.
- **Reserved clusters** of round 1 (16777116 to 16777215, see
  [Chunk runs](pipeline.md#chunk-runs)) are not units. They hold the spikes round 1 did not sort: a
  chunk left out, or the collided spikes that fit no unit (16777215). Such a cluster is a mixture, so
  it gives no examples and gets no round-2 spike. `ndm_stripdat` leaves its spikes in the recording,
  so round 2 detects them again, and each is judged like any other round-2 spike.

It writes `<r2>.clu.<method>.<g>.r1` (`--out`):
- given spikes in their unit's cluster, with the same id as in round 1;
- residues in one cluster R = top + 1 (top is round 1's highest id below the reserved block);
- the rest in their round-2 cluster (`--in` or `FK_ROUNDS_IN`, else the base `.clu` if there is one;
  0, 1 and the reserved ids as they are, others from top + 2), or all in top + 2.

The manifest `<r2>.rounds.<method>.<g>.r1.tsv` has a row per spike (kind: one, collision, residue,
refractory, capped, unexplained; unit, dt, p, residual, bound). Its header names the round-1 file, the
units and R.

**`--do merge`** (after round 2 is curated in Klusters) writes both rounds as one sort on round 1's
base, stage `rounds`:
- `.res` in time order, `.clu`, `.rnd` (each spike's round, in `.clu` format);
- the method's and the raw `.spk`;
- the `.fet`: round 1's rows as they are, round 2's projected through round 1's PCA basis (with the
  peak columns and the time, as round 1's `.fet` has them). It is written only when round 1's own
  waveforms, projected the same way, give round 1's `.fet`.

Round 1's rows keep their order (they are the group's rows), and round 2's go among them by time, so
neurosuite-3's `process_compactstage` can make an added-rows stage of it.

Round 2 as curated is `--in` (`FK_ROUNDS_IN`), else the one recorded in the session's `.lineage` (a
`.clu` of the method and group beside the base that labels its `.res`; a record that is not is said
in the log and not used), else the assign stage (`--assign-tag`, `r1`) when it
exists, else the newest stage. The spikes still in the residue cluster are left out, since round 1
holds those spikes already (`--keep-residues on` merges them as a cluster).

The merge stays on round 1's base, whose `.fil` the strip retired: it ends by making it again
(neurosuite-3 `ndm_lineage refil`: round 1's `.dat` replayed, filtered with the settings in its
`.fil.params`, removed again), so Klusters can realign, re-featurize and show traces under the merged
sort (`FK_ROUNDS_REFIL`: `auto` when `ndm_lineage` is found, else the log says what to run; `on`;
`off`).  Not the newest base: its `.fil` has round 1's spikes subtracted.

Round 1's `.fil` still holds round 1's spikes, so a round-2 spike with a round-1 spike within its
window ± half a window would be re-cut from it as the collision the strip took it out of. For those
rows the merge writes the stage's `.spkx` (neurosuite-3 `formats/spkx.md`), per `.spk` method it
merges: each row's record over the window ± half a window, cut from round 2's `.fil`, which has
round 1 subtracted and is still on disk because the merge runs before the round-2 strip. Klusters'
realign, nudge and re-extract cut a moved row from there. Records the rounds' own stages had
(Klusters' residual rows) are carried over. A method the `.fil` does not reproduce gets none, and
the log says so; without round 2's `.fil` the log says how to make it (`ndm_lineage refil`).

A round-2 cluster keeps its id only when it is a round-1 unit the assign manifest could give spikes
to; 0, 1 and the reserved clusters keep theirs. Every other round-2 cluster gets a new id above round
1's units and below the reserved block, so a cluster Klusters made in round 2 never lands on a round-1
unit. A round-2 spike on the same sample as a round-1 spike of the same
cluster is dropped, and the ISIs below `--refractory-ms` that the merge makes across the rounds are
reported per unit.

A spike of a reserved cluster of round 1 that round 2 detected again is in the merged sort once
(0.186.2). The strip left it in the recording, so it has a row in each round. Round 1's row takes the
cluster round 2 gave the spike, and round 2's row is left out: round 1's rows are the group's rows, so
the time and the waveform stay round 1's.

- Round 2's spike is the same one when it lies within 3 samples of round 1's row and no round-1 row
  of another cluster is nearer. Of two reserved rows that claim one round-2 spike, the nearer has it.
- A row stays in its reserved cluster when round 2 left the spike in a reserved cluster too, or in the
  residue cluster. Round 2's row is left out in those cases as well.
- The log gives how many were detected again, how many rows took a cluster and how many stay reserved.
- Round 2's own files are not changed. The round-2 strip reads them (`cluStage: r1`), so it subtracts
  the spike with the cluster round 2 gave it. A spike round 2 left in a reserved cluster, in 0 or in 1
  has no unit's template. In the last round neurosuite-3's `ndm_stripdat` takes it out with its stored
  window (`stripRest: windows`, set in the two-round pipeline files); without that setting it stays in
  the recording.

Until 0.186.0 a reserved cluster of round 1 counted as a unit and as round 1's highest id, so the
residue cluster and the new clusters were numbered from 16777216 on. Klusters passes ids through a
float32 in places, which does not tell 16777216 from 16777217.

Synthetic check (test_rounds): round 2's spikes of round-1 units went to their unit 96 % (template) and
98-99 % (cnn) of the time, none to another unit. Spikes of a cell round 1 never had, residues of the
subtraction and noise detections were given to a unit in none of the cases.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | the method token of the .clu (default stderiv) |
| `--in` | — | assign: round 2's clu stage whose clusters the new spikes keep (default or '': FK_ROUNDS_IN, else the base .clu if there is one, else none); merge: round 2's curated stage (default or '': FK_ROUNDS_IN, else the one recorded in the .lineage, else the assign stage, else the newest) |
| `--out` | — | output stage (assign: r1, merge: rounds) |
| `--r1-base` | `""` | round 1's base (default: this base less its last code) |
| `--assign-tag` | `r1` | merge: the assign stage whose manifest names the units |
| `--do` | `assign` | assign (before round 2 is curated) \| merge (after) [FK_ROUNDS_DO; default assign] — choices: `assign`, `merge` |
| `--assign` | `auto` | who judges a round-2 spike: cnn \| template \| auto (cnn with JAX) [FK_ROUNDS_ASSIGN; default auto] — choices: `auto`, `cnn`, `template` |
| `--r1-stage` | `auto` | round 1's curated clu stage (auto: the one recorded in the .lineage, else the newest of the method and group; '' = the base .clu) [FK_ROUNDS_R1_STAGE; default auto] |
| `--block-min` | `30.0` | minutes per block (one net, one set of examples) [FK_ROUNDS_BLOCK_MIN; default 30.0] |
| `--min-n` | `30` | spikes a round-1 unit needs in a block to be a class [FK_ROUNDS_MIN_N; default 30] |
| `--steps` | `3000` | cnn: training steps per block [FK_ROUNDS_STEPS; default 3000] |
| `--width` | `64` | cnn: channels of the net's hidden layers [FK_ROUNDS_WIDTH; default 64] |
| `--thr` | `0.7` | cnn: output probability a unit must reach [FK_ROUNDS_THR; default 0.7] |
| `--resid-q` | `0.95` | quantile of the held-out round-1 spikes' residual that bounds an answer [FK_ROUNDS_RESID_Q; default 0.95] |
| `--refractory-ms` | `1.0` | a unit's spikes closer than this (ms): the worse one is a residue [FK_ROUNDS_REFRACTORY_MS; default 1.0] |
| `--cap-ratio` | `0.5` | a unit is given at most this share of its round-1 spikes (or --cap-min) [FK_ROUNDS_CAP_RATIO; default 0.5] |
| `--cap-min` | `50` | a unit may always be given this many [FK_ROUNDS_CAP_MIN; default 50] |
| `--keep-residues` | `off` | merge: on = the residue cluster is merged as a cluster of its own; off = its spikes are left out [FK_ROUNDS_KEEP_RESIDUES; default off] — choices: `off`, `on` |
| `--refil` | `auto` | merge: make round 1's retired .fil again (neurosuite-3 ndm_lineage refil), so Klusters has the signal under the merged sort: auto = when ndm_lineage is found, else say how; on = it must; off = no [FK_ROUNDS_REFIL; default auto] — choices: `auto`, `on`, `off` |
| `--seed` | `0` | random seed [FK_ROUNDS_SEED; default 0] |
### `fiber-unmix-children`

A `fiber-unmix` stage as a hierarchical session (`.clu` + `.clc` + `.clp`): every one-unit spike sits
under the unit it was named for, as a child of its own beside the unit's own spikes, so Klusters
shows a unit with what the unmix added to it.  Since 0.78.0 each cut cluster of the stage's doubtful
list goes under the cluster it was cut from in the same way (`--no-cut-children` to leave it a
parent), so the cut spikes are seen in the unit's own feature subspace.  `fiber-unmix --children 1` runs it.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `""` | the stage's method token (stderiv_C5, standard, ...) |
| `--clu-stage` (`--stage`) | — | the fiber-unmix stage to read (its .clu and its .unmix...tsv) |
| `--out-tag` | — | output stage tag (default <clu-stage>_h) |
| `--collisions` | flag (off) | also put the collision rows fiber-unmix parked in its collision cluster under their first unit, as one more child |
| `--no-cut-children` | flag (off) | leave the cut clusters of the stage's doubtful list as parents of their own instead of putting each under the cluster it was cut from |
| `--no-collision-files` | flag (off) | do not copy the stage's .eap / .spkc files under the new tag |
### `fiber-decollide`

Write collisions resolved by matching pursuit back to a derived stage.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` | — | feature variant of the .clu (e.g. stderiv_C5_D34) |
| `--res-method` | `stderiv` | detection variant of the .res (default stderiv) |
| `--spk-variant` | `standard` | raw .spk variant to subtract in (default standard) |
| `--spk-variants` | — | write new units' .spk + .fet in EVERY listed variant (e.g. standard stderiv_C5_D34) via decollide_all_variants |
| `--no-fet` | flag (off) | with --spk-variants, skip the .fet projection |
| `--tag` | `decollided` | shared stage tag for the derived files |
| `--parent-tag` | `""` | stage of the parent being de-collided ('' = base files) |
| `--no-eap` | flag (off) | skip writing the .eap membership (+ .tcl) on the parent stage |
| `--n-cells` | `128` | template-class columns (T) when a fresh .eap must be built (default 128) |
| `--nsamp` | — |  |
| `--nch` | — |  |
| `--decomp` | — | npz with 'sel' + k1,a1,tau1,k2,a2,tau2,gain (fiber_collision output) |
### `fiber-polish`

Polish an over-split sort (0.67.33): a residual strip with a pooled full-dimensional rkk, a small-leaf
t-SNE island pass, and the reverse residual strip as a merge.  Every score is taken on the RAW
(`.spk.standard`) windows at their stored alignment; the pool rkk and the island embedding use the
session's feature space (hybrid when the method `.spk` and both `.pca` bases are present).  Writes a
flat `.clu` -- the `.clc`/`.clp` hierarchy is not rebuilt.  The island pass needs `fiber-kit[consensus]`.
Untuned: the defaults are the values of the 2026-11-18 measurements (module docstring;
`FK_POLISH_*` in docs/config.md).

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fiber_session` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--gt-clu` | `""` | curated .clu path: score every stage against it (nothing is fitted to it) |
| `--loops` | `2` | strip -> pool -> rkk rounds (0 = skip; rounds 3-5 moved `good` <= 0.5 pt) [FK_POLISH_LOOPS; default 2] |
| `--strip-k-on` | `3.0` | strip: robust-tail multiplier of the on-channel residual (0 = term off) [FK_POLISH_STRIP_K_ON; default 3.0] |
| `--strip-k-off` | `3.0` | strip: robust-tail multiplier of the off-channel residual (0 = term off) [FK_POLISH_STRIP_K_OFF; default 3.0] |
| `--strip-min` | `100` | strip: smallest cluster that is stripped [FK_POLISH_STRIP_MIN; default 100] |
| `--core-cut` | `0` | strip: 0 = the residual strip alone, 1 = Klusters' core cut as well (a spike either of them parks is parked), 2 = the core cut in its place [FK_POLISH_CORE_CUT; default 0] |
| `--cc-min` | `200` | strip: smallest cluster the core cut runs on [FK_POLISH_CC_MIN; default 200] |
| `--cc-max` | `40000` | strip: most spikes of a cluster the core cut orders (above it an even subset) [FK_POLISH_CC_MAX; default 40000] |
| `--pool-max` | `50` | pool: clusters below this many spikes join the pool whole [FK_POLISH_POOL_MAX; default 50] |
| `--pool-min` | `50` | pool: smallest cluster the pool rkk may create (smaller -> the residue cluster) [FK_POLISH_POOL_MIN; default 50] |
| `--pool-k` | `50` | pool: starting cluster count of the full-dimensional rkk [FK_POLISH_POOL_K; default 50] |
| `--pool-cap` | `30000` | pool: most spikes the rkk is run on (the rest go to the residue cluster) [FK_POLISH_POOL_CAP; default 30000] |
| `--rounds` | `2` | island -> merge rounds (0 = skip both) [FK_POLISH_ROUNDS; default 2] |
| `--island` | `1` | 1 = run the island pass (needs the [consensus] extra), 0 = merge only [FK_POLISH_ISLAND; default 1] |
| `--leaf` | `300` | islands: most spikes per t-SNE leaf (the 200-300 regime) [FK_POLISH_LEAF; default 300] |
| `--island-runs` | `8` | islands: resampled t-SNE runs per leaf [FK_POLISH_ISLAND_RUNS; default 8] |
| `--island-min` | `10` | islands: smallest community treated as an island [FK_POLISH_ISLAND_MIN; default 10] |
| `--island-min-clu` | `60` | islands: smallest cluster (and leaf) that is embedded [FK_POLISH_ISLAND_MIN_CLU; default 60] |
| `--island-margin` | `0.5` | islands: move only if residual to the target < MARGIN x residual to the parent [FK_POLISH_ISLAND_MARGIN; default 0.5] |
| `--merge` | `1` | 1 = run the reverse-strip merge, 0 = islands only [FK_POLISH_MERGE; default 1] |
| `--merge-thr` | `0.7` | merge: min share of each cluster that survives the other's strip (0.3 collapses a sort) [FK_POLISH_MERGE_THR; default 0.7] |
| `--merge-min` | `50` | merge: smallest cluster that takes part [FK_POLISH_MERGE_MIN; default 50] |
| `--merge-q` | `-1.0` | merge: quality guard -- a union is refused when its quality value (Klusters' quality dot, on the raw windows) exceeds the worse of its two parts' by more than this (0 = no worse than the worse part; -1 = no guard) [FK_POLISH_MERGE_Q; default -1.0] |
| `--merge-q-max` | `0.0` | merge: quality bound -- a union whose quality value exceeds this is refused (0 = no bound; 0.2 moved purity by 0.2 pt on 0312 g8: the module header) [FK_POLISH_MERGE_Q_MAX; default 0.0] |
| `--realign-topch` | `2` | realign: > 0 = before every loop and every round each cluster is realigned to its own median, only its N largest channels voting (Klusters' Realign top-ch; N >= the channel count = all of them), and every pass reads the windows at that alignment. 0 = the stored alignment, as before [FK_POLISH_REALIGN_TOPCH; default 2] |
| `--realign-maxlag` | `3` | realign: furthest a spike is moved from its stored position (samples) [FK_POLISH_REALIGN_MAXLAG; default 3] |
| `--realign-min` | `20` | realign: smallest cluster that is realigned (smaller ones stay as stored) [FK_POLISH_REALIGN_MIN; default 20] |
| `--jobs` | `1` | worker processes that find the islands, and as many threads that judge them and score the merge's pairs (1 = none, 0 = one per core); the labels do not depend on it [FK_POLISH_JOBS; default 1] |
| `--cos` | `0.5` | template cosine a pair needs to be a candidate (islands and merge) [FK_POLISH_COS; default 0.5] |
| `--tpl-cap` | `1000` | spikes per cluster used for a median template and its tails [FK_POLISH_TPL_CAP; default 1000] |
| `--hybrid-pcs` | `3` | features: standard-basis components per channel in the raw block of the hybrid space [FK_POLISH_HYBRID_PCS; default 3] |
| `--hybrid-scale` | `2.0` | features: weight of the raw block (the hybrid-search winner's 2.0) [FK_POLISH_HYBRID_SCALE; default 2.0] |
| `--seed` | `0` | random seed (subsamples, t-SNE runs, rkk) [FK_POLISH_SEED; default 0] |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_polish) |
### `fiber-polish-pca`

`fiber-polish` with its island finder swapped (0.79.0).  The loops, the top-channel realign, the move rule
of an island (its median must fit the target's ISLAND_MARGIN better than its parent's), the reverse-strip
merge, the residue cluster and every `FK_POLISH_*` knob are fiber-polish's own; `LEAF` and `ISLAND_RUNS`
(the t-SNE finder's) are not read.  The islands of each cluster of at least ISLAND_MIN_CLU spikes come from:
leaves of at most PCA_LEAF spikes (median bisection on the cluster's first two PCs; 0 = the whole
cluster); a LOCAL PCA fitted on each leaf alone, PCA_PCS components per channel, each channel's waveform
block separately (Klusters' per-channel PCA), on the raw windows at the current realignment
(`--pca-space raw`) or the clu method's `.spk` (`method`); rkk (fiber-session's, one starting K = PCA_K)
on those features.  Every rkk cluster of at least ISLAND_MIN spikes but the leaf's largest is an island;
rkk's noise cluster stays with the parent.  No `[consensus]` extra.  Writes `.<in>_polish_pca` and its
residue record.  The rkk is pure Python (~0.8 s per 2000-spike leaf of 8 channels), hence the leaves.
`--pca-finder tsne` (0.81.0) clusters the same local space with fiber-polish's resampled t-SNE consensus
(leaves of LEAF, ISLAND_RUNS runs; needs `fiber-kit[consensus]`): fiber-polish's own t-SNE runs on the
session feature space, where the largest channel sets most of the distance, and here every channel's
components are z-scored to equal weight.  `--pca-min-snr` leaves out of a leaf's PCA the channels on which
its median stays below that many noise SDs.  The island pass logs why the islands that did not move stayed.
Measured once (claude/polish-pca-first-test-2026-11-30 and its follow-up); the defaults are untuned.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fiber_session` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--gt-clu` | `""` | curated .clu path: score every stage against it (nothing is fitted to it) |
| `--loops` | `2` | strip -> pool -> rkk rounds (0 = skip; rounds 3-5 moved `good` <= 0.5 pt) [FK_POLISH_LOOPS; default 2] |
| `--strip-k-on` | `3.0` | strip: robust-tail multiplier of the on-channel residual (0 = term off) [FK_POLISH_STRIP_K_ON; default 3.0] |
| `--strip-k-off` | `3.0` | strip: robust-tail multiplier of the off-channel residual (0 = term off) [FK_POLISH_STRIP_K_OFF; default 3.0] |
| `--strip-min` | `100` | strip: smallest cluster that is stripped [FK_POLISH_STRIP_MIN; default 100] |
| `--core-cut` | `0` | strip: 0 = the residual strip alone, 1 = Klusters' core cut as well (a spike either of them parks is parked), 2 = the core cut in its place [FK_POLISH_CORE_CUT; default 0] |
| `--cc-min` | `200` | strip: smallest cluster the core cut runs on [FK_POLISH_CC_MIN; default 200] |
| `--cc-max` | `40000` | strip: most spikes of a cluster the core cut orders (above it an even subset) [FK_POLISH_CC_MAX; default 40000] |
| `--pool-max` | `50` | pool: clusters below this many spikes join the pool whole [FK_POLISH_POOL_MAX; default 50] |
| `--pool-min` | `50` | pool: smallest cluster the pool rkk may create (smaller -> the residue cluster) [FK_POLISH_POOL_MIN; default 50] |
| `--pool-k` | `50` | pool: starting cluster count of the full-dimensional rkk [FK_POLISH_POOL_K; default 50] |
| `--pool-cap` | `30000` | pool: most spikes the rkk is run on (the rest go to the residue cluster) [FK_POLISH_POOL_CAP; default 30000] |
| `--rounds` | `2` | island -> merge rounds (0 = skip both) [FK_POLISH_ROUNDS; default 2] |
| `--island` | `1` | 1 = run the island pass (local PCA + rkk or t-SNE), 0 = merge only [FK_POLISH_ISLAND; default 1] |
| `--leaf` | `300` | islands, PCA_FINDER tsne: most spikes per t-SNE leaf (rkk: PCA_LEAF) [FK_POLISH_LEAF; default 300] |
| `--island-runs` | `8` | islands, PCA_FINDER tsne: resampled t-SNE runs per leaf [FK_POLISH_ISLAND_RUNS; default 8] |
| `--island-min` | `10` | islands: smallest rkk cluster / t-SNE community treated as an island [FK_POLISH_ISLAND_MIN; default 10] |
| `--island-min-clu` | `60` | islands: smallest cluster (and leaf) that is clustered [FK_POLISH_ISLAND_MIN_CLU; default 60] |
| `--island-margin` | `0.5` | islands: move only if residual to the target < MARGIN x residual to the parent [FK_POLISH_ISLAND_MARGIN; default 0.5] |
| `--merge` | `1` | 1 = run the reverse-strip merge, 0 = islands only [FK_POLISH_MERGE; default 1] |
| `--merge-thr` | `0.7` | merge: min share of each cluster that survives the other's strip (0.3 collapses a sort) [FK_POLISH_MERGE_THR; default 0.7] |
| `--merge-min` | `50` | merge: smallest cluster that takes part [FK_POLISH_MERGE_MIN; default 50] |
| `--merge-q` | `-1.0` | merge: quality guard -- a union is refused when its quality value (Klusters' quality dot, on the raw windows) exceeds the worse of its two parts' by more than this (0 = no worse than the worse part; -1 = no guard) [FK_POLISH_MERGE_Q; default -1.0] |
| `--merge-q-max` | `0.0` | merge: quality bound -- a union whose quality value exceeds this is refused (0 = no bound; 0.2 moved purity by 0.2 pt on 0312 g8: the module header) [FK_POLISH_MERGE_Q_MAX; default 0.0] |
| `--realign-topch` | `2` | realign: > 0 = before every loop and every round each cluster is realigned to its own median, only its N largest channels voting (Klusters' Realign top-ch; N >= the channel count = all of them), and every pass reads the windows at that alignment.  0 = the stored alignment, as before [FK_POLISH_REALIGN_TOPCH; default 2] |
| `--realign-maxlag` | `3` | realign: furthest a spike is moved from its stored position (samples) [FK_POLISH_REALIGN_MAXLAG; default 3] |
| `--realign-min` | `20` | realign: smallest cluster that is realigned (smaller ones stay as stored) [FK_POLISH_REALIGN_MIN; default 20] |
| `--jobs` | `1` | worker processes that find the islands, and as many threads that judge them and score the merge's pairs (1 = none, 0 = one per core); the labels do not depend on it [FK_POLISH_JOBS; default 1] |
| `--cos` | `0.5` | template cosine a pair needs to be a candidate (islands and merge) [FK_POLISH_COS; default 0.5] |
| `--tpl-cap` | `1000` | spikes per cluster used for a median template and its tails [FK_POLISH_TPL_CAP; default 1000] |
| `--hybrid-pcs` | `3` | features: standard-basis components per channel in the raw block of the hybrid space [FK_POLISH_HYBRID_PCS; default 3] |
| `--hybrid-scale` | `2.0` | features: weight of the raw block (the hybrid-search winner's 2.0) [FK_POLISH_HYBRID_SCALE; default 2.0] |
| `--seed` | `0` | random seed (subsamples, rkk, t-SNE runs) [FK_POLISH_SEED; default 0] |
| `--pca-finder` | `rkk` | islands: what clusters each leaf's local PCA space -- rkk, or tsne (fiber-polish's resampled t-SNE consensus; needs the [consensus] extra) [FK_POLISH_PCA_FINDER; default rkk] |
| `--pca-min-snr` | `0.0` | islands: a channel whose leaf median peaks below this many noise SDs (robust SD of the leaf's residuals on it) is left out of the local PCA (0 = every channel) [FK_POLISH_PCA_MIN_SNR; default 0.0] |
| `--pca-pcs` | `2` | islands: local principal components per channel [FK_POLISH_PCA_PCS; default 2] |
| `--pca-k` | `8` | islands, PCA_FINDER rkk: starting cluster count of each leaf's rkk [FK_POLISH_PCA_K; default 8] |
| `--pca-leaf` | `2000` | islands, PCA_FINDER rkk: most spikes per leaf (0 = the whole cluster; the rkk is slow above a few thousand) [FK_POLISH_PCA_LEAF; default 2000] |
| `--pca-space` | `raw` | islands: windows the local PCA is fitted on: raw (.spk.standard) or method (the clu method's .spk) [FK_POLISH_PCA_SPACE; default raw] |
| `--pca-fit-cap` | `5000` | islands: most spikes of a leaf each channel's PCA is fitted on (every spike is projected) [FK_POLISH_PCA_FIT_CAP; default 5000] |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_polish_pca) |
### `fiber-bench`

Run, score and compare pipeline-parameter variants under a config hash.  Sub-commands `run` (the config's
plan up to `--upto`, one run per `--set`/`--grid`/`--sweep` variant, every clustering step's output tagged
`<out>_<hash>`; fiber-session's in-place realign forced off), `score` (truth metrics per truth unit, typed
pyramidal / interneuron, and truth-free per-cluster measures), `report` (HTML) and `list`.  See
[bench.md](bench.md).

Positional: `cmd`

| flag | default | description |
|---|---|---|
### `fiber-tune`

Search a plan's knobs against a ground truth on a subset of chunks, then confirm the best.  Sub-commands
`search` (coordinate search over the knob groups of a spec file, each trial a `fiber-bench run` of the plan
up to `score_at` on the spec's `chunks`, in-place realign steps left out, scored on the truth), `confirm`
(the best configurations again with the FULL plan, realign included, each in a private workspace with
its own copy of the .res/.spk/.fet), `show` and `rescore` (every recorded trial scored again from its
stored .clu, nothing re-run).  Writes `fk-bench/tune/<name>/` (trials, summary,
`best.yaml`).  Example spec: `plans/tune/exp-search.yaml`.  See [bench.md](bench.md#fiber-tune).

Positional: `cmd`

| flag | default | description |
|---|---|---|
### `fiber-profile`

Sample a command, or a job that is already running, with py-spy -- the `ProcessPoolExecutor` workers
included -- and summarize where the time goes.  Sub-commands `record` (`fiber-profile record [options] --
CMD ...`, or `--pid PID --duration SEC`; writes `<name>-<time>.raw` (collapsed stacks, opens in
speedscope), `.json` (wall, CPU, peak RSS, versions) and `.txt`) and `summary` (the report again from a
`.raw`: processes and worker balance; time spent importing, waiting, pickling and computing; computing by
package and by function; the fiber-kit functions that include the most time).  In a plan run,
`FK_PROFILE=<dir>` profiles every step.  See [profiling.md](profiling.md).

Positional: `cmd`, `raw`

| flag | default | description |
|---|---|---|
| `--out` | `fk-profile` | record: output directory (default ./fk-profile) |
| `--name` | — | record: file name stem (default the command's name); a time stamp is appended |
| `--rate` | `100` | samples per second (default 100) |
| `--native` | flag (off) | record: include C/C++/Cython frames |
| `--gil` | flag (off) | record: only samples holding the GIL |
| `--idle` | flag (off) | record: include idle threads |
| `--nonblocking` | flag (off) | record: do not pause the process to sample (less overhead, less exact) |
| `--pid` | — | record: attach to a running process |
| `--duration` | — | record --pid: seconds to sample |
| `--top` | `15` | rows per table (default 15) |
| `--json` | flag (off) | summary: print the numbers as JSON |
### `fiber-footprint`

Each unit's average waveform on every channel of the probe (all spike groups), so a unit sorted on one
shank shows what it puts on the others: averaging n spikes lowers the noise by sqrt(n), and the far
field of a large cell, or of one between two shanks, becomes measurable.  Co-firing is taken out twice:
on each group's channels only the unit's spikes with no other detection of that group within
`--isolate-ms` are used (same-time detections, within `--same-ms`, are the unit itself and are kept),
and the average at `--shift-ms` before and after is subtracted.  A channel carries the unit when the
peak-to-peak of the footprint exceeds `--k` times a noise level from random times.  Writes
`<base>.footprint.<method>.<group>[.<stage>].npz` (A, C, F per unit and channel) and `.tsv` (peak channel,
control fraction, groups with signal, `two_shank`).  Limits: co-firing of undetected cells, and a cell
firing within `--same-ms` of the unit, stay in the average.  See [footprint.md](footprint.md).

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` | `""` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--res-variant` | `""` | pin the .res variant ('' = the shared .res) |
| `--signal` | `""` | the filtered recording (default <base>.fil) |
| `--units` | `""` | comma-separated cluster ids (default every cluster > 1) |
| `--max-spikes` | `5000` | spikes per unit, drawn at random (default 5000) |
| `--nsamp` | — | window length (default the group's nSamples) |
| `--peak` | — | peak index in the window (default the group's) |
| `--shift-ms` | `5.0` | control shift: the average at t -/+ this is subtracted (default 5 ms) |
| `--k` | `3.0` | a channel carries the unit if ptp(F) > k x the noise ptp (default 3) |
| `--null-reps` | `3` | random-time noise draws per unit (median; default 3) |
| `--isolate-ms` | `1.3` | per group, use only the unit's spikes with no other detection of that group within +-this (default 1.3 ms, about one window; 0 = off) |
| `--same-ms` | `0.2` | a detection this close is the same spike, not a neighbor (default 0.2 ms) |
| `--all-channels` | flag (off) | read every channel, not only the spike groups' |
| `--seed` | `0` |  |
| `--out` | `""` | output stem (default <base>.footprint.<method>.<group>[.<stage>]) |
### `fiber-gt-review`

Lists where a sort (`--clu-stage`) and a curated ground truth disagree, with waveform (roll-cosine of the raw templates) and refractory (cross-refractory ratio) evidence for which one is wrong: curated units that violate their own refractory period, sort clusters holding two curated units or curator-noise spikes, and curated units split over sort clusters.  Writes `<base>.gtreview.<group>.<stage>.tsv` and a review `.clu` (`<stage>_gtreview`) with every listed spike set as a cluster.  See [bench.md](bench.md#reviewing-the-ground-truth-fiber-gt-review).

Positional: `session`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` | `stderiv_C5_D34` | method token of the sort's .clu |
| `--clu-stage` | — | stage tag of the sort to compare (e.g. exp_psame) |
| `--gt-clu` | — | curated .clu |
| `--gt-res` | — | its .res |
| `--gt-units` | `""` | curated units (default every unit > 1) |
| `--gt-exclude` | `""` | units to leave out |
| `--gt-tol` | `5` | spike match tolerance (samples) |
| `--min-n` | `50` | spikes a set needs to be listed |
| `--frac` | `0.1` | ... and this share of its sort cluster |
| `--spk-variant` | `standard` | waveforms for the cosine (default raw standard) |
| `--no-clu` | flag (off) | do not write the review .clu |
### `fiber-envelope`

Collision-robust per-unit variance envelope sigma(t,c) (noise floor from off-spike windows + amplitude + jitter + robust excess) and near-collision detection: flags spikes carrying a second, non-coincident spike inside the window, explains each with another unit's template at a non-circular shift, and writes the per-unit `.env` table (with the cell layer: amplitude-dependent shape, adaptation law, spike width / burst / rate), the per-spike `.nco` table and, with `--eap`, the explained partners as `.eap` membership. `--merge THETA` also merges units on envelope d' with merge inflation as a cannot-link and writes a `.envmerge` clu stage plus the per-pair evidence. See docs/methods.md, "Collision-robust envelope" and "Cell layer".

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--signal` | — | continuous filtered int16 file to read windows from (e.g. BASE.fil) |
| `--total-channels` | — | channels in the signal file (default: from the session yaml) |
| `--channels` | — | group channels, e.g. 40-47 or 40,41,... (default: session yaml) |
| `--signal-start` | `0` | absolute sample of the signal file's first row (for chunks) |
| `--space` | — | waveform space: standard \| stderiv \| stderiv_C<order> (default: the --clu-method token without its _D suffix, i.e. the clu's own space) |
| `--sdiff-pairs` | — | sdiffPairs pattern for a _C space (default: the session yaml's group entry) |
| `--res-variant` | `""` | pin the .res variant (e.g. stderiv_S3); default: resolve the shared .res like the other stages |
| `--clu-method` | `stderiv_C5_D34` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` | `""` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--pre` | `21` | core window samples before the detected trough |
| `--post` | `21` | core window samples from the trough on |
| `--margin` | `32` | extended-window margin for partners |
| `--min-n` | `50` | skip units with fewer spikes |
| `--max-per` | `3000` | spikes per unit used to FIT the envelope (all spikes are scored) |
| `--q` | `0.99` | null quantile of the bump threshold (off-spike noise windows) |
| `--out-tag` | `""` | tag for the .env/.nco tables |
| `--sr` | — | sampling rate (default: session yaml, else 32552) |
| `--merge` | — | also merge units: average linkage on envelope d' cut at THETA (7 on g6), with merge inflation as a cannot-link; writes a new .clu stage + .envmerge table |
| `--infl-thr` | `0.1` | merge inflation above which a pair cannot be merged (default 0.1) |
| `--type-veto` | flag (off) | never merge a narrow- with a broad-spiking unit (off by default: on g6 fiber_session fragments the per-fragment width is too noisy and the veto cost 0.11 ARI) |
| `--refrac-ms` | `1.5` | refractory cannot-link for --merge: two units whose trains coincide within (0.6, REFRAC] ms at chance are two neurons (power-aware; 0 = off; default 1.5) |
| `--refrac-min-exp` | `3.0` | coincidences that must be expected before the refractory test may veto (default 3) |
| `--merge-tag` | — | stage tag of the merged .clu (default: <clu-stage>.envmerge) |
| `--eap` | flag (off) | write explained near collisions as .eap membership on the analyzed --clu-stage (Klusters' collision ring) |
### `fiber-consensus`

Resampled-t-SNE consensus over a neighborhood of similar clusters (the ones a curator would lasso together): many t-SNE runs of random subsets in the stage's `.fet` space, Louvain communities on the co-neighbour probability, communities joined into cells by the envelope merge, and a QUARANTINE cluster for spikes that carry a near collision or sit on the rim of their cell's 2-D cloud with a deviant waveform (cell switching opt-in), with a per-spike reason table (`.qrn`). Needs the `consensus` extra (openTSNE, networkx). See docs/methods.md, "Resampled t-SNE consensus and quarantine".

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--signal` | — | continuous filtered int16 file (e.g. BASE.fil) |
| `--total-channels` | — | channels in the signal file (default: session yaml) |
| `--channels` | — | group channels, e.g. 40-47 (default: session yaml) |
| `--signal-start` | `0` | absolute sample of the signal's first row |
| `--space` | — | waveform space for the envelope (default: --clu-method's) |
| `--sdiff-pairs` | — | sdiffPairs for a _C space (default: session yaml) |
| `--clu-method` (`--method`) | `stderiv_C5_D34` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `""` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path, overriding --clu-method/--clu-stage |
| `--fet-variant` | — | variant of the .fet to embed (default: --clu-method) |
| `--units` | — | comma-separated units to study together (repeat with ';' for several groups); default: every envelope d' neighborhood |
| `--sr` | — |  |
| `--tsne-backend` | `auto` | FK_CONSENSUS_TSNE_BACKEND. auto (default) = RAPIDS cuML on the GPU when importable, else openTSNE on the CPU; the runs then go serially on the one device instead of the worker pool — choices: `auto`, `opentsne`, `cuml` |
| `--quarantine-only` | `0` | 1 = clean, do not merge: kept spikes keep their input labels, quarantined spikes go to noise (1); the .clc/.clp hierarchy is carried; island / rim clusters are written to a <tag>_qreview stage for review. For use right after fiber-session, before intrachunk and the linkers [FK_CONSENSUS_QUARANTINE_ONLY; default 0] |
| `--res-variant` | `""` | pin the .res variant (e.g. stderiv_S3); '' = resolve the shared .res the way fiber-session and the other stages do [FK_CONSENSUS_RES_VARIANT; default ] |
| `--fet-hybrid` | `0` | 1 = embed a HYBRID feature space: the --fet-variant block plus --hybrid-fet-variant's, each z-scored per column and weighted to carry the same variance (fiber-session's FK_SESSION_FEAT_HYBRID, one stage later and at the .fet level instead of the waveform's) [FK_CONSENSUS_FET_HYBRID; default 0] |
| `--hybrid-fet-variant` | `standard` | variant of the .fet stacked beside --fet-variant under --fet-hybrid 1; 'standard' falls back to the canonical <base>.fet.<elec> when no .fet.standard is staged [FK_CONSENSUS_HYBRID_FET_VARIANT; default standard] |
| `--hybrid-scale` | `1.0` | weight of the appended block relative to the first after the two are put on equal total variance (1 = equal; <1 clustering-space-led, >1 appended-led; the square is the variance share), as FK_SESSION_HYBRID_SCALE weights fiber-session's raw block [FK_CONSENSUS_HYBRID_SCALE; default 1.0] |
| `--hybrid-pcs` | `0` | components per channel kept from the appended block (0 = all), as FK_SESSION_HYBRID_PCS trims fiber-session's raw block [FK_CONSENSUS_HYBRID_PCS; default 0] |
| `--fet-drop-time` | `auto` | drop the .fet's last column -- the spike TIME Klusters requires there, and the one KlustaKwik's useFeatures masks off -- before embedding: auto = only under --fet-hybrid (two blocks would carry two time ramps), 1 = always, 0 = never (what every run before 0.67.26 did, a z-scored coordinate worth 1/d of the variance whatever the chunk length). Only a column that is non-decreasing over the whole .fet is dropped, so a .fet with no time column (fiber-decollide's) keeps every component [FK_CONSENSUS_FET_DROP_TIME; default auto] |
| `--neighbourhood-theta` | `12.0` | envelope d' cut for automatic neighbourhoods (ignored with --units) [FK_CONSENSUS_NEIGHBOURHOOD_THETA; default 12.0] |
| `--max-spikes` | `0` | re-cut a neighborhood holding more spikes at a lower d' until it fits (0 = no cap; a cap costs completeness: it splits confusable cells apart) [FK_CONSENSUS_MAX_SPIKES; default 0] |
| `--runs` | `40` | resampled t-SNE runs [FK_CONSENSUS_RUNS; default 40] |
| `--frac` | `0.7` | fraction of the neighborhood's spikes in each run [FK_CONSENSUS_FRAC; default 0.7] |
| `--k` | `15` | 2-D neighbors per spike [FK_CONSENSUS_K; default 15] |
| `--perplexity` | `30.0` | t-SNE perplexity (runs and watershed maps) [FK_CONSENSUS_PERPLEXITY; default 30.0] |
| `--tsne-ee-iter` | `250` | t-SNE early-exaggeration iterations per run (openTSNE 250) [FK_CONSENSUS_TSNE_EE_ITER; default 250] |
| `--tsne-iter` | `500` | t-SNE main-phase iterations per run (openTSNE 500; 250 measured to give the same consensus at 1.8x the speed) [FK_CONSENSUS_TSNE_ITER; default 500] |
| `--theta-cell` | `7.0` | envelope d' cut joining communities into cells [FK_CONSENSUS_THETA_CELL; default 7.0] |
| `--refrac-ms` | `1.5` | refractory cannot-link in the cell merge: communities whose trains coincide within (0.6, REFRAC] ms at chance are two neurons (power-aware; 0 = off) [FK_CONSENSUS_REFRAC_MS; default 1.5] |
| `--refrac-min-exp` | `3.0` | coincidences that must be expected before the refractory test may veto [FK_CONSENSUS_REFRAC_MIN_EXP; default 3.0] |
| `--switch-thr` | `0.3` | cell-switch rate that quarantines a spike [FK_CONSENSUS_SWITCH_THR; default 0.3] |
| `--perim-thr` | `0.8` | average 2-D radial rank within the cell (0 center, 1 rim) for the perimeter rule [FK_CONSENSUS_PERIM_THR; default 0.8] |
| `--dev-z` | `2.0` | robust z of residual energy or bump score (within the cell) for the perimeter rule [FK_CONSENSUS_DEV_Z; default 2.0] |
| `--rules` | `collision,perimeter` | quarantine criteria, any of: switch, collision, perimeter (switch is off by default: 0.13-0.22 precision where a neighborhood's cells are close) [FK_CONSENSUS_RULES; default collision,perimeter] |
| `--ws-runs` | `5` | full t-SNE maps voting the watershed category; 0 = no categories, one quarantine cluster per neighborhood [FK_CONSENSUS_WS_RUNS; default 5] |
| `--ws-grid` | `256` | KDE grid side for the watershed basins [FK_CONSENSUS_WS_GRID; default 256] |
| `--ws-island` | `0.5` | quarantined fraction that makes a basin an island [FK_CONSENSUS_WS_ISLAND; default 0.5] |
| `--window` | `""` | restrict to spikes in START,END minutes of the signal ('' = the whole signal) [FK_CONSENSUS_WINDOW; default ] |
| `--chunk-min` | — | process the sort chunk by chunk, this many minutes each (unset = FK_SESSION_CHUNK_MIN or 12, fiber-session's chunking; 0 = the whole window at once) [FK_CONSENSUS_CHUNK_MIN; default None] |
| `--keep-ids` | `1` | 1 = a cell keeps the id of the input unit holding most of its kept spikes (so a linked sort stays linked); 0 = every cell gets a fresh id [FK_CONSENSUS_KEEP_IDS; default 1] |
| `--min-spikes` | `300` | skip a neighborhood with fewer spikes in the chunk (t-SNE at perplexity 30 needs a few hundred) [FK_CONSENSUS_MIN_SPIKES; default 300] |
| `--workers` | `0` | parallel processes for the independent t-SNE runs and watershed maps (0 = every core, 1 = serial); results do not depend on it [FK_CONSENSUS_WORKERS; default 0] |
| `--jobs` | `1` | openTSNE threads inside each run (keep 1 when workers > 1) [FK_CONSENSUS_JOBS; default 1] |
| `--seed` | `0` | seed for subsampling, initialization and Louvain [FK_CONSENSUS_SEED; default 0] |
| `--out-tag` (`--out`) | — | stage tag of the output .clu (default: <clu-stage>.consensus) |
### `fiber-calibrate`

Learn the variance/energy envelope of a curated group's single units and write an .npz budget for `fiber-defrag --var-budget`.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--clu-method` | `stderiv` | feature space before the group (default stderiv) |
| `--clu-stage` (`--variant`) | `""` | curated fiber stage tag after the group (default none) |
| `--in-clu` | — | explicit curated .clu path (overrides --clu-method/--variant) |
| `--n-pc` | `10` | number of PCs for the feature space (default 10) |
| `--min-cluster` | `60` | ignore curated units below this many spikes |
| `--floor` | flag (off) | set allowance to the confusable-pair merged-variance floor (tighter, recommended) |
| `--cos-thr` | `0.85` | candidate cosine for the confusable-pair gate |
| `--warp-max` | `0.06` | width gate for the confusable-pair gate |
| `--out` | — | output .npz (default '<base>.calib.<group>.npz') |
### `fiber-validate-merges`

Full-session evidence for proposed same-neuron merges; reads <session>.yaml for sr.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--sr` | — | override: sampling rate |
| `--cand` | — | candidates tsv (default <base>.merge_candidates.<group>.tsv) |
### `fiber-ccg`

Refractory QC for a group's clustering: per-cluster ISI-violation fraction, and the cluster pairs whose refractory cross-correlogram shows a dip (merge-consistent).

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--clu-method` | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--variant`) | `refine` | post-fiber stage tag at the end of the .clu name |
| `--in-clu` | — | explicit .clu path |
| `--refrac-ms` | `1.5` | refractory window (ms, default 1.5) |
| `--censor-ms` | `0.3` | duplicate censor band (ms, default 0.3) |
| `--thr` | `0.3` | ratio at/below which a pair shows a dip |
| `--min-exp` | `5.0` | min expected coincidences to have power |
| `--min-cluster` | `40` | ignore clusters smaller than this |
| `--top` | `15` | how many merge-consistent pairs to list |
### `fiber-template`

Linked per-unit median templates along time or energy: one `.wtf` per variant, indexed by the
`.wti`.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--variants` | — | spk variants to template, e.g. standard stderiv_C5_D34 |
| `--clu-variant` | — | variant of the units .clu |
| `--clu-tag` | `""` | tag/stage of the units .clu |
| `--out-tag` | `""` | stage tag for the written .wtf/.wti |
| `--links` | `['drift']` | template link axes to generate (default: drift) — choices: `drift`, `adapt` |
| `--nsamp` | — |  |
| `--nchan` | — |  |
| `--sr` | `32552.0` |  |
| `--chunk-min` | — | drift chunk duration in minutes |
| `--n-chunks` | — | drift: fixed number of chunks (default 6; with --eap 12-minute chunks instead) |
| `--n-energy` | `5` | adapt: number of energy bins |
| `--energy-variant` | — | variant whose energy defines the adapt bins (default: standard if present, else the first) |
| `--max-per` | `800` |  |
| `--units` | — | restrict to these ids (clu ids, or .eap class columns with --eap) |
| `--eap` | flag (off) | membership from the .eap matrix (class = column, offset-aligned), not the .clu; the stable class id is stamped into .wti |

## Pipeline runner, plans & tooling

### `fiber-plan-edit`

*(parameters not introspectable: SystemExit; run `fiber-plan-edit -h`)*

Positional: `plans`

| flag | default | description |
|---|---|---|
| `--strict` | flag (off) | treat warnings as failures (CI gate) |
| `-q` (`--quiet`) | flag (off) | print only failures |
### `fiber-plan-lint`

Statically check plan files, or a `fiber-kit.yaml` with a `pipeline:` section: stage names (against
`fiber_kit/stages.py`), tag wiring, cycles and, against the stage modules themselves, unknown or
mistyped `params` flags.  Exits 1 on errors; with `--strict` also on warnings.

Positional: `plans`

| flag | default | description |
|---|---|---|
| `--strict` | flag (off) | treat warnings as failures (CI gate) |
| `-q` (`--quiet`) | flag (off) | print only failures |
### `fiber-config-edit`

Qt form editor for a `fiber-kit.yaml`: the file's sections as drop-downs, typed fields, off knobs
greyed, each knob's comment in a help pane on hover.  It saves losslessly: only the edited values
change.

### `ndm_fiber-kit`

The NDManager plugin entry: `ndm_fiber-kit <session>.yaml [<group>] [stages...]` runs
`fiber-pipeline` on one group, or on every spike group of the session when none is given.
`--ndm-version` prints the protocol (2) and the format versions.

A spike group **already sorted is skipped** unless flagged for overwrite: sorted means every `.clu`
its plan writes is there and the newest of them is newer than the group's `.res` (so a group detected again is sorted
again, and so is one whose plan gained a step). **`overwrite: yes`** (or `--overwrite`, or
`FK_OVERWRITE=1`) sorts it again, and so does neurosuite-3's `ndm_start` when it runs the step again
on purpose (its parameters changed, or `NDM_RERUN=1`: `NDM_OVERWRITE=1`); a stage list on the command
line always runs.

Over every group, a group that fails is **logged and skipped**: a warning names it, its error is in
the log above, `<session>.fiber-kit.failed.tsv` lists the failed groups (removed by a run with
none), and the run ends well, so the pipeline goes on; only a run in which every group failed
fails. Under neurosuite-3's `ndm_start` (which sets `NDM_PARTLY_DONE=13`) a run with some groups
failed exits 13, *partly done*: the steps after it run on the sorted groups, the step is not
recorded as done, and the next run of the pipeline runs it again -- the sorted groups skipped, the
failed ones sorted. A group with no spikes or fewer than `FK_GROUP_MIN_SPIKES` (400) is not sorted: no stage
runs, and every plan step's out `.clu` is written with all its spikes in the noise cluster (0).
Inside a sort, a chunk too sparse for fiber-session (under twice `--min-group`) takes the
clusters of the nearest sorted chunk on each side as templates; when every chunk is that sparse,
the group is sorted as one chunk.

Its parameters (`programs:` entry `ndm_fiber-kit`, or a pipeline node's own values,
`$NDM_NODE_PARAMS`, which win) include the session's config: **`profile`** (`base`, `exp`,
`best`, `klusters`, or a path) writes that profile, with **`profileOverrides`**
(`FK_A=1; FK_B=x`) applied, as **`profileFile`** (default `fiber-kit.yaml` beside the session
file), and the run reads it (`$FK_CONFIG`). The file starts with a `# managed-by: ndm_fiber-kit`
header recording the profile, the overrides and a digest of the rest. **`profileUpdate`**:
`auto` (default) rewrites it when the profile, the overrides or the fiber-kit release changed and
keeps a file edited by hand (or not written by the plugin), with a warning; `force` always
rewrites; `never` only writes a missing one. An empty `profile` writes nothing:
`./fiber-kit.yaml` is read if present, as before. A pipeline round can give its own profile and
file (a node with `profile: exp`, `profileFile: fiber-kit-r2.yaml`). The session may be a
signal base (`rat01-es1`, the recording with round 1's units subtracted), as neurosuite-3's
`ndm_start` runs it.

### `fk`

Plan steps by name, and the config profiles.  `fk list` prints the steps of the plan `fiber-pipeline` would run (`--plan`, else the `pipeline:` section of `$FK_CONFIG` / `./fiber-kit.yaml`) with their unique ids (`<stage>-<k>`, the k-th run of that stage) and `name:` aliases; `fk run <elec>` runs the whole plan (as `fiber-pipeline <elec>`: the canonical stages when there is no plan), and `fk run <elec> <step>...` / `--from` / `--to` run chosen steps (`fiber-pipeline <elec> --plan P --step ...`).  `fk list profiles` (the same as `fk list config`) lists the shipped config profiles with their descriptions (`base` fiber-kit.yaml, `exp` fiber-kit-exp.yaml, `best` fiber-kit-best.yaml -- the tuned one, `klusters` and `klusters-manifold` for Klusters) and which one `./fiber-kit.yaml` is; `fk set config --profile <name>` writes one as `./fiber-kit.yaml` in the working directory (refuses to overwrite without `--force`; a profile is its short name, its file name or a path).  `fk run <elec> --profile <name>` / `--config <file>` run with that config instead of the session folder's fiber-kit.yaml.  `fk install klusters-plugin` installs the Klusters plugin descriptor (`fiber-kit-recluster`: a `recluster` plugin that runs the plan on the selected clusters' sub-session).  `fk run <elec> --session <base> --final-clu <path>` runs the plan on a session named by its base path (a sub-session) and copies the run's final `.clu` (with its `.clc`/`.clp`) to `<path>`; `fk subsession export|clean` writes / removes a sub-session: the spikes of chosen clusters as a session of their own (see [pipeline.md](pipeline.md#reclustering-a-selection-sub-sessions)).  `fk ls` lists the stages of each group (spikes, clusters, hierarchy, reports, age, the curated sort); `fk copy OLD NEW` copies a stage's .clu/.clc/.clp (with its .cli, .cur and per-row files) under a new stage name; `fk diff A B -g G` says how the clusters of stage A became those of B (kept, merged, split, to noise; ARI); `fk clean TAG...` deletes a stage's files after asking (the curated sort only with --force); `fk upgrade [FILE...]` rewrites the .npz files fiber-kit wrote before 0.156.0 that hold pickles (Python objects) without them, keeping each original as FILE.pickled ([files.md](files.md#no-pickles-in-a-npz)).  `fk status G` shows each plan step of group G as done, stale (its input is newer) or missing; `fk knob NAME...` what a knob does, its value in each profile, the environment and this folder's config, and the code that reads it; `fk doctor` checks the installation and `fk version` reports the versions.  fk keeps the shared command-line lexicon of [cli-lexicon](https://github.com/Gravios/cli-lexicon) (fk, ndm, fdlc, mufasa): `fk list steps|profiles|stages|knobs|groups`, `--json` on every listing, status, doctor and version, `-s` for `--session`; `fk set config` takes `--profile` (no `-p`).  Every stage also runs as `fk <stage> ...` (`fk autosort ...` = `fiber-autosort ...`; fk's own subcommands win, so the stage fiber-clean is `fk fiber-clean`), and `fk help [topic]` lists them or prints one's help.  `fk install completion` installs tab completion for fk and every fiber-* command (`fk completion bash|zsh|powershell` prints it: `eval "$(fk completion bash)"`; PowerShell on Windows); see [pipeline.md](pipeline.md#step-names).  See [pipeline.md](pipeline.md#step-names) and [config.md](config.md).

Positional: `cmd`

| flag | default | description |
|---|---|---|
### `fiber-kit-init`

Write a shipped config profile (`--profile base|exp|best`, or a path) into the current directory as fiber-kit.yaml -- the same as `fk set config`; `--list` lists the profiles as `fk list config` does.

| flag | default | description |
|---|---|---|
| `-p` (`--profile`) | — | profile: base (fiber-kit.yaml), exp (fiber-kit-exp.yaml), best (fiber-kit-best.yaml), klusters (fiber-kit-klusters.yaml), klusters-manifold (fiber-kit-klusters-manifold.yaml), rounds (fiber-kit-rounds.yaml), cluster (fiber-kit-cluster.yaml), cluster-morpho (fiber-kit-cluster-morpho.yaml), cluster-gates (fiber-kit-cluster-gates.yaml), morpho (fiber-kit-morpho.yaml), or a path to a yaml (default: base; --exp = exp) |
| `-o` (`--output`) | — | destination path (default: <session>[-<lineage>].fk.<profile>.yaml in a session folder, else ./fiber-kit.yaml) |
| `--session` | — | the session by its base path (default: this folder's) |
| `--lineage` | `""` | cleaning codes of the recording the config is for: e, es1, ... |
| `--name` | — | the config's name in its file name (default: the profile's) |
| `-f` (`--force`) | flag (off) | overwrite the destination if it already exists |
| `--exp` | flag (off) | the same as --profile exp (kept from earlier versions) |
| `--list` | flag (off) | list the profiles (as `fk list config`) and exit |
### `fiber-clu-header`

Check or repair the int32 header of `.clu` / `.clc` / `.clp` files.  The header is the number of distinct ids (a `.clp`: its number of entries).  That is what Klusters writes, and it keeps a chunk run's files (`FK_CHUNKS`) within the 0-65536 Klusters accepts.  fiber-kit 0.56.0-0.57.2 wrote the highest id + 1 instead: about 16.8 million once the reserved clusters are in the file, so Klusters refused those files.  Rewrites the 4 header bytes in place and leaves the ids alone; names that are not `<base>.<clu|clc|clp>[.<variant>].<elec>[.<tag>]`, text `.clu` files and odd sizes are skipped.  `--check` writes nothing and exits 1 when a header is off.

Positional: `files`

| flag | default | description |
|---|---|---|
| `--check` | flag (off) | report only, write nothing; exit 1 when a header is off |
### `fiber-pcatree`

The tree of local per-channel PCA spaces of a clustering, in neurosuite-3's `.pct` format
(`doc/ndmanager-plugins/formats/pct.md` there): a node per cluster per step, the basis fitted on that
cluster's spikes aligned inside it, its parents the nodes of the clusters its spikes came from.
`record` adds one plan step's nodes (`--in` -> `--out` stage tags of the `--method` `.clu`) to the `in`
stage's tree and writes `<base>.pct.<method>.<elec>.<out>`; fiber-pipeline runs it after every plan step
but fiber-rdr and fiber-realign (`FK_PCT=0` turns that off; it never stops a run).  `show` lists a tree's
nodes.  See docs/pipeline.md, "The tree of local PCA spaces".

    fiber-pcatree record SESSION ELEC --in IN_TAG --out OUT_TAG [--method M] [--action STAGE] [--step N]
    fiber-pcatree show FILE.pct

`record`: `--method` the `.clu`'s method token (default `stderiv`), `--in` the step's in stage (`''` = the
base `.clu`), `--out` its out stage (required), `--action` the stage name written as the node action
(default `fiber-step`), `--step` the step's number in its plan (default -1).

Positional: `cmd`

| flag | default | description |
|---|---|---|
### `fiber-raw-vs-stderiv`

raw .fil vs stderiv discrimination of the original fibers; reads <session>.yaml.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--sdiff-pairs` | — | override: the group's sdiffPairs pattern, which a stderiv_C<n> .spk was built with (default from YAML) |
| `--chunk-min-start` | `0.0` |  |
| `--chunk-min` | `10.0` |  |
| `--min-spikes` | `60` |  |
| `--min-group` | `200` |  |

## Visualization

### `fiber-view`

Visualize fibers: template montages, a 3-D manifold of local fiber curves, and ISI/geometry panels.

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--sdiff-pairs` | — | override: the group's sdiffPairs pattern, which a stderiv_C<n> .spk was built with (default from YAML) |
| `--in-clu` | — | sort to view (default canonical .clu) |
| `--fibers` | `top:6` | comma list of .clu cluster ids, 'top:N', or 'all' (default top:6) |
| `--mode` | `all` | choices: `templates`, `manifold`, `stats`, `all` |
| `--npos` | `80` | positions sampled along the fiber |
| `--geom` | — | a .geom/.geomchunk npz for the stats geometry track |
| `--no-dedup` | flag (off) |  |
| `--out` | — | output path or directory (default next to the session) |
| `--channels-override` | — |  |
### `fiber-view-gui`

fiber-view-gui: a standalone, rotatable bundle viewer.

*(parameters not introspectable: SystemExit; run `fiber-view-gui -h`)*



Positional: `bundles`

| flag | default | description |
|---|---|---|
### `fiber-view-tour`

Interesting-projection tour video of the fibers.

Positional: `bundles`

| flag | default | description |
|---|---|---|
| `--fibers` | `all` | comma list of bundle ids, 'top:N', or 'all' |
| `-o` (`--out`) | — | output .gif/.mp4 (default <bundles>.tour.gif) |
| `--ncomp` | `6` |  |
| `--keypoints` | `4` |  |
| `--steps` | `24` | interpolation frames per leg |
| `--fps` | `20` |  |
| `--spin` | `0.5` |  |
| `--seed` | `0` |  |
### `fiber-stochastic`  (diagnostic — not part of the sort)

Ensemble / consensus fibering by resampling.  Instead of clustering each chunk once, it draws
`--stochastic-draws` random subsamples of the chunk (fraction `--stochastic-frac`), fibers each draw with
the **ordinary per-chunk clusterer** (same `.fil` whitener + `cluster_chunk_fine` + `fiber_geom` as the
production path — it reuses that worker directly), and finds the fibers that **recur across draws** (the
consensus set).  With `--stochastic-peel-rounds > 0` it freezes the recurring fibers, removes their
spikes, and re-runs the ensemble on the residual to expose the next tier.

It writes **`<base>.fiberens.<elec>.npz`** and changes no sort output.  The file is a row-store of *every*
fiber instance from *every* draw: geometry columns match the production `.fibers.npz` (`template`, `grid`,
`dir`, `depth`, `width_ms`, `radius`, adaptation fingerprint, drift slopes, isolation) plus diagnostic
columns — `draw`, `frac`, `peel_round`, `consensus_gid`, `recovery_freq`, `match_corr`, `match_corr2`
(nearest-rival / merge-proneness) — and a per-round `peellog_*` trajectory.

| flag | default | meaning |
| --- | --- | --- |
| `--stochastic` | off | run this diagnostic instead of the normal single pass. |
| `--stochastic-draws` | `20` | resampled draws per chunk (per peel round). |
| `--stochastic-frac` | `0.8` | subsample fraction per draw. |
| `--stochastic-match-corr` | `0.95` | template corr above which two draw-fibers are the same consensus fiber. |
| `--stochastic-stable-freq` | `0.6` | recurrence fraction to call a consensus fiber stable. |
| `--stochastic-peel-rounds` | `0` | 0 = single pass; N = freeze stable fibers, peel, re-run on residual. |
| `--stochastic-link` | `average` | how draw-fibers are grouped into consensus fibers: `average` (default), `complete`, `single`. `single` chains anticorrelated sub-modes through intermediate shapes; agglomerative modes do not. |
| `--stochastic-jobs` | `1` | parallelize the independent resampling draws across N worker processes; deterministic regardless of N. |
| `--stochastic-write-clu` | flag (off) | also write a Klusters `.clu`/`.clc`/`.clp` triplet from the per-spike majority vote (`.clu` = consensus fibers, `.clc` = sub-modes/branches) for inspection in Klusters. |
| `--stochastic-clu-tag` | `fiber_stochastic` | tag for the written triplet. |
| `--stochastic-chunks` | all | restrict to these chunk indices for a quick look. |
| `--stochastic-seed` | `0` | RNG seed for the draws. |

Positional: `session`, `group`

| flag | default | description |
|---|---|---|
| `--channels` | — | override: comma-separated physical channels |
| `--ntotal` | — | override: total channels in the recording |
| `--nchan` (`--nch`) | — | override: channels in this group |
| `--nsamp` | — | override: samples per spike (default from YAML) |
| `--sr` | — | override: sampling rate |
| `--sdiff-pairs` | — | override: the group's sdiffPairs pattern, which a stderiv_C<n> .spk was built with (default from YAML) |
| `--chunk-min` (`--chunk-minutes`) | `12.0` |  |
| `--overlap-min` | `4.0` |  |
| `--min-group` | `200` | COARSE min spikes/fiber (for linking) |
| `--fine-algo` (`--fine-method`) | `rkk` | per-fiber fine clusterer: rkk (default, masked-EM KlustaKwik with per-cluster realign + BIC model selection, robust to unequal covariances), gmm (Gaussian-mixture split), fiber (fiber-kit's native cluster_chunk), none (no fine split -- keep the coarse cluster whole) — choices: `gmm`, `rkk`, `fiber`, `none` |
| `--rkk-dims` | `6` | FK_SESSION_RKK_DIMS. SVD components of the fine-split feature space handed to the rkk CEM |
| `--rkk-max` | `50` |  |
| `--rkk-realign` | flag (off) | interleave rkk (CEM) with per-cluster realignment (per-step; default on) |
| `--no-rkk-realign` | flag (on) | legacy: one parent realign + fixed features for the rkk split |
| `--rkk-realign-iters` | `2` | FK_SESSION_RKK_REALIGN_ITERS. cluster<->realign passes in the rkk realign loop (each pass re-aligns every cluster to its own median and re-runs the CEM; stops early when the cluster count no longer changes) |
| `--rkk-delete` | flag (off) | rkk (CEM) culls sub-min-group sub-clusters during the per-fiber fine split (default on) |
| `--no-rkk-delete` | flag (on) | keep small non-singular rkk sub-clusters -- session should OVER-cluster, leaving the cull to refine; use to stop session shedding fragments into the residual/artifact bin |
| `--refit-iters` | `0` | iterate {realign each fiber's spikes to their own median -> refit template -> re-apply the inclusion gate} this many extra times. Recovers true members rejected for a bad sub-sample offset and tightens the template; re-judges from the full member set each pass. 0 = single pass (original). Marginal on clean fibers; helps contamination-heavy ones. |
| `--reseed-residual-thr` | `0.0` | residual-gated reseed: after the fine split, any fiber whose median-subtracted residual/signal exceeds this is re-split (a welded pair of co-located different-shape cells scores high; ~0.35 separates welded from clean on g5). 0 = off. The re-split is kept only if it lowers the residual by --reseed-min-reduction. |
| `--reseed-min-reduction` | `0.05` | keep a residual-gated reseed only if it lowers the median-subtracted residual/signal by at least this much (a real sub-unit does; noise does not) |
| `--seed-density` | `0.0` | density-preferential coarse seeding: draw ridge seeds toward concentrated modes of the waveform space (p proportional to local_density**this) instead of a uniform stride. 0 = uniform (current); 1 = fully density-weighted; small values a gentle tilt. Concentrates the seed budget on isolated, reproducible modes (isolation, not firing rate). |
| `--coarse-dr` | `0.15` | radial band half-width (fraction of the 1-99%% whitened-radius span) for spike->seed association in the COARSE pass. Lower -> tighter amplitude bands -> more, smaller coarse fibers (amplitude-distinct cells stay separate for the fine splitter); higher -> fewer, fatter coarse groups. Default 0.15. |
| `--whiten-source` | `auto` | FK_SESSION_WHITEN_SOURCE. Where the noise whitener comes from. nst = the .nst.<variant>.<group> ndm_extractspikes writes beside the .spk: noise measured in the .spk's own transform on spike-free windows, outliers rejected (one whitener for the session). fil = per chunk, off-spike .fil baseline taken into the .spk's waveform space (fiber_stderiv.space_transform; needs the .fil, and the sdiffPairs for a _C variant). spk = per chunk, the snippets' own pre-peak samples (stationary block-Toeplitz covariance): needs neither file and follows any variant, including ones no transform describes (fiber-adlp's per-spike filtered snippets). auto (default) = nst when the .spk's .nst exists, else fil. --deconv needs the .fil either way. — choices: `auto`, `nst`, `fil`, `spk` |
| `--no-whiten` | flag (off) | cluster in the RAW mask-selected (mean-centred) feature space instead of the .fil baseline-whitened space: identity whitener, so the radial coordinate is the raw feature norm and the angular metric is raw cosine (no per-channel covariance normalization) |
| `--merge-corr` | `0.0` | consolidate fibers above this (0=off; 0.95 template / 0.90 sliding) |
| `--neigh-passes` | `0` | FK_SESSION_NEIGH_PASSES. passes of the neighborhood re-cluster (Block N): rkk over the union of a random set of 1..--neigh-k neighboring clusters (template cosine >= --neigh-cos), seeded from the current labels, adopted only when KK's penalized score improves. 0 = off. |
| `--neigh-k` | `3` | FK_SESSION_NEIGH_K. most neighbors drawn per seed cluster |
| `--neigh-cos` | `0.7` | FK_SESSION_NEIGH_COS. template cosine (masked channels, each realigned) that makes two clusters neighbors |
| `--neigh-seed` | `0` | FK_SESSION_NEIGH_SEED. seed of the neighborhood draw |
| `--resplit-passes` | `0` | iterative residual-gated re-split (em_swap on target-channel residual) + correlation merge; 0=off. Replaces the Block-A/B consolidation when >0. |
| `--resplit-residual-thr` | `0.08` | re-split only fibers whose amplitude-scaled max residual (+-8 @ RMS peak) exceeds this (~0.08 for stderiv, ~0.15 for standard waveforms) |
| `--resplit-topch` | `3` | channels fed to em_swap (top residual-variance) |
| `--resplit-min-reduction` | `0.2` | keep an em_swap split only if it cuts target-channel variance by >= this |
| `--resplit-merge-corr` | `0.99` | correlation merge threshold inside the loop |
| `--resplit-detrend-episode` | flag (off) | before each em_swap, strip the episode-position axis (the direction covarying with spikes-after minus spikes-before in a +-90 ms window) from the residual, so the split cannot cut a cell along its own temporal gradient and manufacture an asymmetric CCG |
| `--resplit-detrend-win` | `90.0` | half-window (ms) for the episode-position count |
| `--resplit-detrend-min-n` | `100` | skip the detrend below this many spikes -- the axis is a covariance estimate and is unreliable on small groups |
| `--cfiber-gate` | flag (off) | veto Block-A fragment merges whose affine-invariant cfiber shape disagrees beyond the per-chunk within-fiber null (precision gate; threshold self-calibrated at --cfiber-q) |
| `--cfiber-q` | `0.9` | quantile of the within-fiber split-half cfiber null used as the --cfiber-gate veto threshold |
| `--off-thr` | `0.0` | inter-channel-TIMING co-veto on Block-A fragment merges: refuse a footprint-correlation merge whose two fibers' RAW-template inter-channel offsets disagree by more than this (xcorr LAG samples, ~0.2-0.3; NOT the trough ~1.0). Reads .spk.standard for raw templates (stderiv timing is channel-mixed); inert if that file is absent. FK_SESSION_OFF_THR. 0 = OFF (default) |
| `--off-amp-frac` | `0.3` | channels below this fraction of the dominant peak-to-peak carry no reliable timing for --off-thr. FK_SESSION_OFF_AMP_FRAC |
| `--merge-algo` (`--merge-method`) | `template` | choices: `template`, `sliding`, `profile` |
| `--sliding-nwin` | `14` |  |
| `--profile-thr` | — | profile-merge direction-distance threshold; default = auto same-neuron floor |
| `--profile-floor-pct` | `90.0` | percentile of within-fiber-half distances used as the auto threshold |
| `--profile-min-n` | `120` | min spikes/fiber to be eligible for a profile merge (trajectory reliability) |
| `--emit-merge-candidates` | flag (off) | write proposed same-neuron merges to <base>.merge_candidates.<elec>.tsv WITHOUT merging (curation) |
| `--refrac-ms` | `0.0` | DEFAULT OFF. >0 gates each within-chunk profile-merge through a refractory cross-correlogram veto: a merge whose two trains coincide at chance level (two neurons, no dip) is blocked. Profile merges are permanent (relink/defrag only ever merge), so this stops irreversible over-merges at the source. Power-aware: ABSTAINS at low rate, only ever removes a false merge. |
| `--refrac-thr` | `0.3` | coincidence ratio above which the pair is 'two neurons' (default 0.3) |
| `--refrac-min-exp` | `5.0` | min expected coincidences for the refractory test to be powered (default 5) |
| `--refrac-censor-ms` | `0.0` | censor window (ms) dropping duplicate detections of one spike (default 0) |
| `--deadapt` | flag (off) | de-adapt (EWMA-tau) RS coarse fibers before splitting |
| `--deadapt-min-corr` | `0.2` |  |
| `--adapt-clean` | flag (off) | reject high-energy-at-short-ISI spikes on real fast adapters |
| `--adapt-z` | `3.0` |  |
| `--adapt-isi-ms` | `10.0` |  |
| `--adapt-clean-corr` | `0.4` |  |
| `--adapt-clean-snr` | `0.5` |  |
| `--adapt-taumax` | `0.5` |  |
| `--collision-flag` | flag (off) | route recoverable collisions from noise to a dedicated collision cluster |
| `--collision-gain` | `0.09` |  |
| `--collision-shift` | `8` |  |
| `--deconv` / `--no-deconv` | flag (off) | detection-anchored sub-sample template deconvolution per chunk (fiber_deconv): per-fiber deconv_agree contamination QC in .fibers and a .deconv.tsv manifest of labels, collision partners and undetected spikes. Changes no label unless --deconv-assign |
| `--deconv-assign` / `--no-deconv-assign` | flag (off) | with --deconv: move confidently attributed noise / collision-cluster spikes into their fiber as a parked child atom. Off by default: on synthetic sessions with look-alike cells its precision fell to 70-90 percent (docs/methods.md) |
| `--deconv-phases` | `4` | sub-sample phases per template (1 = whole samples) |
| `--deconv-order` | `4` | order of the VAR noise-whitening filter |
| `--deconv-refrac-ms` | `1.0` | a unit is not placed twice within this many ms |
| `--deconv-floor` | `16.0` | lowest pursuit gain (2 x log-likelihood) accepted, whatever the noise null says |
| `--deconv-null-q` | `0.995` | quantile of the off-spike first-step gain used as the stopping threshold |
| `--deconv-agree` | `0.999` | margin calibration: agreement with the clustering required among clean spikes above it |
| `--deconv-margin-min` | `10.0` | floor on the calibrated label margin (2 x log-likelihood ratio, best vs other unit) |
| `--deconv-min-n` | `30` | min spikes for a fiber to get a template |
| `--deconv-fiber-agree` | `0.95` | a fiber whose spikes the pursuit labels with an equivalent template at least this often is corroborated: the margin is calibrated on such fibers and only they receive rescues |
| `--deconv-equiv-cos` | `0.93` | fibers whose templates reach this whitened cosine (noise-corrected, best over +/-4 samples) are equivalent: the over-split fragments of a cell. Agreement, margin and collision partners are judged up to equivalence. >1 = identity only |
| `--quality-metrics` | flag (off) | also compute L-ratio + isolation distance (O(N*K)) |
| `--quality-dims` | `10` | PCA dims for L-ratio/isolation Mahalanobis |
| `--pca-k` | `6` |  |
| `--max-sub` | `8` |  |
| `--inclusion-k` | `3.0` | per-fiber radius = median+k*MAD of residuals; 0 disables |
| `--no-noise` | flag (off) | sweep every remaining noise spike (below the inclusion radius / rejected / collision junk) into a single UNDEFINED FIBER (one real cluster, not the noise cluster) rather than dropping it. For clean stderiv data; the undefined fiber is cleaned/re-split in later steps. |
| `--keep-small-groups` | flag (off) | a fine group below --fine-min-group (or whose inclusion core falls below it) becomes a fiber of its own -- all its spikes -- instead of going to the noise cluster. Over-split is recoverable downstream; a dropped unit is not. Groups below --keep-small-min are left to --assign-unsorted |
| `--keep-small-min` | `5` | smallest group --keep-small-groups keeps as its own fiber (default 5) |
| `--assign-unsorted` | flag (off) | place every spike still unsorted at the end of a chunk (coarse-unassigned, groups too small to keep): within its nearest fiber's own spread -> that fiber; outside every fiber's spread -> GMM groups of their own (with --keep-small-groups), the remainder -> nearest fiber (whitened, realigned features: shape and amplitude). With fiber-flag-artifacts -> --exclude-clu, only flagged artifacts reach cluster 0 |
| `--incl-assign-rejected` | flag (off) | assign spikes beyond the per-fiber inclusion radius to that fiber (kept in the sort) instead of dropping them to the unsorted bin. Geometry/templates still use the pure core; this only rescues the good high-amplitude tail spikes the radius would otherwise discard. |
| `--energy-band` | flag (off) | energy-band split: partition each ENERGY-CONFOUNDED coarse fiber into overlapping log10-energy bands, BIC-GMM per band (global features), relink by overlap-anchor; surfaces shape sub-units the drift axis masks |
| `--eband-width` | `0.45` | energy-band width in decades (default 0.45) |
| `--eband-overlap` | `0.2` | energy-band overlap in decades for overlap-anchor linking (default 0.2) |
| `--eband-confound` | `0.4` | only band a fiber when PC1 R^2 vs log-energy >= this (default 0.4) |
| `--eband-min-span` | `0.6` | only band a fiber spanning >= this many decades (default 0.6) |
| `--eband-min-band` | `60` | min spikes per band to cluster (default 60) |
| `--eband-low-assign` | `0.0` | fraction of the energy range (from the bottom) made ASSIGNMENT-ONLY: in that low-SNR floor the direction is noise, so its spikes are assigned to units from the bands above instead of independently split (default 0.0 = split every band) |
| `--cone-channel-k` | `0.0` | tighten the cone per channel: drop spikes that are residual outliers (>k MAD) on the discriminative channels; 0 disables |
| `--split-var-margin` | `0.0` | accept a within-fiber split only if it lowers the mean per-channel residual variance by >= this fraction (e.g. 0.1); 0 accepts all splits |
| `--var-split` | `0.0` | auto-split fibers whose per-channel residual profile is peaked: trigger when max/median channel residual variance >= this ratio (e.g. 2.0); 0 disables. Bisects on the high-variance channels, accepting only variance-reducing splits. |
| `--var-split-depth` | `4` | max recursion depth for --var-split (max 2^depth sub-units per fiber) |
| `--dipsplit` | flag (off) |  |
| `--no-dipsplit` | flag (on) |  |
| `--dip-dim` | `4` |  |
| `--dip-alpha` | `0.01` |  |
| `--dip-min` | `40` |  |
| `--dip-realign` | flag (off) | realign each dipsplit node to its own median before splitting (per-step alignment; default on) |
| `--no-dip-realign` | flag (on) | legacy: one parent realign + fixed features for the whole dipsplit recursion |
| `--nudge-split` | flag (off) | for low-amp clusters, split temporally-offset overlaid units by alignment lag (similar-shape neurons a few samples apart that median realign merges); default on |
| `--no-nudge-split` | flag (on) |  |
| `--nudge-max` | `3` | max +/- sample lag tested for offset overlays |
| `--nudge-amp-pct` | `40.0` | only clusters below this template-amplitude percentile are nudge-split |
| `--nudge-min-channels` | `4` | min signal channels for the broad-noise condition |
| `--nudge-alpha` | `0.01` | dip-test p for the lag-bimodality split |
| `--fine-kappa` | `40.0` |  |
| `--fine-dedup-deg` | `5.0` |  |
| `--fine-min-group` | `40` |  |
| `--no-fine` | flag (off) | coarse fibers only, no within-chunk refinement |
| `--min-anchor` | `8` |  |
| `--no-link` | flag (off) |  |
| `--n-grid` | `40` |  |
| `--method` | `stderiv` | extraction method tag in the .fibers filename |
| `--out-variant` | — | ALSO write .clu/.clc/.clp under this variant token, in addition to the copies named by --method. READS are unaffected (the .pca basis and .spk still resolve under --method), so an alias like stderiv_C5_D34 can name a feature space without needing its own basis or waveform file. |
| `--emit-pca` | flag (off) | with --emit-fet: also write <base>.pca.<out-variant or method>.<elec>, the basis the .fet is the projection of, so Klusters can realign/reproject in that space |
| `--emit-fet` | flag (off) | write <base>.fet.<out-variant or method>.<elec> -- the FULL-WIDTH session-wide projection on the global basis (the feature space the fine split used, before its per-chunk reduction), so Klusters can display it. |
| `--feat-lag` | `0` | FK_SESSION_FEAT_LAG. >0 = fine-split shape features become PC1 sampled at -N/0/+N samples plus PC2 (4 per channel) instead of PC1,PC2,PC3. 0 = classic. |
| `--feat-lag-pc2` | `1` | with --feat-lag: 1 (default) keep PC2 as a 4th column per channel, 0 = lags only |
| `--feat-hybrid` | `0` | FK_SESSION_FEAT_HYBRID. 1 = HYBRID fine-split features: the --method (stderiv) features as configured (lag space with --feat-lag) PLUS the leading standard-basis PCs of the paired RAW .spk.standard window of each spike, one realign shifting both. The derivative spaces lose broad, low-energy units (the loss grows with spike width: d' x0.6 at 1.5x the pyramidal width, x0.44 at 2x) that the raw space keeps; the raw block puts them back. Needs .spk.standard beside the method .spk. |
| `--hybrid-pcs` | `2` | FK_SESSION_HYBRID_PCS. standard-basis components per channel in the raw block (1-3) |
| `--hybrid-scale` | `1.0` | FK_SESSION_HYBRID_SCALE. weight of the raw block relative to the method block after the two are put on equal total variance (1 = equal; <1 derivative-led, >1 raw-led) |
| `--hybrid-gain-fit` | `all` | FK_SESSION_HYBRID_GAIN_FIT. energy half of the spikes the block-equalising gain is fit over: all (default) \| low \| high. Over all, the big spikes set the gain and the low-energy spikes load more on the derivative block than the nominal share. — choices: `all`, `low`, `high` |
| `--hybrid-deriv-basis` | `session` | FK_SESSION_HYBRID_DERIV_BASIS. basis of the method (derivative) block: session (the .pca.<method> basis, default) \| high (refit per channel on the high-energy half of a spike sample -- the low half's derivative variance is nearly unstructured). — choices: `session`, `high` |
| `--exclude-clu` | — | per-spike exclusion mask in .clu form (nonzero = drop), aligned to the .res -- e.g. fiber-flag-artifacts' output. Excluded spikes never enter a chunk, so they cannot shape a cluster; they are emitted as cluster 0. |
| `--in-stage` (`--in`) | — | input stage: the clu <base>.clu.<in-method>.<elec>.<in-stage> that --exclude-units names clusters of ('' = the stage-less <base>.clu.<in-method>.<elec>). It must be aligned to the .res this run reads (same spike count); a stage with its own .res (e.g. decollided) is refused |
| `--in-method` | — | variant token of the input-stage clu (default: --method), e.g. the --out-variant alias a curated clu was saved under |
| `--exclude-units` | — | clusters of the input-stage clu whose spikes are excluded from the sort: comma-separated ids and ranges, e.g. 3,7,12-15. Excluded spikes never enter a chunk; see --exclude-as for what the output holds for them |
| `--exclude-as` | `carry` | carry (default): each excluded unit is written back as one cluster of its own (one atom), after the new fibers; ids 0 and 1 of the input go to 0. noise: excluded spikes are cluster 0, like --exclude-clu — choices: `carry`, `noise` |
| `--no-cluster-basis` | flag (off) | ignore the global .pca basis for the fine-split shape features and use a per-call local SVD (legacy behavior) |
| `--clu-stage` | `fiber_session` | post-group stage tag for the clu: <base>.clu.<method>.<elec>[.<stage>] (default 'fiber_session'); pass --clu-stage '' for an untagged .clu |
| `--skip-extant` | `0` | FK_SESSION_SKIP_EXTANT. 1 = if the destination .clu this run would write already exists (--out, else <base>.clu.<out-variant or method>.<elec>[.<clu-stage>]), log it and exit before any compute -- a plan re-run resumes past its fiber-session step instead of regenerating hours of sort over the top of an extant (possibly hand-curated) one. Delete the file, or set 0 (the default), to rebuild. |
| `--emit-hierarchy` / `--no-emit-hierarchy` | flag (on) | emit the .clu/.clc/.clp microfiber triple (atoms = pre-link fine fragments, fibers = linked global ids) via FiberHierarchy, instead of a flat .clu only. --no-emit-hierarchy writes just the flat .clu (legacy). Ignored with --out. |
| `--gpu` | flag (off) | run the realign/whiten kernels on GPU (CuPy; needs the [gpu] extra). Since 0.87.5 the default wherever CuPy sees a device (FIBER_KIT_GPU=0 to keep a run on the CPU); --gpu asks for it even under FIBER_KIT_GPU=0 |
| `--jobs` (`-j`) | `1` | FK_SESSION_JOBS. parallel worker processes over chunks (1 = serial, the default; 0 = one per chunk, capped at the CPUs this process may use). Chunks are independent, and this is the axis that scales: with --jobs 1 the only parallelism is BLAS inside one chunk, whose matrices are far too small to repay a 64-way fork/join barrier -- and NumPy's bundled OpenBLAS has a build-time thread ceiling (openblas_get_config() prints MAX_THREADS) that no fiber-kit setting can raise. |
| `--job-mem-gib` | `4.0` | FK_SESSION_JOB_MEM_GIB. resident memory to budget per chunk worker, GiB, used only to bound --jobs 0 (0 = no memory cap). Measured 2.5-3.4 GiB for a 50k-spike 12-min g6 chunk with the hybrid stack; an explicit --jobs N is never reduced. |
| `--feature-align` | — | feature-building alignment: xcorr (default), centroid (pure, no refine -- adds the trough-position-vs-asymmetry structure to the clustering/linking features), or off (skip the sub-sample align entirely; features are built from the windows exactly as extracted). Does NOT touch committing alignment or fiber-realign. Overrides the FIBER_ALIGN env var. — choices: `xcorr`, `centroid`, `off` |
| `--subsample` / `--no-subsample` | flag (off) | enable (--subsample) or disable (--no-subsample) realign's per-spike sub-sample (parabolic) refine in the feature build; default leaves the FIBER_SUBSAMPLE env var / lever untouched (off). Reaches pool workers. |
| `--out` | — |  |
| `--cons-mode` | `off` | FK_SESSION_CONS_MODE > FK_CONS_MODE: which consolidation passes run (default off) — choices: `off`, `strip`, `knn`, `both`, `shed` |
| `--cons-max-dist` | `0.5` | FK_CONS_MAX_DIST (default 0.5) |
| `--cons-gmin` | `0.0` | FK_CONS_GMIN (default 0.0) |
| `--cons-gmax` | `10.0` | FK_CONS_GMAX (default 10.0) |
| `--cons-chan` | `0.0` | FK_CONS_CHAN (default 0.0) |
| `--cons-margin` | `0.85` | FK_CONS_MARGIN (default 0.85) |
| `--cons-own-q` | `0.9` | FK_CONS_OWN_Q (default 0.9) |
| `--cons-tgt-q` | `0.9` | FK_CONS_TGT_Q (default 0.9) |
| `--cons-tgt-scale` | `1.25` | FK_CONS_TGT_SCALE (default 1.25) |
| `--cons-twin` | `0.93` | FK_CONS_TWIN (default 0.93) |
| `--cons-tpl-cap` | `1024` | FK_CONS_TPL_CAP (default 1024) |
| `--cons-min-tpl` | `8` | FK_CONS_MIN_TPL (default 8) |
| `--cons-iters` | `1` | FK_CONS_ITERS (default 1) |
| `--cons-cap-amp` | `0.0` | FK_CONS_CAP_AMP (default 0.0) |
| `--cons-pure-iqr` | `0.0` | FK_CONS_PURE_IQR (default 0.0) |
| `--cons-agg-iqr` | `0.0` | FK_CONS_AGG_IQR (default 0.0) |
| `--cons-agg-every` | `3` | FK_CONS_AGG_EVERY (default 3) |
| `--cons-agg-minnew` | `30` | FK_CONS_AGG_MINNEW (default 30) |
| `--cons-agg-vac` | `0` | FK_CONS_AGG_VAC (default 0) |
| `--cons-tpl-align` | `0` | FK_CONS_TPL_ALIGN (default 0) |
| `--cons-park-min` | `0` | FK_CONS_PARK_MIN (default 0) |
| `--cons-shed-k` | `3.0` | FK_CONS_SHED_K (default 3.0) |
| `--cons-shed-min` | `40` | FK_CONS_SHED_MIN (default 40) |
| `--cons-knn-k` | `20` | FK_CONS_KNN_K (default 20) |
| `--cons-knn-thr` | `0.3` | FK_CONS_KNN_THR (default 0.3) |
| `--cons-knn-minref` | `50` | FK_CONS_KNN_MINREF (default 50) |
| `--cons-knn-minnew` | `30` | FK_CONS_KNN_MINNEW (default 30) |
| `--cons-knn-dims` | `16` | FK_CONS_KNN_DIMS (default 16) |
| `--cons-fold-thr` | `0.9` | FK_CONS_FOLD_THR (default 0.9) |
| `--cons-scorr` | `0.93` | FK_CONS_SCORR (default 0.93) |
| `--cons-off-thr` | `0.0` | FK_CONS_OFF_THR (default 0.0) |
| `--cons-resid-k-on` | `0.0` | FK_CONS_RESID_K_ON (default 0.0) |
| `--cons-resid-k-off` | `0.0` | FK_CONS_RESID_K_OFF (default 0.0) |
| `--cons-resid-win` | `0` | FK_CONS_RESID_WIN (default 0) |
| `--cons-resid-mingain` | `0.25` | FK_CONS_RESID_MINGAIN (default 0.25) |
| `--cons-resid-min` | `200` | FK_CONS_RESID_MIN (default 200) |
| `--cons-resid-iqr-max` | `0.0` | FK_CONS_RESID_IQR_MAX (default 0.0) |
| `--cons-resid-iqr-min` | `0.0` | FK_CONS_RESID_IQR_MIN (default 0.0) |
| `--cons-resid-align` | `chunk` | FK_CONS_RESID_ALIGN: which alignment the residual strip scores in (default chunk) — choices: `chunk`, `cluster`, `stored` |
| `--stochastic` | flag (off) | run the ensemble/consensus fibering diagnostic instead of the normal single pass |
| `--stochastic-draws` | `20` | number of resampled draws per chunk (per peel round) |
| `--stochastic-frac` | `0.8` | subsample fraction per draw. HIGH by default: a low fraction starves most fibers below min_group (a 0.5 draw drops 50-70%% of fibers on this data) |
| `--stochastic-link` | `average` | how draw-fibers are grouped into consensus fibers from pairwise template correlation. 'single' (transitive union-find) CHAINS anticorrelated sub-modes through intermediate shapes into one component -- it undercounts real units; 'average' (default) and 'complete' are agglomerative and will not weld a chain of distinct co-located cells. — choices: `average`, `complete`, `single` |
| `--stochastic-no-npz` | flag (off) | skip the diagnostic .fiberens.npz. It holds every fiber INSTANCE (draws x chunks) and both compressing and writing it cost real time on a large run; the clu/clc/clp triplet is unaffected |
| `--stochastic-fast-stats` | flag (off) | skip the per-instance curation metrics (adaptation residual, per-channel residual profile, within-chunk drift slopes), leaving them NaN. Clustering, consensus and the triplet do not read them, so this only empties columns of the diagnostic npz |
| `--stochastic-min-fiber-spikes` | `3` | consensus fibers owning fewer than this many spikes are purged to NOISE (cluster 0) in the written triplet; 1 disables. Not-yet-processed spikes go to cluster 1 and are unaffected (default 3) |
| `--stochastic-clu-method` | — | variant token for the written clu/clc/clp (default: the variant of the .spk actually resolved, e.g. stderiv_C5) |
| `--stochastic-match-corr` | `0.95` | template correlation above which two fibers from different draws are the SAME consensus fiber |
| `--stochastic-stable-freq` | `0.6` | a consensus fiber is 'stable' (and gets frozen when peeling) if it appears in at least this fraction of draws |
| `--stochastic-peel-rounds` | `0` | 0 = single ensemble pass (no peeling). N>0 = freeze stable fibers, remove their spikes, and re-run the ensemble on the residual, up to N times |
| `--stochastic-chunks` | — | restrict to these chunk indices (default: all) — useful for a quick look |
| `--stochastic-seed` | `0` | RNG seed for the draws |
| `--stochastic-jobs` | `1` | parallelize the (independent) resampling draws across this many worker processes (the same per-chunk worker fiber_session uses). Draws are deterministic regardless of job count (per-draw seeds spawned from --stochastic-seed). 1 = serial. |
| `--stochastic-write-clu` | flag (off) | also write a Klusters clu/clc/clp triplet from the per-spike majority vote, so the consensus fibers (.clu) and their sub-modes/branches (.clc) can be inspected in Klusters |
| `--stochastic-clu-tag` | `fiber_stochastic` | tag for the written triplet: <base>.clu.stderiv.<elec>.<tag> etc |
| `--stochastic-verbose` | flag (off) | per-chunk progress |

## Morphology modeling

Forward modeling, apart from the sort.  [morphology.md](morphology.md) is the manual.

### `fiber-morpho-localize`

The pipeline stage of `fiber-morpho localize` (0.126.0): the same fit ([morphology.md](morphology.md)),
called as every stage is and writing files named by the session convention.  Reads the clu at `--in`
(with its `.clc`), the raw `.spk.standard`, the session's parameter file (channels, samples, rate, probe)
and the pyramidal package `--pyr`, held to its contract.  Writes `<base>.fk-cpos.<method>.<g>.<out>`, the
audit `<base>.morpho-audit.<method>.<g>.<out>.tsv` and the group's table `<base>.morpho-table.<g>.npz`,
which carries no method and no tag because it depends on the sites, the package and the grid and not on
the sort; it is built again when one of those changed, and the run says which.  No `.clu`; `<out>`
defaults to `<in>`.  Every flag below is an `FK_MORPHO_*` knob.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fc_cluster` | post-fiber stage tag at the end of the .clu name |
| `--out-tag` (`--out`) | — | tag of the files written (default: the clu stage) |
| `--pyr` | `morph_pyr_est` | the pyramidal package: a directory with its morphologies.tsv (relative to the session's directory) [FK_MORPHO_PYR; default morph_pyr_est] |
| `--pyr-contract` | `ca1-pyramidal` | the contract that package is held to [FK_MORPHO_PYR_CONTRACT; default ca1-pyramidal] |
| `--contract-mode` | `strict` | strict \| warn \| off: a broken contract stops the stage, warns, or is not checked [FK_MORPHO_CONTRACT_MODE; default strict] |
| `--apical` | `tip` | tip \| surface \| file: the apical dendrites point towards the probe tip (dorsal CA1 from above), towards the top site (neocortex), or as FIBER_PROBE_FLIP_Y leaves the probe file [FK_MORPHO_APICAL; default tip] |
| `--missing` | `error` | error \| skip: a morphology package that is not there (or, for fiber-morpho-pack, no positions from fiber-morpho-localize) stops the stage, or the stage writes nothing and succeeds -- for profiles where the morphology steps are extras (cluster) [FK_MORPHO_MISSING; default error] |
| `--jobs` | `-1` | processes for simulating the cells, threads for the averages and the fits (-1 = all cores) [FK_MORPHO_JOBS; default -1] |
| `--lineage` | `""` | the cleaning codes of the recording the sort was made on, as the ndm pipeline names it: e = <session>-e (EMG removed), es1 = <session>-es1 (and the round-1 units subtracted); empty = the session as given [FK_MORPHO_LINEAGE; default ] |
| `--step` | `5.0` | grid step along the shank and away from it, um [FK_MORPHO_STEP; default 5.0] |
| `--depth-min` | `-60.0` | soma depth from the first site, low end (um; negative = beyond the first site, away from where the apical dendrites point) [FK_MORPHO_DEPTH_MIN; default -60.0] |
| `--depth-max` | `200.0` | soma depth, high end (um) [FK_MORPHO_DEPTH_MAX; default 200.0] |
| `--lat-min` | `5.0` | distance from the probe face, low end (um) [FK_MORPHO_LAT_MIN; default 5.0] |
| `--lat-max` | `100.0` | distance from the probe face, high end (um) [FK_MORPHO_LAT_MAX; default 100.0] |
| `--x-min` | `-40.0` | offset across the shank from the first site, low end (um) [FK_MORPHO_X_MIN; default -40.0] |
| `--x-max` | `80.0` | offset across the shank, high end (um) [FK_MORPHO_X_MAX; default 80.0] |
| `--x-step` | `10.0` | step of that offset (um) [FK_MORPHO_X_STEP; default 10.0] |
| `--rotations` | `0,90,180,270` | angles about the apical axis tried (degrees) [FK_MORPHO_ROTATIONS; default 0,90,180,270] |
| `--amp-fit` | `1` | 1 = fit the size of each unit with its shape, on one scale for the group; 0 = the normalized profile alone [FK_MORPHO_AMP_FIT; default 1] |
| `--amp-tol` | `1.5` | amp-fit: a size off by this factor weighs as much as ... [FK_MORPHO_AMP_TOL; default 1.5] |
| `--amp-rmse-tol` | `0.03` | amp-fit: ... a shape error of this RMSE [FK_MORPHO_AMP_RMSE_TOL; default 0.03] |
| `--min-spikes` | `150` | smallest cluster localized [FK_MORPHO_MIN_SPIKES; default 150] |
| `--atoms` | `1` | 1 = the .clc children are localized too; 0 = clusters only [FK_MORPHO_ATOMS; default 1] |
| `--audit` | `1` | 1 = write the audit table of the fits [FK_MORPHO_AUDIT; default 1] |
| `--clu` | `1` | 1 = also write the sort by place, <base>.clu.<method>.<g>.morpho, and its intersection with the sort, .morpho-<stage> (each with .clc/.clp) [FK_MORPHO_CLU; default 1] |
| `--clu-tol` | `15.0` | atoms fitted within this distance are one place (um) [FK_MORPHO_CLU_TOL; default 15.0] |
| `--clu-amp-tol` | `1.5` | ... when their size agrees within this factor [FK_MORPHO_CLU_AMP_TOL; default 1.5] |
| `--clu-realign` | `1` | 1 = realign the .morpho clusters that joined clusters of the sort, as Klusters does after a merge (hann window +-12, largest shift +-8, 5 passes, whatever their size): fiber-realign --only-clusters writes .res/.spk/.fet beside .morpho under its tag, so Klusters opens .morpho on them; 0 = no realign [FK_MORPHO_CLU_REALIGN; default 1] |
| `--clu-max-rmse` | `0.06` | a fit worse than this places nothing: the atom stays with its cluster's other unplaced atoms [FK_MORPHO_CLU_MAX_RMSE; default 0.06] |
| `--clean` | `0` | 1 = a cluster is measured by its clean children alone (one shape, inside the cluster's band) without the known collisions, in fiber-morpho-localize and fiber-morpho-drift; 0 = by every spike [FK_MORPHO_CLEAN; default 0] |
| `--rebuild` | flag (off) | build the position table again |
### `fiber-morpho-pack`

The pipeline stage of `fiber-morpho pack` (0.126.0).  Seeded (the default), the units of the sort at
`--in` are put where `fiber-morpho-localize` fitted them (`<base>.fk-cpos.<method>.<g>.<in>`) and the
rest of the layer is packed around them; the table `<base>.morpho-pack.<method>.<g>.<out>.tsv` says how
many cells are missing at each noise level.  Also written: `<base>.morpho-cells.<method>.<g>.<out>.tsv`,
`<base>.morpho-pack.<method>.<g>.<out>.npz` and the simulated cells `<base>.morpho-src.<g>.pyr.npz` /
`.inter.npz`.  The packages (`--pyr`, `--inter`) are held to their contracts; the filter is the
pipeline's `ndm_hipass` value.  No `.clu`.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fc_cluster` | post-fiber stage tag at the end of the .clu name |
| `--out-tag` (`--out`) | — | tag of the files written (default: the clu stage) |
| `--cpos-tag` | — | tag of the fk-cpos file of fiber-morpho-localize (default: the clu stage) |
| `--pyr` | `morph_pyr_est` | the pyramidal package: a directory with its morphologies.tsv (relative to the session's directory) [FK_MORPHO_PYR; default morph_pyr_est] |
| `--pyr-contract` | `ca1-pyramidal` | the contract that package is held to [FK_MORPHO_PYR_CONTRACT; default ca1-pyramidal] |
| `--contract-mode` | `strict` | strict \| warn \| off: a broken contract stops the stage, warns, or is not checked [FK_MORPHO_CONTRACT_MODE; default strict] |
| `--apical` | `tip` | tip \| surface \| file: the apical dendrites point towards the probe tip (dorsal CA1 from above), towards the top site (neocortex), or as FIBER_PROBE_FLIP_Y leaves the probe file [FK_MORPHO_APICAL; default tip] |
| `--missing` | `error` | error \| skip: a morphology package that is not there (or, for fiber-morpho-pack, no positions from fiber-morpho-localize) stops the stage, or the stage writes nothing and succeeds -- for profiles where the morphology steps are extras (cluster) [FK_MORPHO_MISSING; default error] |
| `--jobs` | `-1` | processes for simulating the cells, threads for the averages and the fits (-1 = all cores) [FK_MORPHO_JOBS; default -1] |
| `--lineage` | `""` | the cleaning codes of the recording the sort was made on, as the ndm pipeline names it: e = <session>-e (EMG removed), es1 = <session>-es1 (and the round-1 units subtracted); empty = the session as given [FK_MORPHO_LINEAGE; default ] |
| `--inter` | `""` | the interneuron package (a directory with its morphologies.tsv); empty = pyramidal cells only [FK_MORPHO_INTER; default ] |
| `--inter-contract` | `ca1-interneurons` | the contract that package is held to [FK_MORPHO_INTER_CONTRACT; default ca1-interneurons] |
| `--seeded` | `1` | 1 = the sorted units are put at the places fiber-morpho-localize fitted and the rest is packed around them; 0 = a random volume (needs FK_MORPHO_PACK_MATCH) [FK_MORPHO_PACK_SEEDED; default 1] |
| `--layer` | `ca1-pyramidale` | density, thickness and rates of the pyramidal layer [FK_MORPHO_PACK_LAYER; default ca1-pyramidale] |
| `--radius` | `200.0` | radius of the packed cylinder around the shank, um [FK_MORPHO_PACK_RADIUS; default 200.0] |
| `--seeds` | `6` | random packings [FK_MORPHO_PACK_SEEDS; default 6] |
| `--k-ref` | `10.0` | seeded: every cell at or above this many noise sds is taken as sorted [FK_MORPHO_PACK_K_REF; default 10.0] |
| `--active` | `0.15` | share of the pyramidal cells firing at any one moment [FK_MORPHO_PACK_ACTIVE; default 0.15] |
| `--ever` | `1.0` | share of the pyramidal cells that fire at all in the session (not seeded; seeded, the share is found) [FK_MORPHO_PACK_EVER; default 1.0] |
| `--inter-density` | `10000.0` | interneuron somata per mm3 (assumed) [FK_MORPHO_PACK_INTER_DENSITY; default 10000.0] |
| `--match` | `""` | not seeded: N@K, the noise is set so that N cells reach K sds [FK_MORPHO_PACK_MATCH; default ] |
### `fiber-morpho-drift`

The shank's drift along its axis, from the units `fiber-morpho-localize` placed (0.140.0): the plan stage of
`fiber-morpho drift` (docs/morphology.md has the method).  Reads the sort at `--in`, its fk-cpos file, the
raw .spk, the .res and the simulated cells (the pyramidal package, kept in `<root>.morpho-src.<g>.pyr.npz`);
writes `<base>.morpho-drift.<method>.<g>.<out>.tsv`, with the sites' coordinates along the shank in a `#` line
for `fiber-autosort --drift`, and `<base>.morpho-moves.<method>.<g>.<out>.npz`, every cluster's amplitudes at every
shift from its fixed place fitted to all times (0.179.0, docs/morphology.md).  No .clu.  `FK_MORPHO_MISSING: skip` writes nothing without the package or the
fk-cpos file, or when fewer than 4 units are placed well enough (0.200.3).  On g7 0316 (38 placed units): −2.8 … +4.4 um; `fiber-autosort` with it made 226 merges
instead of 212 on 421 clusters and agreed better with the old curation (ARI 0.855 vs 0.847; the sign flipped,
0.758).

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from: standard \| stderiv \| stderiv_C5 |
| `--clu-stage` (`--in`) | `fc_cluster` | post-fiber stage tag at the end of the .clu name |
| `--out-tag` (`--out`) | — | tag of the table written (default: the clu stage) |
| `--cpos-tag` | — | tag of the fk-cpos file of fiber-morpho-localize (default: the clu stage) |
| `--pyr` | `morph_pyr_est` | the pyramidal package: a directory with its morphologies.tsv (relative to the session's directory) [FK_MORPHO_PYR; default morph_pyr_est] |
| `--pyr-contract` | `ca1-pyramidal` | the contract that package is held to [FK_MORPHO_PYR_CONTRACT; default ca1-pyramidal] |
| `--contract-mode` | `strict` | strict \| warn \| off: a broken contract stops the stage, warns, or is not checked [FK_MORPHO_CONTRACT_MODE; default strict] |
| `--apical` | `tip` | tip \| surface \| file: the apical dendrites point towards the probe tip (dorsal CA1 from above), towards the top site (neocortex), or as FIBER_PROBE_FLIP_Y leaves the probe file [FK_MORPHO_APICAL; default tip] |
| `--missing` | `error` | error \| skip: a morphology package that is not there (or, for fiber-morpho-pack, no positions from fiber-morpho-localize) stops the stage, or the stage writes nothing and succeeds -- for profiles where the morphology steps are extras (cluster) [FK_MORPHO_MISSING; default error] |
| `--jobs` | `-1` | processes for simulating the cells, threads for the averages and the fits (-1 = all cores) [FK_MORPHO_JOBS; default -1] |
| `--lineage` | `""` | the cleaning codes of the recording the sort was made on, as the ndm pipeline names it: e = <session>-e (EMG removed), es1 = <session>-es1 (and the round-1 units subtracted); empty = the session as given [FK_MORPHO_LINEAGE; default ] |
| `--max-rmse` | `0.07` | units whose localize fit is worse are not used [FK_MORPHO_DRIFT_MAX_RMSE; default 0.07] |
| `--min-unit-spikes` | `400` | a unit needs this many spikes to be used [FK_MORPHO_DRIFT_MIN_UNIT_SPIKES; default 400] |
| `--min-spikes` | `20` | spikes of a unit a time window needs to use it [FK_MORPHO_DRIFT_MIN_SPIKES; default 20] |
| `--scales` | `30,60,120,300,900` | window lengths, s; the shortest is the bin [FK_MORPHO_DRIFT_SCALES; default 30,60,120,300,900] |
| `--range` | `40.0` | largest shift tried, um [FK_MORPHO_DRIFT_RANGE; default 40.0] |
| `--refit` | `12` | rounds of fitting each unit's fixed place to all times and the drift to the places; 0 = the places localize fitted to the mean profile, no morpho-moves file [FK_MORPHO_DRIFT_REFIT; default 12] |
| `--clean` | `0` | 1 = a cluster is measured by its clean children alone (one shape, inside the cluster's band) without the known collisions, in fiber-morpho-localize and fiber-morpho-drift; 0 = by every spike [FK_MORPHO_CLEAN; default 0] |
### `fiber-partner-rows`

The second spikes of the collision rows become rows of their own (0.200.0).  A collision row holds two spikes,
its own unit's and a partner's.  The detector does not fire twice within its dead time, so the partner is no row:
the stage's `.eap` only names it, by a unit and an offset from its row ([`fiber-place-collided`](#fiber-place-collided),
[`fiber-collide`](#fiber-collide)).  That name comes from a fit inside one row's window.  This stage makes rows of the
partners that stand apart from their row, so that the stages after it sort them by their own waveforms.

Unit by unit, for every partner the `.eap` names at `--gap` samples or more from its row's peak:

1. **The window.**  The recording is cut at the partner's time, and the row's own unit is taken off it: the median
   of the unit's `--local-n` clean spikes nearest in time, at the size it has in the row.
2. **Its peak.**  The deepest trough left within `--align` samples of that time, on any channel, in noise SD.  The
   partner's time moves to it.
3. **Is a spike there?**  The same measure on the unit's clean spikes (rows that name no partner), at offsets drawn
   from the unit's own partners, says what a row without a second spike leaves there.  A partner must be deeper than
   the `--null-q` quantile of that, and than `--min-depth`.
4. **Is it a row already?**  One within `--near` samples of a row, or of another new spike (the deeper stays), is
   left out.
5. **Whose?**  If what is left correlates at `--min-corr` or more with the named unit's median there, at
   `--min-scale` to `--max-scale` of its size, the spike goes to that unit as **one new child** of it.  If not, it
   is tested against every other unit except its row's own, which cannot fire again that soon (`--any-unit`,
   0.200.1): the unit whose median fits best, by the same limits and `--any-margin` ahead of the next, gets it, as
   a **second new child** of that unit.  What fits no unit goes to one new cluster of second spikes no unit
   explains.

**The record follows the test.**  A partner that was tested and is not there is no longer named in the stage's
`.eap` (`--drop-empty 0` keeps the name), so its row is a clean spike of its unit again.  One that became a row is
named by that row's cluster and offset.  A new row is cut as recorded and so holds its row's spike too: it names its
unit at 0 and the row's unit as its partner.  A partner nearer than `--gap` stays a name.

**The output** is an added-rows stage, like [`fiber-pursue`](#fiber-pursue)'s: `.clu/.clc/.clp` of all rows,
`.addrows.<g>.<out>`, the deltas of the group's `.res`, `.spk` and `.fet`, the stage's `.eap` and `.spkc`, and
`<base>.partner_rows.<method>.<g>.<out>.tsv` (per unit: its limit, the partners that are not there, those that
passed, the rows made).  The rows the input stage added are among them.  `fiber-cells`, `fiber-divide`, `fiber-sift`
and `fiber-collide` read such a stage and pass its rows on (`stage_rows`); the other stages read the group's own rows
only.  It needs the continuous `.fil` (`--signal`); `--signal-missing skip` passes the input stage on unchanged.

```
fiber-partner-rows <session> <group> --clu-stage fc_cluster_pursued --out-tag fc_cluster_grown
```

**Measured** on g6 0312 -e, sort r2 (2026-12-30, with the session's records, not this stage): about 4 in 5 of the
testable partners that `fiber-place-collided` named hold a real deflection at the 0.95 level, and the units named
are named far more often than they fire.

**First run** (g6 0312 -e, `r4_`, 0.200.0, 2026-12-31): about 360,000 rows added by `fiber-pursue` and this stage
together (+27 %).  For the units that received most (32, 29, 27, 6, 2, 5) the added spikes are as refractory against
the unit's old spikes as those are among themselves and have its shape (medians correlate 0.97 to 0.99) at 0.7 to
1.0 of its size.  About 94,000 went to the cluster no unit explains, most of them 2.3 to 3.7 noise SD deep; that is
what `--any-unit` was added for.  The limits are not tuned on a session yet.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from |
| `--clu-stage` (`--in`) | — | the sort: <base>.clu.<method>.<g>.<stage> (may itself hold added rows) |
| `--eap-stage` | `""` | the stage whose .eap names the partners ('' = --clu-stage; a stage of the group's own rows otherwise) |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_rows) |
| `--signal` | `""` | continuous filtered int16 file the spikes were cut from ('' = <base>.fil) |
| `--signal-missing` | `error` | without the signal: stop, or pass the input stage on unchanged — choices: `error`, `skip` |
| `--gap` | `8` | least samples between a partner and its row's peak for it to become a row |
| `--align` | `2` | samples either side of the named offset the partner's peak is looked for |
| `--near` | `6` | a new spike within this many samples of a row, or of another, is left out |
| `--null-q` | `0.99` | a partner must be deeper than this quantile of the same measure on the unit's clean spikes |
| `--min-depth` | `3.0` | ... and than this many noise SD |
| `--min-null` | `50` | fewest clean spikes of a unit for its limit |
| `--min-corr` | `0.6` | least correlation with the named unit to go to it |
| `--min-scale` | `0.5` | ... at this share of its size or more |
| `--max-scale` | `1.6` | ... and at most this |
| `--any-unit` | `1` | 1 = a spike that is not the named unit's is tested against every other unit and goes to the one that fits |
| `--any-margin` | `0.05` | ... when its correlation beats the next unit's by this much |
| `--local-n` | `300` | spikes per local median of a unit |
| `--bucket-s` | `300.0` | time block of the medians, s |
| `--skip` | `0,1` | clusters that are no units (noise) |
| `--drop-empty` | `1` | 1 = a partner that was tested and is not there is no longer named in the stage's .eap |
| `--spkc` | `1` | 1 = write the stage's .spkc (fiber-spkc) |
| `--seed` | `0` |  |
### `fiber-pursue`

The spikes the detector missed, found with each cluster's own median waveform (0.162.0): Klusters' Template
Pursuit (neurosuite-3) for every cluster of a finished sort.

**The search.**  The recording is cut into time chunks of `--chunk-min` minutes sharing `--chunk-overlap-min`,
as [`fiber-cluster --chunk-min`](#fiber-cluster) cuts them.  In each, the median waveform of a cluster's spikes
there (at least `--min-spikes`) is its template, so it follows the drift, and the chunk's core is searched in the
continuous `.fil`.  A candidate is a local minimum of the template's peak channel at least `--detect` of its
trough deep; it matches when its correlation on the template's channels reaches the cluster's cut-off and its
size lies within `--min-scale` and `--max-scale` of the template's.  Of several clusters that match an event, the
one whose template explains most of the window's energy gets it.

**Collisions are left out**: an event with another row of the group (any cluster, the noise too) within
`--collision` samples.  Those are [`fiber-collide`](#fiber-collide)'s.

**The cut-off** is each cluster's own, tested on the whole recording from `--max-corr` down in steps of 0.05
until a test fails, `--min-corr` at the lowest:
  * reversed templates: every template is searched for backwards in time too; what that finds is chance, and may
    be at most `--max-decoy` of what the template finds;
  * the refractory period: pairs of a new spike with a spike of the cluster, and of two new ones, `--refrac-lo-ms`
    to `--refrac-ms` apart, at most `--refrac-ratio` of the number their 10-50 ms level predicts;
  * where fewer than `--refrac-min-exp` pairs are expected, that test cannot judge and the cut-off stops at
    `--blind-corr`.
A cluster that passes nowhere, or finds fewer than `--min-new`, gets nothing.

**The output keeps only the rows it adds** (neurosuite-3 `doc/ndmanager-plugins/formats/addedrows.md`): the `.clu`,
`.clc` and `.clp` of all rows, each cluster's new spikes being one child of it; `.addrows.<g>.<out>`, their
places among the group's rows; and `.resadd`, `.spkadd[.<method>]` and `.fetadd[.<method>]` with `.<g>.<out>` beside
the group's files, which stay as they are, as do all other stages.  Klusters opens the stage (`<out>` in its list).
A space whose rows the `.fil` or its basis cannot give (super-sampled waveforms, no `.pca`) is named in the log and
cannot be shown there.  `fiber-partner-rows`, `fiber-cells`, `fiber-divide`, `fiber-sift` and `fiber-collide` read an added-rows stage
(0.200.0); the other stages do not.  The input stage's `.eap` is written for the new stage, each new spike naming its cluster.

**Report** `<base>.pursue.<method>.<g>.<out>.tsv`: per cluster its spikes, cut-off, spikes added, matches of the
reversed template, the refractory pairs seen and expected, and what stopped the cut-off (`lowest tried`: nothing).

On g7 0316 -e (248,734 spikes, 80 min) against the curator's original sort: 34,520 spikes added, 55 % the
cluster's own unit, 7 % another unit, 16 % the original's noise, 22 % not in it; the original units' spikes that are
detected rose from 0.817 to 0.907.  Lowering `--blind-corr` to 0.7 finds more of the small units' spikes.

Positional: `base`, `elec`

| flag | default | description |
|---|---|---|
| `--clu-method` (`--method`) | `stderiv` | method the clu stems from |
| `--clu-stage` (`--in`) | `fc_cluster_final` | the sort: <base>.clu.<method>.<g>.<stage> |
| `--out-tag` (`--out`) | — | output stage tag (default <clu-stage>_pursue) |
| `--signal` | `""` | continuous filtered int16 file the spikes were cut from ('' = <base>.fil) [FK_PURSUE_SIGNAL; default ''] |
| `--signal-missing` | `error` | no such file: stop, or write nothing [FK_PURSUE_SIGNAL_MISSING; default 'error'] — choices: `error`, `skip` |
| `--chunk-min` | `30.0` | time chunks, min: a template is a chunk's median (0 = the whole recording) [FK_PURSUE_CHUNK_MIN; default 30.0] |
| `--chunk-overlap-min` | `10.0` | minutes two neighboring chunks share: each searches its own half, its template takes all [FK_PURSUE_CHUNK_OVERLAP_MIN; default 10.0] |
| `--jobs` | `0` | chunks at once, a process each (0 = one per core) [FK_PURSUE_JOBS; default 0] |
| `--min-spikes` | `50` | template: fewest spikes a cluster has in the chunk [FK_PURSUE_MIN_SPIKES; default 50] |
| `--detect` | `0.5` | search: a candidate's depth, of the template's trough [FK_PURSUE_DETECT; default 0.5] |
| `--channel-fraction` | `0.3` | search: the template's channels, peak-to-peak at least this part of its largest [FK_PURSUE_CHANNEL_FRACTION; default 0.3] |
| `--min-scale` | `0.6` | search: smallest size, of the template's [FK_PURSUE_MIN_SCALE; default 0.6] |
| `--max-scale` | `1.6` | search: largest size [FK_PURSUE_MAX_SCALE; default 1.6] |
| `--collision` | `-1` | samples within which another row makes a match a collision, left out (-1 = the window's longer side) [FK_PURSUE_COLLISION; default -1] |
| `--min-corr` | `0.6` | cut-off: lowest correlation tried [FK_PURSUE_MIN_CORR; default 0.6] |
| `--max-corr` | `0.95` | cut-off: highest correlation tried [FK_PURSUE_MAX_CORR; default 0.95] |
| `--blind-corr` | `0.8` | cut-off: lowest one where the refractory test has too few expected pairs to judge [FK_PURSUE_BLIND_CORR; default 0.8] |
| `--max-decoy` | `0.05` | cut-off: most matches of the reversed template, of the template's [FK_PURSUE_MAX_DECOY; default 0.05] |
| `--refrac-lo-ms` | `1.3` | refractory: pairs from here (nearer, two windows overlap and spoil each other's match) [FK_PURSUE_REFRAC_LO_MS; default 1.3] |
| `--refrac-ms` | `2.5` | refractory: pairs up to here [FK_PURSUE_REFRAC_MS; default 2.5] |
| `--refrac-ratio` | `0.25` | refractory: most pairs, of the expected [FK_PURSUE_REFRAC_RATIO; default 0.25] |
| `--refrac-min-exp` | `5.0` | refractory: fewest expected pairs to judge [FK_PURSUE_REFRAC_MIN_EXP; default 5.0] |
| `--min-new` | `20` | fewest new spikes a cluster is given [FK_PURSUE_MIN_NEW; default 20] |
| `--seed` | `0` | picks the spikes a template's median is made of, in a cluster with more than 600 in the chunk |
### `fiber-morpho`

Morphology modeling experiments, as sub-commands; each writes an `.npz` beside its report.  Sub-commands and their
flags: [morphology.md](morphology.md#sub-commands) and `fiber-morpho <sub-command> -h`; `identify` compares
probe geometries ([morphology.md](morphology.md#what-a-probe-can-resolve-fiber-morpho-identify)).

Positional: `cmd`

| flag | default | description |
|---|---|---|
### `fiber-morpho-fetch`

Acquire, validate and record the provenance of neuron reconstructions.

Positional: `cmd`

| flag | default | description |
|---|---|---|
