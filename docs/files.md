# Files fiber-kit writes

Every file a fiber-kit stage leaves in a session directory, by kind: what it is called, which stage
writes it, which stage reads it, and where its layout is described. The neurosuite-3 formats are
described there (`doc/ndmanager-plugins/formats/`, linked as **ns3**); this page only says which
stages write them. The files that are fiber-kit's own are described here or in the stage's section of
[stages.md](stages.md).

## Names

`fk ls` lists the stages of a session by these names; `fk copy OLD NEW` copies a stage under a new
name, `fk clean TAG` deletes one ([pipeline.md](pipeline.md#step-names)).


All names are built by `neuro_io.session_path`:

    <base>.<type>[.<method>].<group>[.<stage>]

- `<method>` is the feature space / variant (`standard`, `stderiv`, `stderiv_C5`, ...), before the
  group; files without one (`.eap`, `.wti`, `.morpho-table`, ...) leave it out.
- `<stage>` is the pipeline stage the file belongs to (`refine`, `fc_cluster`,
  `fc_cluster_lowmix_autosort`, ...), after the group. A multi-part stage joins its parts with `_`,
  because Klusters reads `.` as a field separator. A plan step's `out:` is this stage
  ([pipeline.md](pipeline.md)).
- A table beside a sort takes the sort's name with its own type and an extension: `.tsv`, `.npz`,
  `.npy`, `.csv`, `.html`.
- `<base>` is the session or a cleaned signal base (`<session>-e`, `<session>-es1`, ...). fiber-kit
  reads the bases from `<session>.lineage` (ns3 `commands/ndm_lineage.md`), never from the name alone.
- In a session with `databank: units`, the per-group files are in the group's directory (ns3
  `formats/databank.md`); `neuro_io.layout_base` chooses the directory.

## No pickles in a .npz

Every `.npz` and `.npy` fiber-kit writes holds numbers and text, so it loads with
`np.load(path)` (`allow_pickle=False`, numpy's default): an object array is a pickle, which runs
code when it is read. What used to be stored as Python objects (before 0.156.0) is now
([npz_safe.py](../src/fiber_kit/npz_safe.py)):

| was | is |
|---|---|
| a dict of settings (`meta` of the position tables, the envelope and the recovery model) | one string, its JSON: `json.loads(str(z["meta"]))` |
| a list of arrays of unequal length (a unit's `members`, `times`, `feat` in `.units.npz`) | `KEY__flat` (the arrays joined on axis 0) and `KEY__offsets` (int64, n + 1): item i is `flat[off[i]:off[i+1]]` |
| strings, paths | a unicode array (`<U`) |

The stages read with `npz_safe.load`, which refuses a file holding objects and says so. `fk upgrade
[FILE...]` rewrites such a file (one fiber-kit wrote before 0.156.0) without them and keeps the
original as `FILE.pickled`; without FILE it looks through the session's folder and its `units/`
tree. It reads the pickles, so run it only on files you trust.

## neurosuite-3 formats fiber-kit writes

Layout and versions: ns3 `formats/<type>.md`. The versions fiber-kit reads and writes are in
[`contract.yaml`](../contract.yaml), checked by `test/test_contract.py` and, against a neurosuite-3
checkout, by `test/test_shared_contract.py`.

| file | written by |
|---|---|
| `.clu.<method>.<g>.<stage>` | every sorting and curation stage (the stage's `out`) |
| `.clc` / `.clp` (same name, type swapped) | the linkers and `fiber-refiberize` build the hierarchy; `fiber-autosort` writes the merged clusters as children (10000 + id for the cluster whose id was kept, 20000 + id for the others); `fiber-refine`, `fiber-autoclean`, `fiber-cnn`, `fiber-morpho clu` carry an existing one along |
| `.res[.<method>].<g>.<stage>` | stages that add or remove spikes (`fiber-refine` dedup, `fiber-decollide`, `fiber-rounds` merge) |
| `.spk` / `.fet` / `.pca` | `fiber-realign` (re-extraction), `fiber-adlp` (a new waveform variant), `fiber-pca`, `fiber-decollide` |
| `.rsf` | `fiber-realign` (sub-sample spike times) |
| `.spkc` | `fiber-spkc`, `fiber-unmix`, `fiber-collide`, `fiber-place-collided`, `fiber-sift` (corrected waveforms of collision rows) |
| `.spkx` | `fiber-rounds` merge (rows the recording does not hold) |
| `.eap` | `fiber-cells`, `fiber-collide`, `fiber-decollide`, `fiber-divide`, `fiber-envelope`, `fiber-place-collided`, `fiber-sift`, `fiber-spkc`, `fiber-unmix` |
| `.tcl` | every stage that writes `.eap` cells for units (`fiber-cells`, `fiber-collide`, `fiber-decollide`, `fiber-divide`, `fiber-envelope`, `fiber-place-collided`, `fiber-sift`, `fiber-unmix`): the group's class registry, shared by its stages |
| `.wti`, `.wtf` | `fiber-template` |

Read but not written: `.nst`, `.cli` (`fiber-cnn`), `.wtl`, `.mti` / `.mtf`, `.spkr` / `.fetr`.

## fiber-kit's own per-spike and per-cluster files

| file | written by | read by | layout |
|---|---|---|---|
| `.cpos.<method>.<g>.<stage>` | `fiber-cpos` | `fiber-link`, `fiber-intrachunk`, `fiber-morpho clu` | binary: int32 column count, then float32 rows in `.res` order; columns `x0 y0 z0 A dist depth_shift one_flank` (`fiber_cpos.CPOS_COLS`) |
| `.cpos.<method>.<g>.<stage>.clusters.npz` | `fiber-cpos` | `fiber-link`, `fiber-intrachunk` | one row per cluster: the position fit and (unless `--no-templates`) the median template |
| `.fibers.<method>.<g>[.<stage>]` | `fiber-session`, `fiber-stats` | `fiber-anchor-link` | npz: the fibers of a chunked sort ([stages.md](stages.md#fiber-anchor-link)) |
| `<out>.units.npz` | `fiber-intrachunk --emit-units`, `fiber-refit` | `fiber-link --from-units` | per-chunk unit signatures; `members`, `times`, `feat` as `KEY__flat` + `KEY__offsets` (above) |
| `.offsets.<g>.npy` | `fiber-realign` | `neuro_io`, `fiber-session`, `fiber-unmix` | float32 sub-sample shift per spike |
| `.realign.<g>[.<stage>].pending.npz` | `fiber-realign` | `fiber-realign` commit | shifts computed but not yet applied |
| `.adlp.<method>.<g>.npz` | `fiber-adlp` | — | the cutoff per spike and the parameters of the low-pass |
| `.rnd.<method>.<g>.<stage>` | `fiber-rounds` merge | — | binary `.clu` layout: the round each spike came from |
| `.doubtful.<method>.<g>.<stage>.tsv` | the cleaning stages (`fiber_doubtful`) | `fiber-view`, curation | `cluster kind source n level`; kinds `cut dirty small junk collision`; written even when empty |

## Tables of a stage (TSV unless said)

One row per cluster, unit or decision; the columns are in the file's header and in the stage's
section of [stages.md](stages.md).

| file | stage |
|---|---|
| `.cluster_tree.<method>.<g>.<stage>.tsv` | [`fiber-cluster`](stages.md#fiber-cluster) (the joins, band by band) |
| `.autoclean.…tsv` | [`fiber-autoclean`](stages.md#fiber-autoclean) |
| `.clean.…tsv`, `.polish.…tsv` | [`fiber-clean`](stages.md#fiber-clean), [`fiber-polish`](stages.md#fiber-polish) |
| `.sparse.…tsv` | [`fiber-sparse`](stages.md#fiber-sparse) |
| `.lmx.<g>.<stage>` | [`fiber-lowmix`](stages.md#fiber-lowmix) (the groups of each unit and where they went) |
| `.autosort.…tsv` | [`fiber-autosort`](stages.md#fiber-autosort) (each merge, its distance, ratio and veto) |
| `.cluster_overlap.<method>.<g>.<stage>.npz` | [`fiber-cluster --overlap-record 1`](stages.md#fiber-cluster) (each cluster of a band below that held spikes the band above labeled, and with `--chunk-min` each chunk's cluster with spikes in an overlap with a neighbour; read by `fiber-overlap-merge`, a temporary file in the `cluster-morpho` profile) |
| `.overlap_merge.…tsv` | [`fiber-overlap-merge`](stages.md#fiber-overlap-merge) (each candidate pair, its votes and the gates; for time chunks each pair judged, by step) |
| `.place_collided.…tsv` | [`fiber-place-collided`](stages.md#fiber-place-collided) (each collided spike: its unit, the partner and its lag, the fit about the peak, placed or not) |
| `.cells.…tsv` | [`fiber-cells`](stages.md#fiber-cells) (each child: the cluster it came from, its cell, its split, the distance to its cell and to the next one, close spike pairs found and expected, what to look at) |
| `.divide.…tsv` | [`fiber-divide`](stages.md#fiber-divide) (each parent asked: how deep the dip between its two heaps is, how often the spikes of a burst change sides, divided or not, into which sizes, told by which minutes; the parents put together) |
| `.sift.…tsv` | [`fiber-sift`](stages.md#fiber-sift) (each noisy spike: the cluster it came from, its unit, kind, likelihood, the second spike and its lag, what is left) |
| `.addrows.<g>.<stage>`, `.resadd` / `.spkadd` / `.fetadd[.<method>].<g>.<stage>` | [`fiber-pursue`](stages.md#fiber-pursue), [`fiber-partner-rows`](stages.md#fiber-partner-rows) and the stages made from theirs (the rows such a stage adds to the group's, and their places; neurosuite-3 `doc/ndmanager-plugins/formats/addedrows.md`). Klusters reads such a stage, and `fiber-partner-rows`, `fiber-cells`, `fiber-divide`, `fiber-sift` and `fiber-collide` do (0.200.0) |
| `.pursue.…tsv` | [`fiber-pursue`](stages.md#fiber-pursue) (each cluster's cut-off, the spikes added, the decoy and refractory counts) |
| `.partner_rows.…tsv` | [`fiber-partner-rows`](stages.md#fiber-partner-rows) (each unit: its limit, the partners that are not there, those that passed, the rows made for the named unit and for no unit) |
| `.recluster.…tsv`, `.collisions.…tsv` | [`fiber-recluster`](stages.md#fiber-recluster) |
| `.collide.…tsv` | [`fiber-collide`](stages.md#fiber-collide) (each second spike: the unit, the partner or -1, its lag and size, the score, what is left with one spike and with two; the clusters that are two units, and per pair the count found and expected) |
| `.mislabeled.…tsv` | [`fiber-collide`](stages.md#fiber-collide) (spikes another unit fits much better than their own; nothing is moved) |
| `.rdr.…tsv` | [`fiber-rdr`](stages.md#fiber-rdr) |
| `.cnn.…tsv`, `.cnn.….rejected.tsv`, `.cnn.….tidy.tsv` | [`fiber-cnn`](stages.md#fiber-cnn) (manifest, rejected, tidy) |
| `.unmix.…tsv` | [`fiber-unmix`](stages.md#fiber-unmix), [`fiber-unmix-children`](stages.md#fiber-unmix-children) |
| `.rounds.…tsv` | [`fiber-rounds`](stages.md#fiber-rounds) |
| `.decollide.…tsv` | [`fiber-decollide`](stages.md#fiber-decollide) |
| `.deconv.…tsv` | [`fiber-session`](stages.md#fiber-session) (deconvolution manifest) |
| `.env.<g>[.<tag>]`, `.nco.<g>[.<tag>]` | [`fiber-envelope`](stages.md#fiber-envelope) (per unit; per scored spike) |
| `.footprint.<method>.<g>.<stage>.tsv` / `.npz` | [`fiber-footprint`](stages.md#fiber-footprint) |
| `.qc.<method>.<g>.<variant>.csv` / `.html` | [`fiber-qc`](stages.md#fiber-qc) |
| `<base>.multishank.<N>.tsv` | [`fiber-session-multishank`](stages.md#fiber-session-multishank) |
| `.fiberview.<g>.<tag>.png` | [`fiber-view`](stages.md#fiber-view) |

`…` stands for `<method>.<g>.<stage>`.

## fiber-morpho

Described in [morphology.md](morphology.md). `<root>` is the session (not the signal base), so one
table serves every base of a session.

| file | written by | read by | layout |
|---|---|---|---|
| `<base>.fk-cpos.<method>.<g>.<stage>` | `fiber-morpho-localize` | `fiber-morpho-pack`, `-drift`, `fiber-morpho clu` | text: `#` header lines (probe, channels, table, axes), then one row per cluster and atom (`atom=-1` the whole cluster); depth along the shank from the first site, lateral from the probe face, x across the shank |
| `.morpho-audit.<method>.<g>.<stage>.tsv` | `fiber-morpho-localize` | — | TSV |
| `<root>.morpho-table.<g>.npz` | `fiber-morpho-localize` (cache) | `fiber-morpho-localize`, `-pack`, `-drift` | npz; `meta` JSON |
| `<root>.morpho-src.<g>.pyr.npz`, `.inter.npz` | `fiber-morpho-localize` / `-pack` (simulated cells, cache) | the same | npz |
| `.morpho-pack.<method>.<g>.<stage>.tsv` / `.npz` | `fiber-morpho-pack` (missing cells per noise level; their waveforms) | — | TSV / npz |
| `.morpho-cells.<method>.<g>.<stage>.tsv` | `fiber-morpho-pack` (the cells of the first packing) | — | TSV |
| `.morpho-clu.<method>.<g>.<stage>.tsv` | `fiber-morpho clu` (places, unplaced clusters, cells) | — | TSV |
| `.morpho-drift.<method>.<g>.<stage>.tsv` | `fiber-morpho-drift` | `fiber-autosort --drift`, `fiber-collide` | below |
| `.morpho-moves.<method>.<g>.<stage>.npz` | `fiber-morpho-drift` | `fiber-autosort --drift` | per cluster of that sort, each site's log amplitude at every shift over the one at the mean place, from its fixed place fitted to all times; its spike count, misfit and place (0.179.0) |

The drift table: `#` header lines, among them the sites along the shank
(`morpho_drift.SITES_HEAD`, read by `read_sites`), then `t_start_s t_end_s shift_um ...`; + = the
cells further from the first site.

## Caches, state and backups

Not results; safe to delete when no stage is running.

| file | what |
|---|---|
| `<file>.chunkshield` | `fiber_chunks`: a file's original while reserved ids shield spikes from chunked stages; put back at the end |
| `<state>.rid.npy` | `fiber_chunks`: the reserved id of each shielded spike |
| `.dedup.tmp`, `.dedup.old` | `fiber-refine` dedup: copies left by an interrupted run |
| `.bak` | `fiber-refiber`, `-refiberize`, `-microfiberize`: the hierarchy file they replaced |
| `.stalebkp` | `fiber-refine` dedup: a per-row file whose rows no longer match the `.res`, set aside instead of deleted |
| `<session>.fiber-kit.yaml` | the managed config `ndm_fiber-kit` writes from a profile and the overrides ([config.md](config.md)) |
