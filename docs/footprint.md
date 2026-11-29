# Whole-probe unit footprints (`fiber-footprint`)

A unit is sorted on its own spike group's channels. A large cell, or one between two shanks, also
reaches the other shanks of the probe. One spike there is far below the noise; the average of n
spikes is not, because the noise of an average falls as 1/sqrt(n) (100x for 10,000 spikes). That
far field is what constrains **where** a cell is: on the Buzsaki64, with eight shanks 200 um apart
at the same depth, a unit seen on two shanks can be placed between them; a unit seen on one cannot
be told from a larger cell farther away. On a probe that covers the dendrites (Neuropixels), the
same footprint also constrains **what** the cell is (see [morphology.md](morphology.md#what-a-probe-can-resolve-fiber-morpho-identify)).

`fiber-footprint` computes, for every unit of one group, its average waveform on every channel of
every spike group, with the part its co-firing neighbours put there taken out.

```bash
fiber-footprint <session> 8 --clu-method stderiv --clu-stage fc_unmix_h
fiber-footprint <session> 8 --in-clu path/to/curated.clu.8 --units 12,31,78
```

It reads the `.fil` (or `--signal`), the group's `.res` and `.clu`, and every other group's `.res`
(for the isolation below). Nothing is written into the session's sort.

## Co-firing: the two controls

Cells that fire with the unit leave their spikes in the average at the unit's times. On a far
channel, where the unit's own signal is a few counts, that can be the larger part. Two controls:

1. **Isolation from other detections (`--isolate-ms`, default 1.3 ms, about one window).** For each
   group's channels, only the unit's spikes with **no detection of that group** within +-1.3 ms are
   averaged. A detection within `--same-ms` (0.2 ms) is the same spike seen on that shank and does
   not count, so a large cell detected on two shanks keeps its spikes. This removes cells that are
   locked to the unit within a millisecond or two, as long as they are detected.
2. **Shifted-time control (`--shift-ms`, default 5 ms).** The average at t - 5 ms and t + 5 ms is
   subtracted. It removes co-firing that is broad on that scale (theta, slow modulation, a residue of
   the common reference). It cannot remove a locked cell: that cell's spike is inside the window at t
   and nowhere near t +- 5 ms, which is why control 1 exists.

**What stays in the average:** co-firing of cells too small to be detected, and a cell firing within
`--same-ms` of the unit, which no averaging can separate from the unit's own far field. Isolation
costs spikes: every unrelated detection near a unit spike removes it from that group's average (about
9 % in the synthetic test, with 35 Hz of other detections on the shank). The spikes used per group are
in the `.npz` (`n`).

## Is the unit on a channel?

The noise level comes from random times: two averages of as many windows at random times, their
difference scaled to the footprint's null variance (`F = A - (C1 + C2)/2` has variance 1.5 sigma^2/n,
the difference of two random means 2 sigma^2/n), the median of `--null-reps` (3) draws. A channel
carries the unit when the footprint's peak-to-peak exceeds `--k` (3) times that noise peak-to-peak.
Random windows contain the background activity of the recording, so the noise is the recording's,
not a white-noise ideal.

## Output

`<base>.footprint.<method>.<group>[.<stage>].npz` and `.tsv`, in the group's file location (a units
session's group directory, as every other group file). Values are the `.fil`'s int16 counts.

| npz key | shape | |
|---|---|---|
| `units` | (u,) | cluster ids |
| `n` | (u, g) | spikes used for each group's channels (after isolation) |
| `groups`, `channels`, `chan_group` | (g,), (c,), (c,) | the spike groups, the global channel ids, each channel's group |
| `A`, `C`, `F` | (u, nsamp, c) | raw average, control, footprint `F = A - C` |
| `ptp`, `noise_ptp`, `sig` | (u, c) | peak-to-peak of F, the noise peak-to-peak, `ptp > k * noise_ptp` |
| `peak_channel`, `own_group`, `shift`, `k`, `nsamp`, `peak` | | |

The `.tsv` has one row per unit:

| column | |
|---|---|
| `n`, `n_min_group` | spikes used on the unit's own group, and the fewest on any group |
| `peak_channel`, `peak_group`, `peak_ptp` | where the footprint is largest |
| `control_frac` | ptp of the control C over ptp of the raw average A on the peak channel: how much of the raw average was co-firing there. Near 0 for a well isolated unit |
| `groups_with_signal`, `n_sig_channels` | the groups and the number of channels that carry the unit |
| `other_groups`, `two_shank` | groups other than the unit's own with signal; 1 if there is one |

```python
import numpy as np
z = np.load("session.footprint.stderiv.8.fc_unmix_h.npz")
i = list(z["units"]).index(78)
far = z["chan_group"] != 8
print(z["channels"][far][z["sig"][i][far]])        # the other shanks' channels unit 78 reaches
F78 = z["F"][i]                                      # (nsamp, channels): the footprint itself
```

## Reading it

- **`two_shank = 1`**: the units whose position the Buzsaki64 constrains. These are the ones to
  localize and to fit with the morphology library.
- **`control_frac` high on the peak channel**: the unit's own average is mixed with co-firing even
  where it is largest. Look at the unit's cross-correlograms before trusting its far field.
- **Signal on a far shank in every unit of a group**: suspect the reference (a common signal the
  shifted control removes only if it is slow) or an unsorted large cell; compare with `--shift-ms`
  larger and with `--isolate-ms 0`.
- **A unit with signal on a shank where it has no business** (no gradient across that shank's sites):
  co-firing of undetected cells. Isolation cannot help; fewer, better-isolated spikes (`--units`, a
  cleaner stage) can.

## Next: measuring the model error

The morphology model's own error, not the noise, decides how much a probe can resolve
([morphology.md](morphology.md#what-a-probe-can-resolve-fiber-morpho-identify)). The footprints are
the data to measure it on: fit each two-shank unit's footprint with the reconstruction library and
take the residual. No command does that fit on whole-probe footprints yet; `fiber-morpho localize`
fits one group's channels.
