# fiber-kit roadmap

Planned work that is not yet scheduled. Each item points to its design document; an item moves to
the [CHANGELOG](../CHANGELOG.md) when it ships. Items are not in priority order.

| item | status | plan |
|---|---|---|
| High-density probes (Neuropixels): tiles, spatial-profile assignment, drift field | design, reviewed 2026-12-10 against the cleaning rounds (section 10); decided that day: drift from the spikes (detected once across the shank, depth x amplitude maps registered; rigid first), one field for all rounds, the NP 1.0 sample offset measured instead of required; open: subtraction per event, what of a base outlives its strip, candidates from neighbouring tiles; built: the NP 2.0 four-shank geometry and `fiber-morpho identify` (0.76.0); the sorting design not started. First step without new data: phases 0 and 0b | [neuropixels-plan.md](neuropixels-plan.md), [neuropixels-cluster-morpho.md](neuropixels-cluster-morpho.md) (2026-12-19: the `cluster-morpho` profile on the probe) |
| Cleaning rounds (`fiber-rounds`, 0.106): first run on a real session (0316 group 7 or 8, neurosuite-3's two-round template) | built and checked on synthetic groups only | [stages.md](stages.md) (`fiber-rounds`) |
| Cleaning rounds, to build (agreed 2026-12-10): the curated sort read from a pointer in neurosuite-3's `.lineage` (today: the assign stage, else the newest `.clu` that fits); the base's parent from the lineage through one reader shared with neurosuite-3, not from its name; more than two rounds as one sort, along the lineage; both units of a collision; **the merge written onto the newest base** (it has its signal, so Klusters can realign and re-featurize the merged sort); `.rnd` and the manifest in `contract.yaml` | not started | neurosuite-3 `doc/dev/ROADMAP.md`, "Cleaning rounds: what is left" |
| Morphology model error from real footprints: fit the 64-channel averages of `fiber-footprint` with the reconstruction library | not started; `fiber-footprint` (0.75.0) gives the data | [footprint.md](footprint.md), [morphology.md](morphology.md#what-a-probe-can-resolve-fiber-morpho-identify) |
| Python version upgrade, target 3.15 | deferred, 2026-11-27 | [python-upgrade-plan.md](python-upgrade-plan.md) |

## Python version upgrades

**Status:** deferred (2026-11-27). **Target: Python 3.15**; 3.14 only as an interim stop if a
dependency blocks 3.15. The review found no speed gain for fiber-kit (the work is in numpy/BLAS). The
gains are faster `fiber-*` start-up (lazy imports), a profiler that attaches to a running job, and
small pool/CLI APIs. None of that justifies the move yet.

**Order when picked up** (each step stands alone; details in the plan):

1. Pass `mp_context` explicitly to the three process pools (`fiber_session`, `fiber_refine`,
   `fiber_stochastic`). Since 3.14 the Linux default is `forkserver`, not `fork`; this step makes
   fiber-kit's behaviour independent of the Python version. **Do this before anyone runs fiber-kit
   on 3.14 or 3.15.**
2. Make `requires-python` true: raise it from `>=3.9` (end-of-life, and no longer installable with
   current dependencies) to the oldest tested version.
3. Add 3.15 and 3.14 to CI next to 3.12, to find missing wheels (numba first).
4. Measure lazy imports on 3.15 (`PYTHON_LAZY_IMPORTS=all`); if worth it, add `__lazy_modules__` to
   the entry modules. It is a no-op on older Pythons, so it can ship before the floor moves.
5. Run the workstations on 3.15; compare with `fiber-bench`; profile one long run with Tachyon
   (`--mode gil` decides step 7).
6. Raise the floor to 3.15 to use the `lazy` keyword, `Executor.map(buffersize=)`,
   `terminate_workers()`, `frozendict` and `sentinel` without version checks.
7. Later, a separate project: evaluate the free-threaded build (thread pools sharing the memmaps),
   once every dependency ships free-threaded wheels and step 5 shows time spent holding the GIL.

**Revisit when:** every dependency has 3.15 wheels; a dependency drops 3.12; the workstations move
to a newer Python; CLI start-up or a long run that needs profiling becomes a problem; or at the
yearly review after each October CPython release (next: 3.16, October 2027). **Hard deadline:**
before Python 3.12 reaches end-of-life in October 2028.
