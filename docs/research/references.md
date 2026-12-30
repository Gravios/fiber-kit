# References

The papers behind the research section: those an entry of the [journal](journal-2026-12.md) was
written from, and those a measure or a stage of the [appendix](appendix-algorithms.md) goes back to.

**How to read it.**
- Every DOI below was resolved against its Crossref record on 2026-12-30 (title, first author and
  year compared); none is marked retracted there.
- **(not read in full)** after an entry means the paper was not read for this section: it is the
  place to look, and nothing in the journal or the appendix rests on a number taken from it.
- An entry without that mark was read for the journal entry named.  Two of those (Zanos 2011,
  Davis 2022) came as an automatic summary of their full text: check an exact number against the
  paper before it is reused.
- "Used in" names the journal entry (by number) or the appendix section.  A paper listed under an
  appendix section is the background of that measure; fiber-kit's code is its own and is not an
  implementation of the paper unless the line says so.

## Sorting, its tools and how far a sort can be trusted

1. Harris KD, Henze DA, Csicsvari J, Hirase H, Buzsáki G (2000). Accuracy of tetrode spike separation
   as determined by simultaneous intracellular and extracellular measurements. *J Neurophysiol*
   84:401–414. [doi:10.1152/jn.2000.84.1.401](https://doi.org/10.1152/jn.2000.84.1.401)
   (not read in full).
   Used in: the journal's rule that an earlier hand sort is a guide and no truth
   ([README](README.md)); entry 20.
2. Hazan L, Zugaro M, Buzsáki G (2006). Klusters, NeuroScope, NDManager: a free software suite for
   neurophysiological data processing and visualization. *J Neurosci Methods* 155:207–216.
   [doi:10.1016/j.jneumeth.2006.01.017](https://doi.org/10.1016/j.jneumeth.2006.01.017)
   (not read in full).
   Used in: the file family (`.res`, `.clu`, `.spk`, `.fet`) and the curation tool every entry works
   with.
3. Kadir SN, Goodman DFM, Harris KD (2014). High-dimensional cluster analysis with the masked EM
   algorithm. *Neural Comput* 26:2379–2394.
   [doi:10.1162/NECO_a_00661](https://doi.org/10.1162/NECO_a_00661) (not read in full).
   Used in: background of the KlustaKwik clustering that the guide sort and Klusters' recluster rest
   on.
4. Pachitariu M, Sridhar S, Pennington J, Stringer C (2024). Spike sorting with Kilosort4.
   *Nat Methods* 21:914–921.
   [doi:10.1038/s41592-024-02232-7](https://doi.org/10.1038/s41592-024-02232-7) (not read in full).
   Used in: background; a sorter built on template matching, for comparison with A.4 to A.11.
5. Buccino AP, Garcia S, Yger P (2022). Spike sorting: new trends and challenges of the era of
   high-density probes. *Prog Biomed Eng* 4:022005.
   [doi:10.1088/2516-1091/ac6b96](https://doi.org/10.1088/2516-1091/ac6b96) (not read in full).
   Used in: background; a review of the steps of a sorter.
6. Steinmetz NA, Aydin C, Lebedeva A, et al. (2021). Neuropixels 2.0: a miniaturized high-density
   probe for stable, long-term brain recordings. *Science* 372:eabf4588.
   [doi:10.1126/science.abf4588](https://doi.org/10.1126/science.abf4588) (not read in full).
   Used in: background of the drift questions (entries 8, 10); the probe the morphology steps are
   also meant for.

## Timing: refractory period, bursts, correlograms

7. Hill DN, Mehta SB, Kleinfeld D (2011). Quality metrics to accompany spike sorting of
   extracellular signals. *J Neurosci* 31:8699–8705.
   [doi:10.1523/JNEUROSCI.0971-11.2011](https://doi.org/10.1523/JNEUROSCI.0971-11.2011)
   (not read in full).
   Used in: A.2.1 and A.2.2, as the background of counting refractory violations against chance.
   The ratio of A.2.1 is fiber-kit's own form.
8. Harris KD, Hirase H, Leinekugel X, Henze DA, Buzsáki G (2001). Temporal interaction between
   single spikes and complex spike bursts in hippocampal pyramidal cells. *Neuron* 32:141–149.
   [doi:10.1016/S0896-6273(01)00447-0](https://doi.org/10.1016/S0896-6273(01)00447-0)
   (not read in full).
   Used in: A.2.3, A.2.4 and A.9, as the background of the complex-spike bursts of CA1 pyramidal
   cells that `follows` and `flips` look for; entries 13, 16 and 17.
9. Spivak L, Levi A, Sloin HE, Someck S, Stark E (2022). Deconvolution improves the detection and
   quantification of spike transmission gain from spike trains. *Commun Biol* 5:520.
   [doi:10.1038/s42003-022-03450-5](https://doi.org/10.1038/s42003-022-03450-5).
   Used in: entry 2 (read for it; not about the field potential).  Takes the autocorrelograms out of
   a pair's cross-correlogram, so that bursts distort it less: of use where A.2 judges a
   cross-correlogram between bursting cells.  Not built into fiber-kit.

## Cell types and the shape of the extracellular spike

10. Barthó P, Hirase H, Monconduit L, Zugaro M, Harris KD, Buzsáki G (2004). Characterization of
    neocortical principal cells and interneurons by network interactions and extracellular features.
    *J Neurophysiol* 92:600–608.
    [doi:10.1152/jn.01170.2003](https://doi.org/10.1152/jn.01170.2003) (not read in full).
    Used in: entries 10, 20 and 21, as the background of calling a cluster pyramidal or fast by the
    width of its mean waveform.  The limit of 0.45 ms on a 32-sample record is the journal's own.
11. Henze DA, Borhegyi Z, Csicsvari J, Mamiya A, Harris KD, Buzsáki G (2000). Intracellular features
    predicted by extracellular recordings in the hippocampus in vivo. *J Neurophysiol* 84:390–400.
    [doi:10.1152/jn.2000.84.1.390](https://doi.org/10.1152/jn.2000.84.1.390) (not read in full).
    Used in: entries 3, 10 and 11, as the background of how the size and shape of an extracellular
    spike depend on the cell and on its distance.
12. Molden S, Moldestad O, Storm JF (2013). Estimating extracellular spike waveforms from CA1
    pyramidal cells with multichannel electrodes. *PLoS ONE* 8:e82141.
    [doi:10.1371/journal.pone.0082141](https://doi.org/10.1371/journal.pone.0082141).
    Used in: entry 2.
13. Bezaire MJ, Raikov I, Burk K, Vyas D, Soltesz I (2016). Interneuronal mechanisms of hippocampal
    theta oscillations in a full-scale model of the rodent CA1 circuit. *eLife* 5:e18566.
    [doi:10.7554/eLife.18566](https://doi.org/10.7554/eLife.18566) (not read in full).
    Used in: the cell models behind the simulated waveforms of entries 2 and 14
    ([../morphology.md](../morphology.md)).

## Collisions and template fits

14. Pillow JW, Shlens J, Chichilnisky EJ, Simoncelli EP (2013). A model-based spike sorting algorithm
    for removing correlation artifacts in multi-neuron recordings. *PLoS ONE* 8:e62123.
    [doi:10.1371/journal.pone.0062123](https://doi.org/10.1371/journal.pone.0062123)
    (not read in full).
    Used in: A.7 and A.11, as the background of fitting overlapping spikes as a sum of templates.
15. Franke F, Quian Quiroga R, Hierlemann A, Obermayer K (2015). Bayes optimal template matching for
    spike sorting – combining fisher discriminant analysis with optimal filtering. *J Comput
    Neurosci* 38:439–459.
    [doi:10.1007/s10827-015-0547-7](https://doi.org/10.1007/s10827-015-0547-7) (not read in full;
    a correction to it is registered as doi:10.1007/s10827-015-0555-7).
    Used in: A.11.1, as the background of a matched filter with the noise covariance; the `botm`
    mode of neurosuite-3's strip is named after it.
16. Hall NJ, Herzfeld DJ, Lisberger SG (2021). Evaluation and resolution of many challenges of neural
    spike sorting: a new sorter. *J Neurophysiol* 126:2065–2090.
    [doi:10.1152/jn.00047.2021](https://doi.org/10.1152/jn.00047.2021) (not read in full).
    Used in: A.11.1 and entries 4, 15 and 18, as the background of fitting two templates jointly
    when their spikes are a few samples apart.
17. Garcia S, Buccino AP, Yger P (2022). How do spike collisions affect spike sorting performance?
    *eNeuro* 9:ENEURO.0105-22.2022.
    [doi:10.1523/ENEURO.0105-22.2022](https://doi.org/10.1523/ENEURO.0105-22.2022)
    (not read in full).
    Used in: entry 18 and A.11, as the background of how much collisions cost a sorter.
18. Boussard J, Windolf C, Hurwitz C, et al. (2023). DARTsort: a modular drift tracking spike sorter
    for high-density multi-electrode probes. *bioRxiv* (preprint, not peer reviewed).
    [doi:10.1101/2023.08.11.553023](https://doi.org/10.1101/2023.08.11.553023) (not read in full).
    Used in: entry 1, as the background of a spike's window with the other spikes' fits taken out
    (the collision-cleaned waveform of neurosuite-3's strip).

## The part of a spike in the field potential (entry 2, A.12.5)

19. Zanos TP, Mineault PJ, Pack CC (2011). Removal of spurious correlations between spikes and local
    field potentials. *J Neurophysiol* 105:474–486.
    [doi:10.1152/jn.00642.2010](https://doi.org/10.1152/jn.00642.2010).
    Used in: entry 2; A.12.5 is the local, linear form of its model.
20. Davis ZW, Muller L, Reynolds JH (2022). Spontaneous spiking is governed by broadband
    fluctuations. *J Neurosci* 42:5159–5172.
    [doi:10.1523/jneurosci.1899-21.2022](https://doi.org/10.1523/jneurosci.1899-21.2022).
    Used in: entry 2.
21. Banaie Boroujeni K, Tiesinga P, Womelsdorf T (2020). Adaptive spike-artifact removal from local
    field potentials uncovers prominent beta and gamma band neuronal synchronization. *J Neurosci
    Methods* 330:108485.
    [doi:10.1016/j.jneumeth.2019.108485](https://doi.org/10.1016/j.jneumeth.2019.108485).
    Used in: entry 2.
22. Schomburg EW, Anastassiou CA, Buzsáki G, Koch C (2012). The spiking component of oscillatory
    extracellular potentials in the rat hippocampus. *J Neurosci* 32:11798–11811.
    [doi:10.1523/JNEUROSCI.0656-12.2012](https://doi.org/10.1523/JNEUROSCI.0656-12.2012).
    Used in: entry 2.
23. Belluscio MA, Mizuseki K, Schmidt R, Kempter R, Buzsáki G (2012). Cross-frequency phase–phase
    coupling between theta and gamma oscillations in the hippocampus. *J Neurosci* 32:423–435.
    [doi:10.1523/JNEUROSCI.4122-11.2012](https://doi.org/10.1523/JNEUROSCI.4122-11.2012).
    Used in: entry 2.
24. Waldert S, Lemon RN, Kraskov A (2013). Influence of spiking activity on cortical local field
    potentials. *J Physiol* 591:5291–5303.
    [doi:10.1113/jphysiol.2013.258228](https://doi.org/10.1113/jphysiol.2013.258228)
    (not read in full).
    Used in: entry 2.
25. Le Cam S, Jurczynski P, Jonas J, Koessler L, Colnat-Coulbois S, Ranta R (2023). A Bayesian
    approach for simultaneous spike/LFP separation and spike sorting. *J Neural Eng* 20:026027.
    [doi:10.1088/1741-2552/acc210](https://doi.org/10.1088/1741-2552/acc210) (not read in full).
    Used in: entry 2.

## Electrodes (entry 14)

26. Nelson MJ, Pouget P, Nilsen EA, Patten CD, Schall JD (2008). Review of signal distortion through
    metal microelectrode recording circuits and filters. *J Neurosci Methods* 169:141–157.
    [doi:10.1016/j.jneumeth.2007.12.010](https://doi.org/10.1016/j.jneumeth.2007.12.010).
    Used in: entry 14.
27. Neto JP, Baião P, Lopes G, et al. (2018). Does impedance matter when recording spikes with
    polytrodes? *Front Neurosci* 12:715.
    [doi:10.3389/fnins.2018.00715](https://doi.org/10.3389/fnins.2018.00715).
    Used in: entry 14.

## Named elsewhere in the documentation, without a checked record

- Omlor L, Giese MA (2011). Anechoic blind source separation using Wigner marginals. *J Mach Learn
  Res* 12 (not read in full).  The model behind the drift-warp veto of [../methods.md](../methods.md);
  Crossref returned no record for it, so no link is given.
- "SLAy (2025)", named in [../methods.md](../methods.md) beside the burst signature of the
  cross-correlogram: no record was found for it, so it is not listed.

## Adding a reference

Resolve the DOI before it goes in, compare title, first author and year with the paper meant, and
say whether it was read in full.  Give the entry or the appendix section it is used in, and what
for, in one line.
