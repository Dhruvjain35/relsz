<div align="center">

# RelSz

**A causal, patient-relative seizure detector for scalp EEG**

[![Held-out TUSZ F1](https://img.shields.io/badge/held--out%20TUSZ%20F1-0.720-0969da)](#results-at-a-glance)
[![False alarms](https://img.shields.io/badge/false%20alarms-1.9%20per%2024%20h-0969da)](#results-at-a-glance)
[![Causal](https://img.shields.io/badge/causal-runs%20on%20a%20live%20stream-2da44e)](#method)
[![Runs on CPU](https://img.shields.io/badge/runs%20on-CPU%2C%20offline-6e7781)](#use)
[![SzCORE format](https://img.shields.io/badge/format-SzCORE-6e7781)](https://epilepsybenchmarks.com)
[![License](https://img.shields.io/badge/license-CC%20BY--NC%204.0-6e7781)](LICENSE)

[Results](#results-at-a-glance) | [Use](#use) | [Method](#method) | [Evaluation](#evaluation) | [Limitations](#limitations)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tusz_f1_dark.svg">
  <img alt="Event F1 of six seizure detectors on the held-out TUSZ evaluation set. RelSz 0.5.0 is highest at 0.720, with 1.9 false alarms per 24 h." src="assets/tusz_f1_light.svg" width="800">
</picture>

</div>

Guhan Venkat (Independent). Contact: guhan.venkatachalapathi@gmail.com

RelSz is a seizure detection algorithm for long-term scalp electroencephalography (EEG). It is packaged in the
format of the SzCORE benchmark (https://epilepsybenchmarks.com): it reads one EDF recording and writes one annotation
file. This repository contains the inference code, the trained weights and the container definition. It does not
contain training code or any EEG data.

The detector is causal. The alarm state at any second depends only on samples recorded up to that second, so
processing a stored recording gives the same output as processing it as a stream.

## Results at a glance

On the 43 patients of the TUSZ v2.0.6 evaluation set (128.6 h of EEG, 282 seizures), held out from training and read
once for this release after the method, the ensemble and the alarm rule were fixed on the development set:

| Rank by F1 | Detector | Event F1 | False alarms per 24 h | Causal |
|---|---|---|---|---|
| 1 | **RelSz 0.5.0 (this release)** | **0.720** | **1.9** | yes |
| 2 | RelSz 0.4.0 | 0.704 | 3.2 | yes |
| 3 | RelSz 0.3.0 | 0.686 | 9.7 | yes |
| 4 | LookAroundNet, retrained on TUSZ (3-model ensemble) | 0.674 | 6.8 | no |
| 5 | LookAroundNet, past-only context | 0.643 | 10.5 | yes |
| 6 | SeizureTransformer, top-ranked entry of the 2025 SzCORE challenge | 0.476 | 22.4 | no |

- **Event F1 0.720 at 1.9 false alarms per 24 h.** Precision is 0.91 (per patient, the share of alarms that matched
  a seizure, averaged). One of the 13 patients without seizures received an alarm.
- **Highest F1 and fewest false alarms of the six detectors tested on the same patients, and the highest precision
  of the five with precision reported** (table under Evaluation). Sensitivity, 0.68, is lower than that of RelSz 0.3.0
  (0.86), LookAroundNet (0.74) and RelSz 0.4.0 (0.70).
- **Against SeizureTransformer, the top-ranked entry of the 2025 SzCORE challenge:** F1 0.720 against 0.476, a
  difference of +0.243 (95% confidence interval +0.124 to +0.376), with about a twelfth of its false alarms (1.9
  against 22.4 per 24 h). RelSz scored higher on 20 patients and lower on 4.
- **Causal.** RelSz runs on a live stream. SeizureTransformer and the released LookAroundNet also read samples that
  come after the second they score.
- The difference from LookAroundNet (+0.046, 95% confidence interval -0.065 to +0.165) is not separated from zero.
  These results were computed by the author; an independent run on the SzCORE benchmark is pending.

**Research collaboration.** Seizure research with Dr. Tobias Loddenkemper, Boston Children's Hospital and Harvard
Medical School.

**Versions.** This is version 0.5.0, a two-key alarm that combines the networks of versions 0.3.0 and 0.4.0, both
trained on the TUH EEG Seizure Corpus (TUSZ). Versions 0.4.0, 0.3.0 and 0.2.0 remain available as the images
`ghcr.io/guhan-venkat/relsz:0.4.0`, `:0.3.0` and `:0.2.0`; their code, weights, descriptions and results are in this
repository's history.

## Method

1. Input. A recording with the 19 electrodes of the international 10-20 system (unipolar), or with the 18 derivations
   of the longitudinal bipolar (double banana) montage, sampled at 256 Hz. Unipolar input is converted to the 18
   bipolar derivations.
2. Filtering. A causal fourth-order Butterworth band-pass filter, 0.5 to 70 Hz.
3. Spectral representation. For each channel, the log power spectrum of a 2 s Hann window is computed every second
   and averaged into 40 bands of 1 Hz width between 0.5 and 40.5 Hz.
4. Two views of each spectrum (80 values per channel and second).
   - Relative: from each channel and band, the median over the preceding five minutes of the same channel and band is
     subtracted (computed on 10 s block means).
   - Absolute: the log power itself, standardised per band with constants from the training set. During training, one
     random shift of the overall log-power level was added to this view in every training window, so the networks use
     the shape of the spectrum and its contrast with the relative view, but not the recording's overall amplitude
     (which differs with age and equipment).
5. Networks. Nine convolutional networks are evaluated and their output probabilities are averaged: three channel-set
   networks (shared spectral encoder, causal dilated temporal convolutions per channel, mean and maximum pooling over
   the channels that are present, further causal temporal convolutions), three with a second branch over the
   left-minus-right differences of the eight homologous derivation pairs, and three channel-set networks trained with
   an additional per-channel seizure target (not used at inference). The receptive field is 27 s.
6. Electrode consensus. The ensemble is run once for each of the 19 electrodes with that electrode's derivations
   removed (treated as absent channels). The score of each second is the minimum over these 19 runs, so an alarm cannot
   rest on a single electrode. This is the version 0.4.0 score ("key 2").
7. Second key. The nine networks of version 0.3.0 (relative view only, no electrode consensus) are averaged ("key 1";
   more sensitive, more false alarms).
8. Alarm rule. No alarm is raised in the first 60 s of a recording. After that, the alarm is on in every second in
   which the 3 s trailing means of both keys are at or above 0.8. Alarm onsets are not moved backwards in time. The
   rule was chosen on the TUSZ development set by two-fold cross-validation over patients.

## Training data and model selection

| Dataset | Patients | Use |
|---|---|---|
| TUSZ v2.0.6, training set | 579 | training |
| TUSZ v2.0.6, development set | 53 | choice of the method, of the ensemble and of the alarm rule |
| Siena Scalp EEG Database (PhysioNet) | 14 adults | minimum score required in the choice; not used for training |
| CHB-MIT Scalp EEG Database (PhysioNet), 7 patients | 7 | minimum score required in the choice; not used for training |
| TUSZ v2.0.6, evaluation set | 43 | held-out evaluation, read once for this release after it was frozen |

Each network was trained for 12,000 steps with AdamW (learning rate 0.001, one-cycle schedule, weight decay 0.01) on
60 s windows of the TUSZ training set, with a random subset of channels per batch; three seeds per network type. The
release was chosen among eight pre-declared options by a rule fixed before their results: a development F1 of at
least 0.50 on Siena and 0.55 on the 7 CHB-MIT patients, then the highest mean of the development F1 at the chosen rule
and the best development F1 with at most 10 false alarms per 24 h. The alarm rule is the one with the fewest false
alarms among rules within 0.02 of the highest development F1.

Use of the TUH EEG Corpus is governed by its own data agreement with the Neural Engineering Data Consortium (Temple
University). No TUH data, and nothing derived from individual TUH recordings other than the network weights and the
per-band standardisation constants, are included in this repository.

## Evaluation

All results use the event-based scoring of SzCORE (`szcore-evaluation` 0.0.7, default settings) and are means over
subjects, as on the SzCORE leaderboard, unless marked pooled.

### Held-out TUSZ evaluation set

43 patients, 128.6 h of EEG, 282 reference seizure events; 13 patients have no seizure.

| Detector | Causal | F1 | Sensitivity | Precision | False alarms per 24 h | Patients without seizures alarmed | Median latency |
|---|---|---|---|---|---|---|---|
| RelSz 0.5.0 (this release) | yes | 0.720 | 0.68 | 0.91 | 1.9 | 1 of 13 | 16 s |
| RelSz 0.4.0 | yes | 0.704 | 0.70 | 0.87 | 3.2 | 2 of 13 | 14 s |
| RelSz 0.3.0 | yes | 0.686 | 0.86 | 0.72 | 9.7 | 7 of 13 | 15 s |
| LookAroundNet, TUSZ-only, retrained from its released code (3-model ensemble) | no | 0.674 | 0.74 | 0.80 | 6.8 | 2 of 13 | 10 s |
| LookAroundNet, retrained with past-only context, read causally | yes | 0.643 | | | 10.5 | 4 of 13 | 30 s |
| SeizureTransformer, published weights and settings | no | 0.476 | 0.58 | 0.58 | 22.4 | 4 of 13 | 6 s |

Differences in F1 (RelSz 0.5.0 minus the other detector), with 95% confidence intervals from a paired bootstrap over
patients:

- SeizureTransformer: +0.243 (+0.124 to +0.376).
- LookAroundNet (offline ensemble): +0.046 (-0.065 to +0.165); not separated.
- LookAroundNet (causal): +0.077 (-0.051 to +0.213); not separated.
- RelSz 0.3.0: +0.034 (-0.086 to +0.161); not separated. Version 0.5.0 has a fifth of 0.3.0's false alarms and higher
  precision, and lower sensitivity.
- RelSz 0.4.0: +0.015 (-0.022 to +0.072); not separated.

Versions 0.4.0 and 0.5.0 were each read once on the evaluation set. Allowing for those two readings, neither is
separated from LookAroundNet.

SeizureTransformer (Wu, Zhao and Yener, arXiv:2504.00336) is the highest-ranked entry of the 2025 SzCORE challenge; it
was run from its public SzCORE container. LookAroundNet (Sverrisson and Gudmundsson, arXiv:2601.06016) was retrained
here from its released code on the TUSZ training set only; its published results also use a private dataset, which
could not be included.

The following points are needed to interpret the table.

- The evaluation set was read for this release once, after the method, the ensemble and both rules had been fixed on
  the development set. It had been read before for earlier versions and for the comparators.
- The method was developed over many development-set experiments; development scores are optimistic, and every
  detector scored higher on the evaluation set than on the development set.
- All results come from one corpus, recorded at one hospital.

### Other populations (used in model selection)

| Population | F1 | False alarms per 24 h |
|---|---|---|
| TUSZ development set, 53 patients | 0.484 | 15.7 |
| Siena, 14 adults | 0.575 | 1.2 |
| CHB-MIT, 7 patients | 0.655 | 0.8 |

## Use

With Docker, as the SzCORE benchmark runs it:

```
docker run --rm --network none \
  -v /path/to/recordings:/data -v /path/to/results:/output \
  -e INPUT=recording.edf -e OUTPUT=recording.tsv \
  ghcr.io/guhan-venkat/relsz:0.5.0
```

From source (Python 3.10 or later):

```
pip install .
python -m relsz recording.edf recording.tsv
```

The output is a tab-separated annotation file in the SzCORE format. Because of the 19 electrode-removed runs,
processing one hour of EEG takes about 90 s with ten CPU threads (about 40 times faster than real time). No GPU and no
network access are required at run time.

## Limitations

- The detector raises about 2 false alarms per 24 h on the TUSZ evaluation set; a rate near 1 per 24 h at high
  sensitivity is the usual clinical goal.
- Its sensitivity on the TUSZ evaluation set (0.68) is lower than version 0.3.0's (0.86).
- The median detection latency on the TUSZ evaluation set was 16 s after the annotated onset.
- The detector expects the standard 10-20 scalp montage and has not been validated on other electrode layouts or on
  neonatal EEG.
- Performance on data from centres not represented in model selection has not been measured by the author. The
  SzCORE benchmark evaluates submissions on such data.
- The software is a research implementation. It is not a medical device and must not be used for clinical decisions.

## References

- Dan J, Pale U, Amirshahi A, et al. SzCORE: A Seizure Community Open-source Research Evaluation framework for the
  validation of EEG-based automated seizure detection algorithms. Epilepsia (2024). doi:10.1111/epi.18113.
- Dan J, Shahbazinia A, Kechris C, Atienza D. Quantifying the Generalization Gap in Seizure Detection: A Large-Scale
  Empirical Benchmark via the SzCORE Challenge. arXiv:2505.18191.
- Wu K, Zhao Z, Yener B. Large EEG-U-Transformer for Time-Step Level Detection Without Pre-Training.
  arXiv:2504.00336. (SeizureTransformer.)
- Sverrisson T, Gudmundsson S. LookAroundNet. arXiv:2601.06016 (code: github.com/ths220/lookaroundnet).
- Shah V, von Weltin E, Lopez S, et al. The Temple University Hospital Seizure Detection Corpus. Frontiers in
  Neuroinformatics 12:83 (2018).
- Obeid I, Picone J. The Temple University Hospital EEG Data Corpus. Frontiers in Neuroscience 10:196 (2016).
- Detti P, Vatti G, Zabalo Manrique de Lara G. EEG Synchronization Analysis for Seizure Prediction: A Study on Data
  of Noninvasive Recordings. Processes 8(7):846 (2020). Siena Scalp EEG Database, PhysioNet.
- Shoeb A. Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment. PhD thesis,
  Massachusetts Institute of Technology (2009). CHB-MIT Scalp EEG Database, PhysioNet.

## Licence

Code and weights are released under the Creative Commons Attribution-NonCommercial 4.0 International licence
(CC BY-NC 4.0). See `LICENSE`. The weights were trained on TUH EEG data under the NEDC data agreement; their release was
confirmed by the corpus maintainers on the condition that no original data is released in any form.
