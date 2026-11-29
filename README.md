# RelSz: a causal, patient-relative seizure detector for scalp EEG

Guhan Venkat (Independent). Contact: guhan.venkatachalapathi@gmail.com

RelSz is a seizure detection algorithm for long-term scalp electroencephalography (EEG). It is packaged in the
format of the SzCORE benchmark (https://epilepsybenchmarks.com): it reads one EDF recording and writes one annotation
file. This repository contains the inference code, the trained weights and the container definition. It does not
contain training code or any EEG data.

The detector is causal. The alarm state at any second depends only on samples recorded up to that second, so
processing a stored recording gives the same output as processing it as a stream.

**Versions.** This is version 0.3.0, trained on the TUH EEG Seizure Corpus (TUSZ). Version 0.2.0, trained on the
Siena and SeizeIT2 datasets without any TUH data, remains available as the image `ghcr.io/guhan-venkat/relsz:0.2.0`;
its code, weights, description and results are in this repository's history (commit `0d7d209`).

## Method

1. Input. A recording with the 19 electrodes of the international 10-20 system (unipolar), or with the 18 derivations
   of the longitudinal bipolar (double banana) montage, sampled at 256 Hz. Unipolar input is converted to the 18
   bipolar derivations.
2. Filtering. A causal fourth-order Butterworth band-pass filter, 0.5 to 70 Hz.
3. Spectral representation. For each channel, the log power spectrum of a 2 s Hann window is computed every second
   and averaged into 40 bands of 1 Hz width between 0.5 and 40.5 Hz.
4. Patient-relative normalisation. From each channel and band, the median over the preceding five minutes of the
   same channel and band is subtracted (computed on 10 s block means). The network therefore receives the deviation
   of the EEG from the recent baseline of the same recording, not its absolute power.
5. Networks. Nine convolutional networks are evaluated and their output probabilities are averaged.
   - Three networks (82,161 parameters each) encode the 40-band spectrum of every channel with a shared encoder,
     apply causal dilated temporal convolutions per channel, pool over the channels that are present (mean and
     maximum), and apply further causal temporal convolutions to produce one logit per second.
   - Three networks (136,001 parameters each) have the same structure and a second branch. The second branch receives
     the difference between the relative spectra of the eight homologous left and right bipolar derivations.
   - Three networks (82,161 parameters each) have the structure of the first group and were trained with an
     additional per-channel seizure target. The per-channel output is not used at inference.
   - The receptive field is 27 s. The ensemble has 900,969 parameters.
6. Alarm rule. No alarm is raised in the first 60 s of a recording, because the baseline is not yet defined. After
   that, the alarm is on in every second in which the averaged probability is at or above 0.9. Alarm onsets are not
   moved backwards in time.

The signal path (steps 1 to 4) and the network structures are those of version 0.2.0.

## Training data and model selection

| Dataset | Patients | Use |
|---|---|---|
| TUSZ v2.0.6, training set | 579 | training |
| TUSZ v2.0.6, development set | 53 | choice of the ensemble and of the alarm rule |
| Siena Scalp EEG Database (PhysioNet) | 14 adults | minimum score required in the choice of the ensemble; not used for training |
| CHB-MIT Scalp EEG Database (PhysioNet), 7 patients | 7 | minimum score required in the choice of the ensemble; not used for training |
| TUSZ v2.0.6, evaluation set | 43 | held-out evaluation, read once after the model was frozen |

Each network was trained for 12,000 steps with AdamW (learning rate 0.001, one-cycle schedule, weight decay 0.01) on
60 s windows of the TUSZ training set, with a random subset of channels drawn per batch. Three random seeds were
trained for each of the three network types. The ensemble was the one with the highest development F1 among
ensembles of three-seed groups that kept an F1 of at least 0.50 on Siena and 0.55 on the 7 CHB-MIT patients. The alarm
rule was chosen on the development set as the rule with the fewest false alarms among those within 0.02 of the
highest development F1.

Use of the TUH EEG Corpus is governed by its own data agreement with the Neural Engineering Data Consortium (Temple
University). No TUH data, and nothing derived from individual TUH recordings other than the network weights, are
included in this repository.

## Evaluation

All results use the event-based scoring of SzCORE (`szcore-evaluation` 0.0.7, default settings) and are means over
subjects, as on the SzCORE leaderboard.

### Held-out TUSZ evaluation set

The 43 patients of the TUSZ v2.0.6 evaluation set comprise 128.6 h of EEG and 282 reference seizure events; 13 of
the patients have no seizure.

| Detector | Causal | F1 | Sensitivity | Precision | False alarms per 24 h | Median latency |
|---|---|---|---|---|---|---|
| RelSz 0.3.0 (this release) | yes | 0.686 | 0.86 | 0.72 | 9.7 | 15 s |
| SeizureTransformer, published weights and settings | no | 0.476 | 0.58 | 0.58 | 22.4 | 6 s |
| RelSz 0.2.0 (no TUH data in training) | yes | 0.450 | 0.48 | 0.74 | 5.7 | 25 s |

Differences in F1, with 95% confidence intervals from a paired bootstrap over patients:

- RelSz 0.3.0 minus SeizureTransformer: +0.209 (+0.078 to +0.341). The F1 was higher in 25 patients and lower in 2.
- RelSz 0.3.0 minus RelSz 0.2.0: +0.236 (+0.063 to +0.399).

SeizureTransformer (Wu, Zhao and Yener, arXiv:2504.00336) is the highest-ranked entry of the 2025 SzCORE challenge.
It was run here from its public SzCORE container with its published weights, decision threshold and post-processing.
It was trained on the TUSZ training set and the Siena database.

The following points are needed to interpret the table.

- The evaluation set was read for this release once, after the ensemble and the alarm rule had been fixed on the
  development set. Before that, it had been read once for version 0.2.0 and SeizureTransformer.
- The ensemble was chosen among many development variants, so its development F1 (0.460) is optimistic. On the
  evaluation set every detector scored higher than on the development set (version 0.2.0: 0.23 to 0.45;
  SeizureTransformer: 0.33 to 0.48; this release: 0.46 to 0.69).
- 7 of the 13 patients without seizures received at least one false alarm (SeizureTransformer: 4 of 13).
- SeizureTransformer is not causal. Its median latency of 6 s is obtained with access to the whole recording.
- All results come from one corpus, recorded at one hospital.

### Other populations (used in model selection)

| Population | F1 | Note |
|---|---|---|
| TUSZ development set, 53 patients | 0.460 | ensemble and alarm rule chosen on these scores |
| Siena, 14 adults | 0.536 | minimum score of 0.50 required in the choice of the ensemble |
| CHB-MIT, 7 patients | 0.645 | minimum score of 0.55 required in the choice of the ensemble |

The released package, installed as in the container definition and scored with `szcore-evaluation` 0.0.7, reproduces
the last two values on all 262 recordings (Siena 0.536, CHB-MIT 0.645), and the published image
`ghcr.io/guhan-venkat/relsz:0.3.0` writes identical output files on all 262.

## Use

With Docker, as the SzCORE benchmark runs it:

```
docker run --rm --network none \
  -v /path/to/recordings:/data -v /path/to/results:/output \
  -e INPUT=recording.edf -e OUTPUT=recording.tsv \
  ghcr.io/guhan-venkat/relsz:0.3.0
```

From source (Python 3.10 or later):

```
pip install .
python -m relsz recording.edf recording.tsv
```

The output is a tab-separated annotation file in the SzCORE format. Processing one hour of EEG takes about 12 s with
four CPU threads (median over 262 CHB-MIT and Siena recordings, including file loading). No GPU and no network access
are required at run time.

## Limitations

- The detector raises about 10 false alarms per 24 h on the TUSZ evaluation set, and 7 of 13 patients without
  seizures received at least one. A rate near 1 per 24 h is the usual clinical goal.
- The median detection latency on the TUSZ evaluation set was 15 s after the annotated onset.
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
- Shah V, von Weltin E, Lopez S, et al. The Temple University Hospital Seizure Detection Corpus. Frontiers in
  Neuroinformatics 12:83 (2018).
- Obeid I, Picone J. The Temple University Hospital EEG Data Corpus. Frontiers in Neuroscience 10:196 (2016).
- Detti P, Vatti G, Zabalo Manrique de Lara G. EEG Synchronization Analysis for Seizure Prediction: A Study on Data
  of Noninvasive Recordings. Processes 8(7):846 (2020). Siena Scalp EEG Database, PhysioNet.
- Shoeb A. Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment. PhD thesis,
  Massachusetts Institute of Technology (2009). CHB-MIT Scalp EEG Database, PhysioNet.

## Licence

Code and weights are released under the Creative Commons Attribution-NonCommercial 4.0 International licence
(CC BY-NC 4.0). See `LICENSE`.
