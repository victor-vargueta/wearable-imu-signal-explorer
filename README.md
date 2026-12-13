# Wearable IMU signal explorer

Peak detection and stride segmentation written from scratch on public PAMAP2 wearable accelerometer data, followed by a leave one subject out comparison of five introductory machine learning models on 12 movement types.

No gait analysis library is used. The detector is plain numpy and pandas. `scipy.signal.find_peaks` appears only in scripts and tests, where it checks that the detector finds the same peaks.

## Why this project

Raw sensor output is not model ready. Wearable signal has dropouts, transient labels, saturated samples and recordings that stop and restart, and each of those has to be handled before a model sees a number. That is the same skill as cleaning genotype VCF files before a GWAS: filter artifacts, decide what to do with missing calls, define what counts as a valid unit of analysis, then featurize. The domain differs and the discipline is the same. Here it is applied to cleaning, windowing, featurizing and evaluating with subject level splits, so that no person appears in both training and test data.

## Data

PAMAP2 Physical Activity Monitoring, 9 subjects, 3 inertial measurement units (hand, chest, ankle) sampled at 100 Hz, 12 protocol activities. This project uses the Protocol files `subject101.dat` to `subject109.dat` and the 16 g accelerometer and gyroscope channels of the three sensors (18 channels).

The data is not stored in this repository. `scripts/download_data.py` downloads it from the UCI repository and extracts only the nine Protocol files.

Reiss, A. and Stricker, D. (2012). Introducing a New Benchmarked Dataset for Activity Monitoring. 16th IEEE International Symposium on Wearable Computers (ISWC).

Activities used: lying, sitting, standing, walking, running, cycling, Nordic walking, ascending stairs, descending stairs, vacuum cleaning, ironing, rope jumping. In total there are 7333 windows. The most common class (ironing, 912 windows) is 12.4 percent of them, which is the majority baseline.

## Pipeline

1. Clean. Transient rows (activity 0) are dropped. A new segment starts whenever the activity changes or the timestamp jumps by more than 15 ms. Missing stretches of at most 5 samples are linearly interpolated inside a segment, and longer gaps stay missing.
2. Window. Each segment is cut into windows of 500 samples (5 s) with a step of 250 samples (50 percent overlap). Windows never cross a segment boundary, and windows that still contain a missing value are skipped.
3. Features. 92 per window: 72 per channel statistics (mean, standard deviation, minimum, maximum for 18 channels), 9 magnitude statistics, 6 spectral features (dominant frequency and spectral energy for each sensor), and 5 ankle strike features from the detector below.
4. Detector. On the ankle acceleration magnitude, a sample is a candidate peak when it is strictly higher than its left neighbor, at least as high as its right neighbor, and at least the height threshold. A flat saturated top is counted once, at its left edge. Candidates are then thinned tallest first so that no two kept peaks are closer than 50 samples (0.5 s); a gap of exactly 50 keeps both. Strides are the intervals between consecutive strikes, filtered by length.
5. Evaluate. Leave one subject out over the 9 subjects. Scaling is fit inside each training fold only. Five models: majority class, logistic regression, k nearest neighbors (k = 5), decision tree, random forest (200 trees). No hyperparameters were tuned, and all random seeds are fixed.

## Install and run

Commands are for PowerShell on Windows, run from the repository root. The project was developed on Python 3.14.5.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe -m pytest -q
```

The package itself (`imu_explorer`) depends on numpy, pandas and scikit-learn. `requirements.txt` adds scipy, matplotlib, jupyter and pytest for the scripts, tests and notebooks. The full suite has 166 tests. Tests that need the data skip when it has not been downloaded.

| Script | What it does |
| --- | --- |
| `scripts/download_data.py` | Downloads PAMAP2 (about 656 MB) and extracts the Protocol files to `data/pamap2/PAMAP2_Dataset/Protocol`. Does nothing if they are already there. |
| `scripts/run_loso.py` | Runs every leave one subject out experiment and writes `results/loso_*.csv`. About 7 minutes. |
| `scripts/validate_peaks.py` | Compares the detector with `scipy.signal.find_peaks` on every segment and writes `results/peak_validation.csv`. |
| `scripts/make_figures.py` | Draws the three figures below and writes `results/strike_rate_vs_height.csv`. |

Notebooks: `notebooks/01_explore.ipynb` is the original exploration record and `notebooks/02_features.ipynb` shows the per activity feature table and a sanity plot.

## Results

Headline setting: all 92 features, strike height 30, leave one subject out, predictions pooled over the 9 held out subjects.

| Model | Pooled accuracy | Pooled macro F1 |
| --- | --- | --- |
| Majority class | 0.124 | 0.018 |
| Logistic regression | 0.859 | 0.861 |
| k nearest neighbors | 0.882 | 0.891 |
| Decision tree | 0.726 | 0.706 |
| Random forest | 0.911 | 0.919 |

Random forest accuracy per held out subject: 101 0.890, 102 0.886, 103 0.949, 104 0.930, 105 0.928, 106 0.906, 107 0.961, 108 0.853, 109 1.000. Subject 109 only has rope jumping (24 windows), so that fold has a single class. The decision tree is very unstable across subjects (accuracy 0.465 on subject 108). Per fold macro F1 is not reported because one stray prediction of a class that is absent from a subject adds a zero F1 class and moves the average without any change in accuracy.

![Random forest confusion matrix](figures/loso_confusion_forest_h30.png)

What the random forest confuses:

- Nordic walking is labeled walking in 21 percent of its windows (147 windows). Logistic regression instead labels 14 percent of Nordic walking as cycling.
- Sitting and standing are mixed, about 56 windows each way. Both are also sometimes labeled ironing, which is done standing.
- Ironing and vacuum cleaning overlap.
- Walking versus stairs is clean. I expected these to be confused and they are not: walking is labeled stairs in about 1 percent of windows, and ascending versus descending stairs are confused in only 5 and 8 windows.

Per class F1 of the random forest: lying 0.976, sitting 0.858, standing 0.842, walking 0.905, running 0.972, cycling 0.969, Nordic walking 0.867, ascending stairs 0.940, descending stairs 0.938, vacuum cleaning 0.894, ironing 0.900, rope jumping 0.968.

### What the from scratch strike features add

| Feature set | Random forest | Logistic regression |
| --- | --- | --- |
| All 92 features | 0.911 | 0.859 |
| Without the 5 ankle strike features | 0.910 | 0.858 |
| Ankle strike features alone | 0.311 | 0.331 |
| Without dominant frequency | 0.909 | 0.858 |

Pooled accuracy. The strike features add about 0.001 to classification, which is nothing. Choosing the strike height does not matter either: the random forest scores 0.911, 0.911 and 0.910 at heights 30, 35 and 40. The detector is not here to raise accuracy. Its value is interpretable cadence and gait timing (strikes per minute, strike interval), and it is validated separately against scipy.

## The detector

### Agreement with scipy

For every subject, every activity and every cleaned segment (108 segments), the ankle magnitude was passed to this detector and to `scipy.signal.find_peaks` with the same height and a minimum distance of 50 samples. At heights 30 and 40 the two return identical peak indices on all 108 segments: 7319 peaks at height 30 and 5905 at height 40, with 0 differences. No kept peak sits on a flat top, so the 2 sample matching tolerance was never needed on real data. Five synthetic tests cover evenly spaced spikes, close spikes (the taller one is kept), peaks below the height, a saturated plateau, and a gap of exactly 50 samples (both kept). Per segment results are in `results/peak_validation.csv`.

![From scratch detector against scipy on subject 101 walking](figures/ankle_peaks_subject101_walking.png)

This shows that the implementation reproduces scipy's rule on the same input and parameters. It does not show that every detected peak is a true heel strike, because PAMAP2 has no labeled gait events.

### Strike rate depends on the height threshold

![Strike rate against peak height threshold](figures/strike_rate_vs_height.png)

Strikes per minute against the height threshold, one line per subject, for the three gait activities. A subject is drawn only if it has at least one full window of that activity. The dashed line is the chosen height 30 and the dotted line is the first choice, 40. The running panel has a narrow y axis (65 to 76), so its lines look more spread than they are.

- Height 40 was first tuned on subject 101 only and does not carry over. Walking at height 40 is 8.5 strikes per minute on subject 104 and 26.9 on subject 102, against 47.9 and 53.3 at height 30.
- Height 30 gives the most consistent rates across subjects: walking 47.5 to 58.7, running 66.6 to 75.4, Nordic walking 44.4 to 63.3 strikes per minute. The cost is more false strikes on non gait activities (cycling up to 7.3 per minute on subject 105 and vacuum cleaning up to 11.1 on subject 106).
- Below height 25 walking and Nordic walking roughly double, which most likely means a second peak per stride is counted, and cycling noise rises to about 45 per minute.
- Subject 103 is flat from height 15 to 30. Subjects 104 and 107 are on a slope at 30 (walking 66.1 at height 25 and 47.9 at 30 for subject 104).

A fixed amplitude threshold is subject dependent because strike amplitude varies from person to person. A threshold relative to each window's own amplitude is the obvious next step and is not implemented.

## Limitations and honesty notes

- I chose height 30 as one global value by reading the strike rate sweep. The sweep itself does not use labels, but my reading of it did (I looked at the walking and running rows). That is a small amount of label leakage into a detector setting, and I did not tune thresholds per activity.
- No model hyperparameters were tuned, so there is no tuning leakage, but there is also no claim that these are the best settings for each model.
- The from scratch strike features add about 0.001 accuracy. The headline 0.911 comes almost entirely from the generic window statistics.
- The scipy comparison validates the implementation, not the physiology. There are no ground truth heel strike times in PAMAP2. It was run on ankle magnitude at heights 30 and 40 only.
- Rope jumping exists for 5 subjects and running for 6 in the windowed data, and there are only 9 subjects in total, so every number has wide uncertainty. Subject 109 is a single class fold.
- Subject 104 has a single labeled running row and subject 106 has 256 rope jumping samples, below one window. Neither produces windows.
- Dominant frequency for still activities (lying, sitting, standing) is sensor noise in the 14 to 24 Hz range, not movement.
- The ankle magnitude saturates near 157 m/s2 (the 16 g sensor range), which is why flat tops were a design concern. None were found among the kept peaks.
- Pooled macro F1 is reported, mean per fold macro F1 is not, for the reason given in the results.

## Repository layout

```text
src/imu_explorer/   constants, loading, cleaning, windowing, peaks, strides, features, dataset, sweep, evaluation, validation
scripts/            download_data.py, run_loso.py, validate_peaks.py, make_figures.py
tests/              unit and regression tests
results/            CSV tables from the scripts
figures/            PNG figures used above
notebooks/          exploration and feature notebooks
```

## License

See `LICENSE`.
