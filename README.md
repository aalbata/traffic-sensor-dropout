# traffic-sensor-dropout

Code, recorded results and trained checkpoints for the paper "Compact Graph Forecasting for Traffic Speed Under Structured and Persistent Sensor Failures" by Ali Al Bataineh, Bandi Vamsi and William F. Lyons.

Traffic-speed forecasts rely on road-sensor readings, which are often incomplete because detectors and communication links fail. The paper develops FAR-GF-RC, a compact graph model that forecasts traffic speed from incomplete sensor histories, and a controlled protocol that compares it with four other models on the highway network PEMS-BAY (325 sensors), and with two of them also on METR-LA (207 sensors), under the same generated sensor failures. Every model receives the availability of each reading and the time since its sensor last reported, and every model is trained under the same schedule of simulated failures. These failures remove random readings, the latest readings of many sensors, or the whole history of a cluster of neighboring sensors. Testing adds outages that persist across consecutive forecasts, with durations taken from real detector gaps.

The code in this repository generates the failure masks and outages, trains and scores the models, and computes the values in all tables and figures of the paper and its supplementary material. The recorded error sums of all 60 training runs are included, so the tables and figures can be recomputed in minutes without a GPU.

## Main result

On the 325 sensors of PEMS-BAY, FAR-GF-RC has 75% fewer trainable parameters than the established Graph WaveNet. It needed 70% less inference time for a batch of 32 windows and an estimated 57% less training time per epoch, but 7% more GPU memory in training and 51% more in inference.

Under clean history and under every failure that is drawn anew for each forecast window, Graph WaveNet had a lower mean absolute error (MAE), averaged over three training seeds, than FAR-GF-RC, by 3.8 to 6.8% on PEMS-BAY and 3.3 to 8.9% on METR-LA. Under the most severe persistent outages on PEMS-BAY, the MAE of FAR-GF-RC was 27.4% below that of Graph WaveNet, an advantage absent on METR-LA. Graph WaveNet preceded by a causal fill of its inputs, which replaces each missing reading with its sensor's latest or typical speed, had the lowest MAE of the five models at every outage level on PEMS-BAY. The paper reports the statistical comparisons, the ablations of FAR-GF-RC and the cost measurements.

### PEMS-BAY, MAE (mph)

| Condition | FAR-GF-RC | Graph WaveNet | Causal fill + Graph WaveNet | DCRNN | MS-GRU |
|---|---|---|---|---|---|
| Clean | 1.634 ± 0.002 | **1.571** ± 0.006 | 1.573 ± 0.004 | 1.626 ± 0.004 | 1.797 ± 0.005 |
| IID-10 | 1.647 ± 0.002 | **1.581** ± 0.005 | 1.582 ± 0.004 | 1.635 ± 0.003 | 1.814 ± 0.005 |
| IID-30 | 1.685 ± 0.003 | 1.609 ± 0.007 | **1.608** ± 0.005 | 1.660 ± 0.003 | 1.863 ± 0.004 |
| IID-50 | 1.752 ± 0.006 | 1.661 ± 0.012 | **1.651** ± 0.007 | 1.706 ± 0.003 | 1.946 ± 0.005 |
| TT-25/3 | 1.685 ± 0.005 | 1.619 ± 0.010 | **1.616** ± 0.003 | 1.665 ± 0.004 | 1.879 ± 0.005 |
| TT-50/6 | 1.801 ± 0.007 | 1.732 ± 0.016 | **1.718** ± 0.006 | 1.765 ± 0.005 | 2.092 ± 0.004 |
| TT-75/12 | 2.349 ± 0.017 | 2.189 ± 0.007 | **2.162** ± 0.015 | 2.277 ± 0.018 | 3.516 ± 0.007 |
| GC-8 | 1.654 ± 0.002 | **1.590** ± 0.006 | 1.592 ± 0.003 | 1.648 ± 0.004 | 1.853 ± 0.005 |
| GC-16 | 1.677 ± 0.003 | **1.612** ± 0.006 | 1.614 ± 0.004 | 1.672 ± 0.004 | 1.909 ± 0.005 |
| GC-32 | 1.719 ± 0.003 | **1.649** ± 0.007 | 1.652 ± 0.004 | 1.716 ± 0.005 | 2.020 ± 0.005 |
| Persistent-nat | 1.676 ± 0.018 | 1.670 ± 0.017 | **1.590** ± 0.006 | 1.666 ± 0.011 | 1.877 ± 0.037 |
| Persistent-10 | 1.895 ± 0.117 | 2.182 ± 0.104 | **1.673** ± 0.016 | 1.885 ± 0.053 | 2.283 ± 0.207 |
| Persistent-30 | 2.462 ± 0.366 | 3.390 ± 0.334 | **1.892** ± 0.043 | 2.515 ± 0.150 | 3.262 ± 0.616 |

### METR-LA, MAE (mph)

| Condition | FAR-GF-RC | Graph WaveNet | MS-GRU |
|---|---|---|---|
| Clean | 3.126 ± 0.023 | **3.022** ± 0.014 | 3.505 ± 0.001 |
| IID-10 | 3.143 ± 0.023 | **3.033** ± 0.013 | 3.534 ± 0.002 |
| IID-30 | 3.193 ± 0.023 | **3.064** ± 0.012 | 3.610 ± 0.004 |
| IID-50 | 3.277 ± 0.026 | **3.114** ± 0.013 | 3.738 ± 0.006 |
| TT-25/3 | 3.183 ± 0.026 | **3.068** ± 0.016 | 3.615 ± 0.001 |
| TT-50/6 | 3.307 ± 0.039 | **3.167** ± 0.030 | 3.905 ± 0.002 |
| TT-75/12 | 3.824 ± 0.092 | **3.484** ± 0.058 | 5.586 ± 0.021 |
| GC-5 | 3.140 ± 0.024 | **3.030** ± 0.014 | 3.572 ± 0.001 |
| GC-10 | 3.162 ± 0.026 | **3.045** ± 0.015 | 3.644 ± 0.002 |
| GC-20 | 3.208 ± 0.028 | **3.078** ± 0.016 | 3.779 ± 0.003 |
| Persistent-nat | 3.133 ± 0.024 | **3.027** ± 0.014 | 3.545 ± 0.001 |
| Persistent-10 | 3.169 ± 0.028 | **3.053** ± 0.012 | 3.732 ± 0.003 |
| Persistent-30 | 3.275 ± 0.039 | **3.132** ± 0.013 | 4.217 ± 0.008 |

### Column definitions

- Condition is the history available to the models in the test windows (see Failure conditions).
- Each model column gives the MAE in miles per hour over all natively available target cells of the test windows and all twelve forecast leads (5 to 60 minutes ahead). For each training seed (17, 29 and 43) the MAE is averaged over five mask draws per failure condition and five per outage level; clean history is evaluated once. The entry is the mean ± sample standard deviation over the three training seeds, and bold marks the lowest mean in each row.
- FAR-GF-RC is the compact graph model of the paper, which scores the reliability of each reading. Graph WaveNet and DCRNN are established graph forecasters. Causal fill + Graph WaveNet fills each missing reading before Graph WaveNet sees it. MS-GRU is a mask-aware recurrent model for each sensor without graph propagation. DCRNN and Causal fill + Graph WaveNet were trained on PEMS-BAY only.

## Failure conditions

Each forecast uses 12 five-minute steps of history and predicts the next 12 steps.

| Condition | History removed from each test window |
|---|---|
| Clean | none |
| IID-10, IID-30, IID-50 | each reading independently, with probability 0.1, 0.3 or 0.5 |
| TT-25/3, TT-50/6, TT-75/12 | the last 3 steps of 25% of the sensors, the last 6 steps of 50%, or all 12 steps of 75% |
| GC-8, GC-16, GC-32 | the whole history of a cluster of 8, 16 or 32 neighboring sensors; on METR-LA 5, 10 or 20 (GC-5, GC-10, GC-20) |
| Persistent-nat, Persistent-10, Persistent-30 | outages that persist across consecutive windows, with durations drawn from the natural gaps of METR-LA, covering the natural share of sensor time (1.75%), 10% or 30% |

The persistent outages are used for testing only. The masks of each condition are the same for all models.

## Installation

The tested environment is Python 3.12.10 on Windows 11. From the repository folder, these commands create an environment with the tested versions; the first installation command gives the CUDA 13.0 build of PyTorch, which the GPU paths need.

```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

On Windows, keep the full path of the repository folder under 100 characters, for example `C:\traffic-sensor-dropout`, unless long paths are enabled. PyTorch installs files whose paths inside `.venv` reach 151 characters, and with a longer folder path pip stops with `[WinError 206] The filename or extension is too long`.

## Reproducing the paper

```
python reproduce.py
```

This fast path recomputes the results files, the 30 LaTeX tables and the 11 figures (PDF, with PNG previews) in reproduced/ from the error sums in runs/, repeats the simulation of the statistical comparison (results/simulation.txt) and compares every file with results/. It does not use the GPU. On the tested machine it took less than three minutes and found every file identical byte for byte. Two of its inputs come from steps that need the benchmark files and are copied from results/, namely the evaluation of the predicted scale of FAR-GF-RC (results/uncertainty, which also needs the GPU) and the gap statistics of METR-LA (results/design.json).

With the benchmark files in data/ (see Benchmark data) and a CUDA GPU, two longer paths repeat the GPU work before the same analysis and comparison.

```
python reproduce.py --from-checkpoints
python reproduce.py --full
```

- `--from-checkpoints` scores the released checkpoints again on the test windows, repeats the evaluation of the predicted scale and recomputes the gap statistics. In the study, the scoring took 8.7 hours and the evaluation of the predicted scale 1.4 hours on the tested machine.
- `--full` trains all 60 runs again from the benchmark files, scores them and measures time and memory, then evaluates the predicted scale and recomputes the gap statistics. In the study, training and scoring took 67.2 hours and the time and memory measurements 0.7 hours on the tested machine. The jobs run through the run queue of the package, which starts a job only when no other process computes on the GPU, holds the next job while the computer runs on battery, and keeps Windows awake while it runs.

Both GPU paths work in work/, resume when the same command is started again after an interruption, and list the GPU jobs still to run with `--dry-run`. The files that record run times or the location of the runs (status.json in the results and in the scale evaluation) differ from results/ by design; with `--full`, the timings and the trained models can differ as well.

## Benchmark data

The two networks are distributed by the authors of DCRNN (https://github.com/liyaguang/DCRNN) and are not included here. The GPU paths and some tests need these six files in data/.

- metr-la.h5 and pems-bay.h5, from the links in the README of the DCRNN repository
- graph_sensor_locations.csv, graph_sensor_locations_bay.csv, distances_la_2012.csv and distances_bay_2017.csv, from the data/sensor_graph folder of the DCRNN repository

data/SHA256SUMS.txt lists the checksums of the files used in the study, and the GPU paths check them before they start.

## Tests

```
python tests/run_tests.py
```

This runs every test script and reports which passed. The model checks run on the GPU when one is available. Checks that need the benchmark files, a released run or a GPU are reported as skipped when these are absent, and the summary counts them.

## Repository layout

- `sensordrop/` is the package: study settings (`config`), benchmark files, partitions and windows (`data`), road graph and neighbors (`graphs`), failure masks (`masks`), persistent outages (`outages`), failure schedule of training (`curriculum`), model inputs (`features`), models (`models/`: FAR-GF-RC, Graph WaveNet, the causal fill, DCRNN and MS-GRU), training losses (`losses`), training (`train`, `budget`), scoring (`evaluate`, `score`), the 60 runs and their scoring jobs (`plan`), the run queue (`run_queue`), time and memory (`efficiency`), the predicted scale (`uncertainty`), gap statistics (`design`), paired comparisons with Holm adjustment (`analysis`) and their simulated error rates (`simulation`), and the results files, tables and figures (`results`, `tables`, `figures`). `fill` writes named values from values.json into LaTeX templates.
- `runs/` holds one folder per run, `runs/<network>/<model or variant>/seed<seed>`, with the settings and environment of the run (run.json), one row per epoch (log.csv), the selected epochs (done.json), the selected checkpoint (best.pt), the checkpoint of the alternative selection rule for the 6 runs scored with it (best_alt.pt), and the error sums of every scoring pass (test/<checkpoint>/<condition>__<mask draw>.npz, 3,396 files). The files of the 24 runs of the main comparison under TT and GC failure also hold the squared errors by sensor group. `runs/efficiency/` holds the time and memory measurements and `runs/queue/queue_log.csv` the start, end and duration of every job.
- `results/` holds the recorded results, with `tables/` and `figures/`.
- `tests/` holds the test scripts and `data/` the checksums of the benchmark files.

## Results files

All errors are in miles per hour (mph); MAPE and WMAPE are in percent.

| File | One row per | Main columns |
|---|---|---|
| metrics.csv | run, checkpoint, condition and mask draw | mae, rmse, mape, wmape, cells, mae_lead1 to mae_lead12, mae_group0 to mae_group2 (failed, boundary and unaffected sensors), rmse_group0 to rmse_group2 (the same groups, for the main comparison under TT and GC failure) |
| seed_metrics.csv | run, checkpoint and condition | the same metrics averaged over the mask draws |
| summary.csv | model or variant, checkpoint and condition | each metric as mean and sample standard deviation over the training seeds |
| comparisons.csv | paired comparison | mean difference (other minus reference), 95% interval (low, high), t, df, p, Holm-adjusted p, spread over mask draws, variance components |
| recommendation.csv | network and failure family | the recommendation rule of the paper and its outcome |
| held_out.csv | run trained without a condition, seed and condition | its MAE against the main FAR-GF-RC run of the same seed |
| training.csv | training run | parameters, epochs, selected epoch, training-budget checks, queue hours |
| efficiency.csv, efficiency_rounds.csv | model and sensor count (and round) | parameters, training step time, inference time, peak GPU memory |
| simulation.txt | pattern of seed, draw and residual variation, number of draws and rule for the degrees of freedom | rejection rates at 0.05 and 0.05/30 under no true difference, coverage of the 95% interval and power, from 100,000 simulated comparisons per pattern |
| uncertainty/ | condition, seed and bin | predicted scale of FAR-GF-RC against its errors, reliability scores |
| design.json, status.json, values.json | | gap statistics of METR-LA, blocks of runs read and GPU hours, named values used in the text |

## Tested environment

A Dell XPS 17 laptop with an Intel Core i9-13900H processor, 64 GB of memory and an NVIDIA GeForce RTX 4080 Laptop GPU with 12 GB of memory, running Windows 11 Pro, Python 3.12.10, PyTorch 2.14.0 built for CUDA 13.0 and NVIDIA driver 610.74; the versions of all packages are in requirements.txt. All runs of the study and all checks of this release ran on this machine, and no other system was tested. The squared errors by sensor group were added after the study by scoring the same checkpoints again on this machine with Python 3.13.17, which reproduced every other error sum of these passes bit for bit. The tests and the fast path of this version also ran with Python 3.13.17. The figures use Times New Roman; where that font is missing, Matplotlib uses DejaVu Serif and the figure files differ from results/.

## Data privacy

All computation runs on your computer. The package reads only the files it is given and does not use the network.

## Using other networks

A new network needs a speed file in the HDF5 layout of the benchmark files, a CSV file of sensor locations and a CSV file of road distances, registered in `sensordrop.config.DATASETS`. `tests/test_training_smoke.py` builds a small synthetic network this way and trains, selects, resumes and scores models on it.

## Citation

If you use this code, please cite the paper, A. Al Bataineh, B. Vamsi, and W. F. Lyons, "Compact Graph Forecasting for Traffic Speed Under Structured and Persistent Sensor Failures." CITATION.cff gives the citation of this repository.

## License

The code and the recorded results in this repository are released under the MIT License (LICENSE). The benchmark data are not part of this repository.
