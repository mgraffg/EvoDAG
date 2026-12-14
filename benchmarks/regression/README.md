# Regression benchmarks for EvoDAG

Every experiment with EvoDAG so far is on classification (the 30 UCI problems of
the selection heuristics article in `benchmarks/ecj2022/` and Rätsch's benchmark).
This directory chooses a set of regression problems from the machine learning
literature and makes it available locally, together with the train/test splits
of its OpenML tasks. Nothing here runs EvoDAG.

## Survey of regression benchmark collections

Every reference below was checked on 2026-12-14 against a page of the
publisher, the DOI registry (Crossref), arXiv, OpenReview, the NeurIPS
proceedings, jmlr.org or the OpenML API. "n/v" marks a fact that could not be
verified; counts of OpenML suites were read from `api/v1/json/study/<id>`.

| Collection | Venue, year | Regression datasets | Examples | Where the data live | Published splits | Availability | Note |
|---|---|---|---|---|---|---|---|
| Gijsbers, Bueno, Coors, LeDell, Poirier, Thomas, Bischl, Vanschoren, *AMLB: an AutoML Benchmark*, JMLR 25(101):1–65, <https://jmlr.org/papers/v25/22-0493.html> | JMLR, 2024 | 33 (OpenML study 269) | 240 to 10 000 000 | OpenML | yes, OpenML tasks (10-fold CV) | public, OpenML API | Curated for AutoML systems; several datasets are far beyond what a GP run can afford (10 million rows) and some are not i.i.d. tabular problems in the sense of (d). |
| Fernández-Delgado, Cernadas, Barro, Amorim, *Do we Need Hundreds of Classifiers to Solve Real World Classification Problems?*, JMLR 15(90):3133–3181, <https://jmlr.org/papers/v15/delgado14a.html> | JMLR, 2014 | 0 (121 classification datasets) | — | UCI | own | — | Classification only; listed because it is the JMLR reference for large comparisons. |
| Fernández-Delgado, Sirsat, Cernadas, Alawadi, Barro, Febrero-Bande, *An extensive experimental survey of regression methods*, Neural Networks 111:11–34, DOI [10.1016/j.neunet.2018.12.010](https://doi.org/10.1016/j.neunet.2018.12.010) | Neural Networks, 2019 | 83 (all the UCI regression datasets, with some exceptions) | n/v | UCI | n/v (not OpenML tasks) | UCI downloads | A survey of 77 regression models rather than a maintained suite; candidate for later work. |
| Fischer, Harutyunyan, Feurer, Bischl, *OpenML-CTR23 – A curated tabular regression benchmarking suite*, AutoML Conference 2023, Workshop Track, <https://openreview.net/forum?id=HebAOoMm94> | AutoML Conf. (workshop), 2023 | 35 (OpenML study 353) | 517 to 72 000 | OpenML | yes, OpenML tasks: 10 × 10-fold CV (5 tasks) and 10-fold CV (30 tasks) | public, OpenML API | Curated for regression: 500 to 100 000 observations, fewer than 5 000 features, i.i.d., not artificial, not a subset of another dataset, numeric target with at least 5 values, no ethical concerns. **Chosen.** |
| Grinsztajn, Oyallon, Varoquaux, *Why do tree-based models still outperform deep learning on typical tabular data?*, NeurIPS 35, Datasets and Benchmarks, DOI 10.52202/068431-0037, arXiv:2207.08815 | NeurIPS D&B, 2022 | 33 in the paper (19 numerical, 14 categorical); OpenML studies 336 (19 tasks) and 335 (17 tasks) in their 2023 version | 4 052 to 5 465 575 | OpenML | the paper uses its own random splits with a capped training set; the OpenML tasks are 10-fold CV | public, OpenML API | Selected to favour medium-sized problems and to remove "easy" ones; the evaluation does not use the task splits. Candidate for later work. |
| Bischl, Casalicchio, Feurer, Gijsbers, Hutter, Lang, Mantovani, van Rijn, Vanschoren, *OpenML Benchmarking Suites*, NeurIPS 2021 Datasets and Benchmarks, arXiv:1708.03731 | NeurIPS D&B, 2021 | 0 (OpenML-CC18, study 99, has 72 classification tasks) | — | OpenML | yes | public | The infrastructure that CTR23 and AMLB use; no regression suite of its own. |
| Erickson, Purucker, Tschalzev, Holzmüller, Mutalik Desai, Salinas, Hutter, *TabArena: A Living Benchmark for Machine Learning on Tabular Data*, NeurIPS 2025 Datasets and Benchmarks, arXiv:2506.16791 | NeurIPS D&B, 2025 | 13 of 51 (OpenML study 457) | 907 to 53 940 | OpenML | yes, OpenML tasks: 10 × 3-fold or 3 × 3-fold CV | public, OpenML API | Living benchmark with only 13 regression datasets, most of them also in CTR23. |
| La Cava, Orzechowski, Burlacu, de França, Virgolin, Jin, Kommenda, Moore, *Contemporary Symbolic Regression Methods and their Relative Performance* (SRBench), NeurIPS 2021 Datasets and Benchmarks, arXiv:2107.14351 | NeurIPS D&B, 2021 | 252: 122 black-box from PMLB (46 real, 76 synthetic) and 130 with a known model (Feynman, Strogatz) | 47 to 1 000 000 | PMLB (GitHub) | no: 10 random 75/25 splits defined by seeds | public, MIT licence | The reference of the genetic programming community. Fails (c); the natural candidate for a later, SR-style comparison. |
| Olson, La Cava, Orzechowski, Urbanowicz, Moore, *PMLB: a large benchmark suite for machine learning evaluation and comparison*, BioData Mining 10:36, DOI [10.1186/s13040-017-0154-4](https://doi.org/10.1186/s13040-017-0154-4) | BioData Mining, 2017 | 0 (165 classification datasets) | — | GitHub | no | public | Regression was added in v1.0 (next row). |
| Romano, Le, La Cava, Gregg, Goldberg, Chakraborty, Ray, Himmelstein, Fu, Moore, *PMLB v1.0: an open-source dataset collection for benchmarking machine learning methods*, Bioinformatics 38(3):878–880, DOI [10.1093/bioinformatics/btab727](https://doi.org/10.1093/bioinformatics/btab727) | Bioinformatics, 2022 | 271 in the repository today (119 Feynman, 14 Strogatz, 138 others) | 6 to 1 025 010 | GitHub | no | public, MIT licence | A collection rather than a curated suite; many synthetic problems. |
| McDermott et al., *Genetic programming needs better benchmarks*, GECCO 2012, pp. 791–798, DOI [10.1145/2330163.2330273](https://doi.org/10.1145/2330163.2330273); White et al., *Better GP benchmarks: community survey results and proposals*, Genetic Programming and Evolvable Machines 14(1):3–29, DOI [10.1007/s10710-012-9177-2](https://doi.org/10.1007/s10710-012-9177-2) | GECCO 2012, GPEM 2013 | n/v | n/v | — | — | — | Position papers on benchmarking practice in GP; they are the background of SRBench, not a dataset collection. |

No other curated regression collection was found in JMLR (including its MLOSS
track) or the Machine Learning journal. The authorship of CTR23 follows the
citation of OpenML study 353; its OpenReview page lists Fischer, Feurer and
Bischl.

### Selection criteria

Stated before the choice:

a. published in a peer-reviewed machine learning venue;
b. curated for regression benchmarking, not a list of datasets used once;
c. every dataset is an OpenML task with its resampling splits, because the
   experiments must use OpenML's splits;
d. real, i.i.d. tabular data;
e. downloadable without registration through a stable API.

### The chosen suite: OpenML-CTR23 (study 353)

Only the OpenML suites satisfy (c). Among them, OpenML-CTR23 is the only one
curated for regression alone, with explicit rules that match (d) (real or
simulated but not artificial data, i.i.d., no subsets) and a size range
(500 to 100 000 observations, at most 72 000 in practice) that a genetic
programming system can afford. AMLB's regression suite includes problems of up
to 10 million rows and was built for AutoML systems; TabArena has only 13
regression datasets, most of them in CTR23; Grinsztajn et al. evaluate with
their own splits. SRBench/PMLB is the reference of the GP community and the
UCI set of Fernández-Delgado et al. is the largest, but neither publishes
splits, so both stay as candidates for later work and are not downloaded.
The whole suite is used, with no size cut: 35 tasks on 35 datasets. The
description of the suite says that datasets over 10 000 observations use a
33 % holdout; the tasks on OpenML use 10-fold cross-validation for them, and
the script follows the tasks.

## Preparing the data

```bash
.venv/bin/python benchmarks/regression/datasets.py                 # the whole suite
.venv/bin/python benchmarks/regression/datasets.py --datasets abalone kin8nm
.venv/bin/python benchmarks/regression/datasets.py --list          # the manifest as Markdown
.venv/bin/python benchmarks/regression/datasets.py --force         # prepare again
.venv/bin/python benchmarks/regression/datasets.py --root DIR
.venv/bin/python benchmarks/regression/datasets.py --check-suite   # compare with study 353
```

Files go to `--root`, else `$EVODAG_EXPERIMENTS`, else the `experiments`
directory at the root of the repository (ignored by git), always in its
`regression` subdirectory: `raw/<name>/` holds what was downloaded (the task,
dataset and qualities descriptions in JSON, `data.arff` and `splits.arff`),
`data/<name>.npz` the prepared dataset and `data/manifest.json` one entry per
dataset. The md5 that OpenML publishes and the sha256 of the data and splits
files are pinned in the script; a mismatch is an error. A prepared dataset is
skipped unless `--force`, and files already downloaded are not downloaded
again. The first run took about 20 minutes, mostly downloading.

Preprocessing:

- The target is the task's target; the dataset's ignore and row id attributes
  are dropped (for `wave_energy`, whose ignore list OpenML truncates, all 16
  absorbed powers are dropped, as its description says).
- Numeric columns keep their values, a missing value is `NaN` in `X`.
- Nominal and string columns become the position of each value in the sorted
  list of the distinct values of the column (the rule of the classification
  datasets); a missing value is the category `?`.
- `y` is finite: a missing target is an error.

Each `.npz` holds `X` (`float64`, two-dimensional), `y` (`float64`),
`feature_names`, `categorical` (a boolean per column), `test_fold`, `task_id`
and `estimation_procedure`. `test_fold` is an `int16` array of shape
`(n_repeats, n_examples)`: `test_fold[r, i]` is the fold in which example `i`
is a test example in repeat `r` (`-1` would be the training part of a
holdout). When a dataset is prepared, the splits file is checked: for every
repeat and fold the TRAIN rows are exactly the complement of the TEST rows.

`split(data, repeat, fold)` in `datasets.py` returns `X_train, X_test, y_train,
y_test` for one fold, replacing each missing value by the median of the
training rows of its column (0 if they are all missing), so no information of
the test rows is used.

## The prepared suite

The output of `--list` after the first run (`differences` compares with the
numbers OpenML publishes for the dataset; `NumberOfFeatures` is compared with
the attributes that are not ignored, which is how OpenML counts them for every
dataset but `wave_energy`, whose 49 counts all of them):

| dataset | task | examples | variables | categorical | missing | splits | y mean | y std | differences |
|---|---|---|---|---|---|---|---|---|---|
| abalone | 361234 | 4177 | 8 | 1 | 0 | crossvalidation 1x10 | 9.934 | 3.224 |  |
| airfoil_self_noise | 361235 | 1503 | 5 | 0 | 0 | crossvalidation 1x10 | 124.8 | 6.896 |  |
| auction_verification | 361236 | 2043 | 7 | 2 | 0 | crossvalidation 1x10 | 7337 | 1.037e+04 |  |
| concrete_compressive_strength | 361237 | 1030 | 8 | 0 | 0 | crossvalidation 1x10 | 35.82 | 16.7 |  |
| physiochemical_protein | 361241 | 45730 | 9 | 0 | 0 | crossvalidation 1x10 | 7.749 | 6.118 |  |
| superconductivity | 361242 | 21263 | 81 | 0 | 0 | crossvalidation 1x10 | 34.42 | 34.25 |  |
| geographical_origin_of_music | 361243 | 1059 | 116 | 0 | 0 | crossvalidation 1x10 | 26.65 | 18.45 |  |
| solar_flare | 361244 | 1066 | 10 | 8 | 0 | crossvalidation 1x10 | 0.3002 | 0.8354 |  |
| naval_propulsion_plant | 361247 | 11934 | 14 | 0 | 0 | crossvalidation 1x10 | 0.975 | 0.01472 |  |
| white_wine | 361249 | 4898 | 11 | 0 | 0 | crossvalidation 1x10 | 5.878 | 0.8855 |  |
| red_wine | 361250 | 1599 | 11 | 0 | 0 | crossvalidation 1x10 | 5.636 | 0.8073 |  |
| grid_stability | 361251 | 10000 | 12 | 0 | 0 | crossvalidation 1x10 | 0.01573 | 0.03692 |  |
| video_transcoding | 361252 | 68784 | 18 | 2 | 0 | crossvalidation 1x10 | 9.996 | 16.11 |  |
| wave_energy | 361253 | 72000 | 32 | 0 | 0 | crossvalidation 1x10 | 3.76e+06 | 1.121e+05 | 37 attributes against NumberOfFeatures 49; ignored attributes that are not in the file: ener; also ignored (not in OpenML's list): energy13, energy14, energy15, energy16 |
| sarcos | 361254 | 48933 | 21 | 0 | 0 | crossvalidation 1x10 | 13.66 | 20.45 |  |
| california_housing | 361255 | 20640 | 8 | 0 | 0 | crossvalidation 1x10 | 2.069e+05 | 1.154e+05 |  |
| cpu_activity | 361256 | 8192 | 21 | 0 | 0 | crossvalidation 1x10 | 83.97 | 18.4 |  |
| diamonds | 361257 | 53940 | 9 | 3 | 0 | crossvalidation 1x10 | 3933 | 3989 |  |
| kin8nm | 361258 | 8192 | 8 | 0 | 0 | crossvalidation 1x10 | 0.7143 | 0.2636 |  |
| pumadyn32nh | 361259 | 8192 | 32 | 0 | 0 | crossvalidation 1x10 | -0.0004159 | 0.03595 |  |
| miami_housing | 361260 | 13932 | 15 | 0 | 0 | crossvalidation 1x10 | 3.999e+05 | 3.172e+05 |  |
| cps88wages | 361261 | 28155 | 6 | 4 | 0 | crossvalidation 1x10 | 603.7 | 453.5 |  |
| socmob | 361264 | 1156 | 5 | 4 | 0 | crossvalidation 1x10 | 18.21 | 40.99 |  |
| kings_county | 361266 | 21613 | 21 | 4 | 0 | crossvalidation 1x10 | 5.401e+05 | 3.671e+05 |  |
| brazilian_houses | 361267 | 10692 | 9 | 4 | 0 | crossvalidation 1x10 | 5490 | 1.648e+04 |  |
| fps_benchmark | 361268 | 24624 | 43 | 13 | 69696 | crossvalidation 1x10 | 124 | 54.61 |  |
| health_insurance | 361269 | 22272 | 11 | 7 | 0 | crossvalidation 1x10 | 25.57 | 18.71 |  |
| fifa | 361272 | 19178 | 28 | 1 | 0 | crossvalidation 1x10 | 9018 | 1.947e+04 |  |
| Moneyball | 361616 | 1232 | 14 | 6 | 1624 | crossvalidation 1x10 | 715.1 | 91.5 |  |
| energy_efficiency | 361617 | 768 | 8 | 0 | 0 | crossvalidation 10x10 | 22.31 | 10.08 |  |
| forest_fires | 361618 | 517 | 12 | 2 | 0 | crossvalidation 10x10 | 12.85 | 63.59 |  |
| student_performance_por | 361619 | 649 | 30 | 17 | 0 | crossvalidation 10x10 | 11.91 | 3.228 |  |
| QSAR_fish_toxicity | 361621 | 908 | 6 | 0 | 0 | crossvalidation 10x10 | 4.064 | 1.455 |  |
| cars | 361622 | 804 | 17 | 0 | 0 | crossvalidation 10x10 | 2.134e+04 | 9879 |  |
| space_ga | 361623 | 3107 | 6 | 0 | 0 | crossvalidation 1x10 | -0.5762 | 0.198 |  |
