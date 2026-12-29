# Regression benchmarks for EvoDAG

Every experiment with EvoDAG so far is on classification (the 30 UCI problems of
the selection heuristics article in `benchmarks/ecj2022/` and Rätsch's benchmark).
This directory chooses a set of regression problems from the machine learning
literature and makes it available locally, together with the train/test splits
of its OpenML tasks, and runs EvoDAG and the scikit-learn regressors on it on
a Slurm cluster (see "Running the experiments").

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

## Running the experiments

Three scripts, modelled on those of `benchmarks/ecj2022/`, run EvoDAG and
seventeen scikit-learn regressors on every repeat and fold of the 35 OpenML
tasks. Nothing is launched by the tests; the campaign and the smoke run are
submitted by the maintainer.

### Configurations (`configs.py`)

A configuration is the engine parameters that differ from
`EvoDAG/conf/default_parameters_r.json`; `params_for(name, quick)` returns the
whole `params` of `EvoDAGRegressor`: the regression file (without `seed` and
`classifier`), then the configuration, then `QUICK` in quick mode. Every
configuration has `time_limit` `None`, so no result depends on the speed of a
node.

| name | `selection` | `negative_selection` | `first_selection` | `heuristic_functions` | other keys |
|---|---|---|---|---|---|
| `default` | (file) | (file) | (file) | (file) | none: the regression file |
| `fit-fit` | `fitness` | true | `random` | `tailored` | `random_generations` 0 |
| `rnd-rnd` | `random` | false | `random` | `tailored` | `random_generations` 0 |
| `sim-rnd` | `cosine` | false | `random` | `tailored` | `random_generations` 0 |
| `sim-fit` | `cosine` | true | `random` | `tailored` | `random_generations` 0 |
| `prs-rnd` | `pearson` | false | `random` | `tailored` | `random_generations` 0 |
| `prs-fit` | `pearson` | true | `random` | `tailored` | `random_generations` 0 |
| `ads-rnd` | `angle` | false | `random` | `tailored` | `random_generations` 0 |
| `ads-fit--fit` | `angle` | true | `fitness` | `tailored` | `random_generations` 0 |
| `agr-rnd` | `agreement` | false | `random` | `tailored` | `random_generations` 0 |
| `agr-fit` | `agreement` | true | `random` | `tailored` | `random_generations` 0 |
| `agr-rnd-all` | `agreement` | false | `random` | `all` | `random_generations` 0 |
| `agr-fit-all` | `agreement` | true | `random` | `all` | `random_generations` 0 |
| `sim-rnd-all` | `cosine` | false | `random` | `all` | `random_generations` 0 |
| `sim-fit-all` | `cosine` | true | `random` | `all` | `random_generations` 0 |
| `prs-rnd-all` | `pearson` | false | `random` | `all` | `random_generations` 0 |
| `prs-fit-all` | `pearson` | true | `random` | `all` | `random_generations` 0 |
| `agr-fit--fit` | `agreement` | true | `fitness` | `tailored` | `random_generations` 0 |
| `agr-rnd--fit` | `agreement` | false | `fitness` | `tailored` | `random_generations` 0 |
| `ads-rnd-all` | `angle` | false | `random` | `all` | `random_generations` 0 |
| `ads-fit--fit-all` | `angle` | true | `fitness` | `all` | `random_generations` 0 |

The twenty selection configurations are those of `benchmarks/ecj2022/`, with
the same names and the same `selection`, `negative_selection`,
`first_selection` and `heuristic_functions`, but `nvs-rnd`: novelty search is
not implemented in regression. They have `random_generations` 0, as in
`benchmarks/ecj2022/`, so that the scheme acts from the first offspring, and an
explicit `first_selection` and `heuristic_functions` (`"tailored"` is, in
regression, the sum; `"all"`, the `-all` names, applies the heuristic to every
function). In regression the agreement compares the signs of the outputs. The
first eight selection configurations were those of the campaigns of repeat 0;
the agreement configurations and the `-all` variants (the last twelve rows)
were added afterwards and run on repeat 0 on their own (see "Status and next
step"); they are last in `CONFIGS`, so the task files of the others did not
change.
`QUICK` is `popsize` 50 and `early_stopping_rounds` 50 with 3 members instead
of 30.

The scikit-learn regressors (`SKLEARN`), with default parameters and
`random_state=0` when they have one, each inside
`Pipeline(StandardScaler(), regressor)`: LinearRegression, Ridge, Lasso,
ElasticNet, BayesianRidge, KNeighbors, SVR, LinearSVR, DecisionTree,
RandomForest, ExtraTrees, AdaBoost, GradientBoosting, HistGradientBoosting,
MLP, SGD and PassiveAggressive. A regressor that the installed scikit-learn
lacks is skipped, except PassiveAggressive: `PassiveAggressiveRegressor` is
deprecated in scikit-learn 1.8 (its `FutureWarning` is silenced) and removed in
1.10, and without it `run.py` fits the equivalent that the warning names,
`SGDRegressor(loss="epsilon_insensitive", penalty=None, learning_rate="pa1",
eta0=1.0)`; the JSON of every fold records the class that ran (`class`) and
its parameters. EvoDAG gets the imputed `X` as is and `y` is never
transformed; the missing values are imputed per fold by `split()` for every
system.

The regressors are the counterparts of the sixteen classifiers of the
classification experiments (`SKLEARN` of `benchmarks/raetsch.py`), with the
same names where there is one (`CLASSIFIER_COUNTERPARTS` in `configs.py`):

| Classifier | Regressor |
|---|---|
| LogisticRegression | LinearRegression |
| SGD | SGD (`SGDRegressor`) |
| Perceptron | none |
| PassiveAggressive | PassiveAggressive (`PassiveAggressiveRegressor`) |
| SVC | SVR |
| LinearSVC | LinearSVR |
| KNeighbors | KNeighbors (`KNeighborsRegressor`) |
| NearestCentroid | none |
| GaussianNB | none |
| BernoulliNB | none |
| DecisionTree, RandomForest, ExtraTrees, AdaBoost, GradientBoosting, MLP | the `*Regressor` of each |

Perceptron, NearestCentroid and the two naive Bayes classifiers have no
regression counterpart in scikit-learn (they are defined by class labels:
a hard threshold, the class centroids, the class-conditional densities).
Ridge, Lasso, ElasticNet, BayesianRidge and HistGradientBoosting have no
classifier in that list and are kept. SGD and PassiveAggressive were added
after the campaign of repeat 0 and run on its folds on their own; they are
last in `SKLEARN`, so the `--regressor-index` of the others did not change.

### The unit (`run.py`)

An EvoDAG unit is a dataset, a configuration, a repeat and a fold: an
ensemble of 30 `EvoDAGRegressor` members (member `i` has `random_state=i`)
trained on the training rows of `split(data, repeat, fold)`, combined as
`EnsembleRegressor` does (the median of the finite member predictions). Each
member is a process of its own (`fork`), `--workers` of them at a time, with
one BLAS/OpenMP thread. RMSE on the test rows is the metric of record; MAE and
R² are recorded too.

```bash
.venv/bin/python benchmarks/regression/run.py --dataset forest_fires --config rnd-rnd --repeat 0 --fold 0 --quick --workers 3
.venv/bin/python benchmarks/regression/run.py --dataset forest_fires --config rnd-rnd --repeat 0 --fold 0 --workers 8 --keep-models
.venv/bin/python benchmarks/regression/run.py --dataset forest_fires --task-file TASKS.json --task-index 4 --members 30
.venv/bin/python benchmarks/regression/run.py --dataset forest_fires --sklearn --regressors Ridge SVR
.venv/bin/python benchmarks/regression/run.py --dataset forest_fires --sklearn --regressor-index 6 --repeats 1 --sklearn-timeout 2
.venv/bin/python benchmarks/regression/run.py --dataset forest_fires --sklearn --repeat 0 --fold 0 --root DIR
```

The results are under the `regression` subdirectory of `--root` (else
`$EVODAG_EXPERIMENTS`, else `experiments` at the root of the repository):

- `results/<dataset>/<config>/r<repeat>-f<fold>/` (`results-quick/` with
  `--quick`) holds, for each member, `member-<i>.npz` (`hy_test`, `hy_train`)
  and `member-<i>.json` (seed, fit seconds, host, size, height, `max_rss_kb`),
  written last: its presence means the member is done, so running a unit
  again fits only the missing members, and a finished unit does nothing. A
  failed member leaves `member-<i>.error.txt` and does not stop the others.
  The models are stored only with `--keep-models` (`member-<i>.model.gz`):
  about 216 000 member models would take hundreds of gigabytes.
- When every member is done, `predictions.npz` (`y_test`, `hy`) and
  `result.json` (`rmse`, `mae`, `r2` of the ensemble, `members_rmse_mean`, the
  sum of the fit seconds, `n_train`, `n_test`, the parameters, the git commit
  and the versions). A `result.json` whose `members` differs from the number
  asked for (`--members`) is not a finished unit.
- `--sklearn` runs the regressors (all, `--regressors NAME ...` or
  `--regressor-index N`, the position in `SKLEARN`) on every fold that has no
  result (`--repeats N`, `--repeat` and `--fold` restrict the folds):
  `results/<dataset>/sklearn/<Name>/r<repeat>-f<fold>.json` (`rmse`, `mae`,
  `r2`, `fit_seconds`) and `.npz` (`y_test`, `hy`). Each fit is a child
  process limited by `--sklearn-timeout` hours (24 by default); an error or a
  timeout is recorded in the JSON and the fold counts as done.

`--task-file` and `--task-index` (default `$SLURM_ARRAY_TASK_ID`) read the
unit from a task file of `submit.py`, a JSON list of `[config, repeat,
fold]`.

### Submitting (`submit.py`)

```bash
.venv/bin/python benchmarks/regression/submit.py --dry-run
.venv/bin/python benchmarks/regression/submit.py --dry-run --smoke
.venv/bin/python benchmarks/regression/submit.py --smoke
.venv/bin/python benchmarks/regression/submit.py --repeats 1
.venv/bin/python benchmarks/regression/submit.py
.venv/bin/python benchmarks/regression/submit.py --datasets abalone kin8nm --configs default rnd-rnd --no-sklearn
.venv/bin/python benchmarks/regression/submit.py --status
.venv/bin/python benchmarks/regression/submit.py --wait 600
```

For each dataset, the pending EvoDAG units go into task files
`logs/<dataset>.<stamp>-<k>.tasks.json` and are submitted as job arrays named
`reg-<dataset>` of at most `--max-array` tasks (1000 by default; the
cluster's `MaxArraySize` is 1001), one array per task file. A one-core array
`reg-<dataset>-sklearn` (16 GB) has one task per regressor that misses a
fold. An EvoDAG array asks for `workers` cores and `workers` times the memory
of a member, `ceil(1.8 * 8 * popsize * n_train / 1e6) + 1500` MB with
`n_train` the largest training part of the dataset's folds (the factor and
the base of `benchmarks/ecj2022/`), and `workers = min(--max-workers,
--max-mem-mb // member)`, at least one (and at most the 3 members in quick
mode). `--max-parallel` limits the tasks of an array that run at the same
time, `--sklearn-timeout` is passed to `run.py`, `--configs`, `--datasets`
and `--repeats N` restrict what is submitted, `--quick` uses the quick
parameters and `--no-sklearn` leaves the regressors out. Datasets go heaviest
first; a dataset with jobs in the queue is skipped, and if `squeue` fails
nothing is submitted. What is done is never submitted again, so running the
same command again is always safe; every submission is appended to
`logs/submissions.jsonl`. Without `sbatch` on the PATH only `--dry-run`
works.

- `--dry-run` writes and submits nothing: it prints every `sbatch` command
  followed by its tasks, cores and memory.
- `--smoke` is the five smallest datasets of the manifest (forest_fires,
  student_performance_por, energy_efficiency, cars and QSAR_fish_toxicity),
  in quick mode, repeat 0 and fold 0 only, every configuration and every
  regressor: 105 EvoDAG units and 85 fits, minutes on the cluster.
- `--status` prints, per dataset and configuration, the units finished,
  partial, failed and missing, the folds of the regressors and the jobs in
  the queue; `--wait SECONDS` submits nothing, waits until the queue has no
  job of the campaign and prints one line of progress.

### Cost

The campaign has 21 configurations × 800 (repeat, fold) pairs = 16 800
EvoDAG units, that is 504 000 members, plus 17 regressors × 800 folds = 13 600
scikit-learn fits; on an empty results directory `--dry-run` prints 80 arrays
(one scikit-learn array per dataset, one EvoDAG array of 210 units for each
10-fold task and three, of 1 000, 1 000 and 100 units, for each 10 × 10
task).
Measured on the maintainer's login node (one core per member): the quick
EvoDAG unit `--dataset forest_fires --config rnd-rnd --repeat 0 --fold 0
--quick --workers 3` took 2.3 s wall-clock (0.1 s of fitting for its three
members), and the scikit-learn unit with `--quick` on forest_fires (all 15
regressors on its 100 folds, 1 500 fits) took 3 min 17 s, about 0.13 s per
fit. *Estimate, not a measurement:* a full member uses popsize 4000 and early
stopping after 4000 rounds without improvement, and its time grows with
`n_train` and the length of the run, from minutes on the smallest datasets to
hours on the largest (up to 64 800 training rows), so the campaign is of the
order of tens of thousands of CPU hours; start with `--smoke`, then
`--repeats 1` or a few `--datasets`, and read the `fit_seconds` of the first
results before submitting the rest.

## Summarising the results

```bash
.venv/bin/python benchmarks/regression/summary.py
.venv/bin/python benchmarks/regression/summary.py --quick --output tables.md
.venv/bin/python benchmarks/regression/summary.py --root DIR
.venv/bin/python benchmarks/regression/summary.py --repeats 1
```

`summary.py` reads the results of `run.py` (those of `--quick` runs with
`--quick`) and prints Markdown, or writes it to `--output`. The score of a
system on a dataset is the mean over every (repeat, fold) of the dataset's
OpenML task (only of its first N repeats with `--repeats N`), and only when
every fold has a result, so systems are always compared on the same splits; otherwise the cell is `-` and the dataset is
incomplete for that system. An EvoDAG unit counts only with the expected
number of members (30, or 3 with `--quick`) and `"interface": "sklearn"`, and
a scikit-learn fold with an `error` counts as missing. The four tables:

1. the test RMSE of the EvoDAG configurations;
2. the test RMSE of the configurations and the seventeen scikit-learn
   regressors together;
3. the test R² of the same systems (higher is better);
4. their training seconds per training example (the sum over the members
   for EvoDAG; rank 1 is the fastest).

Each cell has the rank of the system on the dataset in parentheses: 1 plus
the number of strictly better systems, so a tie shares the best rank. The
columns are sorted by the average rank, computed on the datasets where every
system of the table has a result; the others are listed as incomplete, and
the Friedman test p-value over the complete datasets closes each table
(scipy is optional; without it, or with fewer than 3 systems or 2 complete
datasets, a sentence says that it is not computed). RMSE is never averaged
across datasets, because its scale differs from one dataset to another; only
the ranks are.

## Results

Repeat 0 of every task (350 folds: 10 per dataset) was run on the cluster
(three nodes of about 60 cores and 240 GB) for the 21 configurations of
`configs.py`, with 30 members per unit (7 350 units, 220 500 members), and for
the seventeen scikit-learn regressors on the same folds (5 950 fits). Every
unit and every fit finished, with no member error and no scikit-learn error,
so the 35 datasets are complete in every table. The other
nine repeats of the five 10 × 10-CV tasks are not run yet. The configurations
ran in two campaigns, both with EvoDAG 0.20.0, whose regression engine uses
`fitness_function` `"RSE"` (the default of `default_parameters_r.json`) on the
training and on the validation half; every `result.json` records its commit,
the version, `git_dirty` false and `fitness_function` `"RSE"`.

- The first nine configurations (`default` and the eight of #103) with commit
  `32058f3`: submitted on 2026-12-16 at 17:53 and finished on 2026-12-17 at
  17:07 (local time), about 23 h 14 min, after a smoke run (`--smoke`);
  2 968 CPU hours (the sum of `fit_seconds`).
- The twelve agreement configurations and `-all` variants added afterwards
  (see "The agreement configurations and the `-all` variants" below): submitted
  on 2026-12-18; their result files were written between 2026-12-18 at 23:48
  and 2026-12-20 at 06:20 (local time); 3 967 CPU hours.
- The regressors do not depend on EvoDAG's fitness and were not rerun: fifteen
  ran with the first campaign of repeat 0 (commit `f4d1df8`), and SGD and
  PassiveAggressive, the counterparts of two classifiers of the classification
  experiments, were added afterwards and ran on the same 350 folds with commit
  `c214379` (every fold's JSON records its commit, with `git_dirty` false);
  14.5 hours for the fifteen, and 0.011 hours for SGD and 0.014 hours for
  PassiveAggressive (700 fits).

The CPU hours of each configuration (sum of `fit_seconds` over its 350 units):

| first campaign | CPU hours | added configurations | CPU hours |
|---|---:|---|---:|
| default | 183 | agr-rnd | 183 |
| fit-fit | 268 | agr-fit | 193 |
| rnd-rnd | 152 | agr-rnd-all | 183 |
| sim-rnd | 201 | agr-fit-all | 190 |
| sim-fit | 212 | sim-rnd-all | 196 |
| prs-rnd | 225 | sim-fit-all | 199 |
| prs-fit | 242 | prs-rnd-all | 227 |
| ads-rnd | 646 | prs-fit-all | 237 |
| ads-fit--fit | 838 | agr-fit--fit | 187 |
|  |  | agr-rnd--fit | 175 |
|  |  | ads-rnd-all | 753 |
|  |  | ads-fit--fit-all | 1 244 |

The tables were made with
`.venv/bin/python benchmarks/regression/summary.py --repeats 1 --output experiments/regression/summary-rmse-21.md`.
Average ranks over the 35 datasets, in the order the summary prints them, and
the p-values of the Friedman test. The scores of the scikit-learn regressors
are those of the first campaign; their ranks change only because the EvoDAG
systems they are ranked with changed.

#### RMSE of the EvoDAG configurations

| system | average rank |
|---|---:|
| prs-fit | 7.37 |
| ads-fit--fit-all | 7.37 |
| prs-rnd | 8.26 |
| sim-fit | 8.71 |
| sim-rnd | 8.97 |
| ads-fit--fit | 9.00 |
| prs-fit-all | 9.20 |
| prs-rnd-all | 10.09 |
| sim-rnd-all | 10.37 |
| sim-fit-all | 10.40 |
| default | 11.26 |
| agr-fit--fit | 11.51 |
| agr-fit | 12.71 |
| ads-rnd | 12.86 |
| agr-fit-all | 12.89 |
| agr-rnd--fit | 12.91 |
| fit-fit | 13.20 |
| rnd-rnd | 13.26 |
| agr-rnd-all | 13.46 |
| ads-rnd-all | 13.46 |
| agr-rnd | 13.63 |

Friedman test p-value over the 35 complete datasets: 3.39e-10.

#### RMSE of EvoDAG and the scikit-learn regressors

| system | average rank |
|---|---:|
| HistGradientBoosting | 9.43 |
| prs-fit | 10.94 |
| ads-fit--fit-all | 10.94 |
| ExtraTrees | 11.20 |
| RandomForest | 11.54 |
| prs-rnd | 11.89 |
| sim-fit | 12.31 |
| sim-rnd | 12.57 |
| ads-fit--fit | 12.63 |
| prs-fit-all | 13.00 |
| GradientBoosting | 13.77 |
| prs-rnd-all | 13.97 |
| sim-fit-all | 14.17 |
| sim-rnd-all | 14.37 |
| default | 15.00 |
| agr-fit--fit | 15.54 |
| agr-fit | 16.43 |
| ads-rnd | 16.57 |
| agr-fit-all | 16.71 |
| agr-rnd--fit | 17.00 |
| rnd-rnd | 17.11 |
| fit-fit | 17.17 |
| agr-rnd-all | 17.37 |
| agr-rnd | 17.40 |
| ads-rnd-all | 17.43 |
| KNeighbors | 21.77 |
| MLP | 25.29 |
| DecisionTree | 25.71 |
| SVR | 27.09 |
| BayesianRidge | 28.09 |
| Ridge | 29.17 |
| LinearRegression | 29.86 |
| AdaBoost | 30.29 |
| SGD | 31.66 |
| Lasso | 32.40 |
| LinearSVR | 33.74 |
| ElasticNet | 34.11 |
| PassiveAggressive | 35.00 |

Friedman test p-value over the 35 complete datasets: 9.87e-116.

#### R² of EvoDAG and the scikit-learn regressors

| system | average rank |
|---|---:|
| HistGradientBoosting | 9.51 |
| ads-fit--fit-all | 10.94 |
| prs-fit | 11.14 |
| ExtraTrees | 11.23 |
| prs-rnd | 11.89 |
| RandomForest | 12.14 |
| sim-fit | 12.26 |
| sim-rnd | 12.60 |
| ads-fit--fit | 12.77 |
| prs-fit-all | 13.29 |
| GradientBoosting | 13.77 |
| sim-fit-all | 13.83 |
| prs-rnd-all | 14.26 |
| sim-rnd-all | 14.51 |
| default | 15.00 |
| agr-fit--fit | 15.69 |
| ads-rnd | 16.40 |
| agr-fit | 16.46 |
| agr-fit-all | 16.60 |
| agr-rnd--fit | 16.91 |
| fit-fit | 16.97 |
| rnd-rnd | 17.09 |
| agr-rnd-all | 17.14 |
| agr-rnd | 17.40 |
| ads-rnd-all | 17.74 |
| KNeighbors | 21.69 |
| MLP | 25.20 |
| DecisionTree | 25.83 |
| SVR | 26.94 |
| BayesianRidge | 28.23 |
| Ridge | 29.26 |
| AdaBoost | 29.74 |
| LinearRegression | 30.03 |
| SGD | 31.54 |
| Lasso | 32.34 |
| LinearSVR | 33.34 |
| ElasticNet | 33.40 |
| PassiveAggressive | 35.57 |

Friedman test p-value over the 35 complete datasets: 3.02e-113.

#### Training time per training example

| system | average rank |
|---|---:|
| PassiveAggressive | 2.40 |
| SGD | 3.00 |
| Ridge | 4.57 |
| LinearRegression | 4.63 |
| ElasticNet | 5.26 |
| Lasso | 5.49 |
| BayesianRidge | 5.91 |
| KNeighbors | 6.77 |
| LinearSVR | 8.09 |
| DecisionTree | 10.23 |
| AdaBoost | 11.86 |
| HistGradientBoosting | 12.29 |
| SVR | 12.97 |
| GradientBoosting | 13.71 |
| ExtraTrees | 14.29 |
| RandomForest | 15.74 |
| MLP | 15.80 |
| rnd-rnd | 18.94 |
| default | 21.60 |
| agr-rnd--fit | 22.83 |
| agr-rnd-all | 23.49 |
| fit-fit | 23.86 |
| agr-fit | 23.97 |
| agr-fit--fit | 24.00 |
| agr-fit-all | 24.31 |
| agr-rnd | 24.74 |
| sim-rnd | 26.57 |
| sim-rnd-all | 26.89 |
| sim-fit | 27.06 |
| sim-fit-all | 27.60 |
| prs-rnd | 30.31 |
| prs-fit | 31.77 |
| prs-rnd-all | 31.97 |
| prs-fit-all | 32.09 |
| ads-rnd | 35.17 |
| ads-rnd-all | 36.40 |
| ads-fit--fit | 36.80 |
| ads-fit--fit-all | 37.63 |

Friedman test p-value over the 35 complete datasets: 4.45e-233.

### Pairwise tests and the regression default

The Friedman test of the 21 configurations (p = 3.39e-10) says that some of
them differ, not which pairs. `pairwise.py` runs the pairwise tests that
decide whether a configuration should replace `default` in regression:

```bash
.venv/bin/python benchmarks/regression/pairwise.py
.venv/bin/python benchmarks/regression/pairwise.py --output pairwise.md --repeats 1 --root DIR
```

Method: a two-sided Wilcoxon signed-rank test (`scipy.stats.wilcoxon`,
`zero_method="wilcox"`) on the paired per-dataset mean test RMSEs of each
pair, with Holm's correction over all the tests, and the Nemenyi critical
difference of the average ranks (Demšar 2006) as a global view. It reads the
results that `summary.py` reads (`--repeats` is 1 by default, the scope of the
campaign; `--output` and `--root` as in `summary.py`) and uses the datasets
where every configuration has a result, here all 35. A pair whose RMSEs are
equal on every dataset is not tested and gets p = 1 (none is here); scipy is
optional, and without it only the ranks and the critical difference are
printed. The table of critical values stops at 10 configurations, so with the
21 configurations the Nemenyi critical difference is reported as not computed.
The numbers below were made with
`.venv/bin/python benchmarks/regression/pairwise.py --output experiments/regression/pairwise-21.md`:
210 pairs over 35 datasets.

`default` and the three best configurations by average rank (`prs-fit` 7.37,
`ads-fit--fit-all` 7.37, `prs-rnd` 8.26, `default` 11.26; the ratio is the
median over the datasets of the RMSE of the first divided by that of the
second; wins and losses are the datasets where the first has a lower or a
higher RMSE):

| pair (a vs b) | median RMSE ratio a / b | datasets a < b | datasets a > b | p | Holm p | significant |
|---|---:|---:|---:|---:|---:|---:|
| prs-fit vs ads-fit--fit-all | 1.0003 | 15 | 20 | 0.5014 | 1 | no |
| prs-fit vs prs-rnd | 0.9997 | 22 | 13 | 0.08104 | 1 | no |
| prs-fit vs default | 0.9973 | 22 | 13 | 0.01013 | 1 | no |
| ads-fit--fit-all vs prs-rnd | 0.9990 | 20 | 15 | 0.4609 | 1 | no |
| ads-fit--fit-all vs default | 0.9935 | 26 | 9 | 0.001027 | 0.191 | no |
| prs-rnd vs default | 0.9982 | 21 | 14 | 0.02196 | 1 | no |

The 21 pairs that are significant after Holm's correction, `a` being the
configuration with the better average rank (the other 189 are in the file):

| pair (a vs b) | median RMSE ratio a / b | datasets a < b | datasets a > b | p | Holm p | significant |
|---|---:|---:|---:|---:|---:|---:|
| prs-fit vs agr-fit--fit | 0.9948 | 26 | 9 | 0.000151 | 0.0293 | yes |
| prs-fit vs agr-fit | 0.9938 | 30 | 5 | 6.335e-06 | 0.001299 | yes |
| prs-fit vs agr-fit-all | 0.9929 | 26 | 9 | 0.000243 | 0.04665 | yes |
| prs-fit vs agr-rnd--fit | 0.9925 | 29 | 6 | 3.255e-06 | 0.0006835 | yes |
| prs-fit vs agr-rnd-all | 0.9921 | 25 | 10 | 0.000243 | 0.04665 | yes |
| prs-fit vs agr-rnd | 0.9936 | 30 | 5 | 5.096e-06 | 0.00106 | yes |
| ads-fit--fit-all vs agr-fit | 0.9930 | 27 | 8 | 0.0001283 | 0.0254 | yes |
| ads-fit--fit-all vs agr-rnd--fit | 0.9875 | 27 | 8 | 0.0001283 | 0.0254 | yes |
| ads-fit--fit-all vs rnd-rnd | 0.9903 | 28 | 7 | 7.098e-05 | 0.01413 | yes |
| ads-fit--fit-all vs ads-rnd-all | 0.9845 | 29 | 6 | 5.685e-06 | 0.001177 | yes |
| ads-fit--fit-all vs agr-rnd | 0.9874 | 27 | 8 | 0.0001392 | 0.02729 | yes |
| prs-rnd vs agr-fit | 0.9949 | 27 | 8 | 5.452e-05 | 0.01101 | yes |
| prs-rnd vs agr-fit-all | 0.9949 | 26 | 9 | 0.0002625 | 0.04987 | yes |
| prs-rnd vs agr-rnd--fit | 0.9937 | 28 | 7 | 5.957e-05 | 0.01197 | yes |
| prs-rnd vs agr-rnd | 0.9937 | 29 | 6 | 1.073e-05 | 0.002188 | yes |
| sim-fit vs agr-fit | 0.9951 | 28 | 7 | 5.685e-06 | 0.001177 | yes |
| sim-fit vs agr-rnd--fit | 0.9916 | 28 | 7 | 5.957e-05 | 0.01197 | yes |
| sim-fit vs agr-rnd-all | 0.9934 | 28 | 7 | 0.0001392 | 0.02729 | yes |
| sim-fit vs agr-rnd | 0.9932 | 28 | 7 | 4.082e-06 | 0.0008531 | yes |
| sim-rnd vs agr-fit | 0.9971 | 27 | 8 | 0.0001774 | 0.03424 | yes |
| sim-rnd vs agr-rnd | 0.9937 | 29 | 6 | 1.073e-05 | 0.002188 | yes |

Every significant pair has, as its worse configuration, one of the six
agreement configurations (19 pairs), `rnd-rnd` or `ads-rnd-all` (both against
`ads-fit--fit-all`); `prs-fit` is significantly better than the six agreement
configurations and than nothing else. No configuration is significantly better
or worse than `default`: `prs-fit` has a lower RMSE than `default` on 22 of the
35 datasets (median ratio 0.9973, raw p 0.0101), but its Holm p over the 210
tests is 1, and the closest, `ads-fit--fit-all` against `default` (median ratio
0.9935, 26 of 35 datasets), has Holm p 0.191. The three best configurations are
statistically tied with each other (Holm p 1 for each of their pairs).

**The choice of the default.** The pairwise tests that led to the choice were
run on the first nine configurations (36 pairs): `prs-fit` had the best
average rank (3.89 against 5.17 for `default`), a lower RMSE than `default` on
22 of the 35 datasets, a small margin (median RMSE ratio 0.9973, 0.27 %) and
no significant difference once the 36 tests were corrected (raw p 0.0101, Holm
p 0.324); `prs-fit` and `sim-fit` against `rnd-rnd` were the only significant
pairs. The recommendation was to keep `default`, naming `prs-fit` as the
candidate if a change were made anyway: it was first by average rank and cost
about as much as `default` (242 against 183 CPU hours), whereas `ads-fit--fit`,
tied with it, cost about 3–4 times as much (838). With the 21 configurations
`prs-fit` keeps the best average rank (7.37, tied at two decimals with
`ads-fit--fit-all`; 7.00 against 7.11 without `default`), and
`ads-fit--fit-all` costs about five times as much (1 244 CPU hours). The
evidence is limited to repeat 0, the 35 datasets of OpenML-CTR23 and RMSE.

**The maintainer's decision.** After the tests of the nine configurations the
maintainer adopted `prs-fit` as the regression default of EvoDAG 0.20.0:
`default_parameters_r.json` now has `selection` `"pearson"`,
`negative_selection` true, `first_selection` `"random"`,
`heuristic_functions` `"tailored"` and `random_generations` 0 (its
`time_limit` stays 3600 and its `fitness_function` `"RSE"`), and the
regression golden files were re-recorded. The pairwise test did not find
`prs-fit` significantly better than the previous default (Holm p 0.324 then,
1 with the 210 tests); the choice rests on its best average rank at a cost
close to that of `default`. In every table of these campaigns `default` names
the regression file as it was when the first campaign ran (tournaments on
fitness, `random_generations` 1), not the new file; since `configs.py` keeps
`default` meaning "the regression file", a later campaign would run `prs-fit`
twice, under both names.

## Classification and regression

`compare.py` puts the two campaigns side by side: the classification
experiments of `benchmarks/ecj2022/` (macro-F1 on the test set) and the
regression results of repeat 0 above (test RMSE). It reads the stored results
of both and runs nothing.

```bash
.venv/bin/python benchmarks/regression/compare.py
.venv/bin/python benchmarks/regression/compare.py --output compare.md --repeats 1 --root DIR
```

It ranks only the systems that exist in both tasks: the EvoDAG
configurations whose name is in both `configs.py` (`shared_configs()`: the 20
configurations of `configs.py` other than `default`, that is every
configuration of the classification experiments except `nvs-rnd`; regression's
`default` has no classification counterpart and is left out) and the 12
scikit-learn algorithms with a counterpart in both (`CLASSIFIER_COUNTERPARTS`,
shown as `Regressor / Classifier` when the names differ). It prints the rank
analysis first, then the two analyses below. On every dataset the systems are
ranked among themselves with the rule of the summaries (1 plus the number of
strictly better systems), and the ranks are averaged over the datasets where
all of them have a result: the 30 classification datasets and the 35
regression datasets. `--repeats N` is passed to the regression summary
(default 1), `--output` writes the Markdown to a file and `--root` is the
experiments directory. The numbers below were made with
`.venv/bin/python benchmarks/regression/compare.py --output experiments/regression/compare-21.md`.

The tasks differ in their datasets (30 UCI problems against 35 OpenML-CTR23
problems), their metrics (macro-F1 against RMSE) and their protocols
(classification uses the official split of a dataset or a stratified 70/30
split, regression the 10 folds of repeat 0 of the OpenML cross-validation), so
the ranks compare positions among the same algorithms, not scores.

### Rank analysis: classification, regression and both tasks

The first table of `compare.py` ranks the 32 common systems three times: in
classification (30 datasets), in regression (35 datasets) and over the 65
datasets of both tasks pooled. On every dataset the 32 systems are ranked by
the metric of its task (macro-F1, higher is better; RMSE, lower is better),
and the ranks are averaged; the place is 1 plus the number of systems with a
lower average rank. The pooled ranking weighs every dataset the same, so
regression (35 datasets) weighs slightly more than classification (30), and,
as everywhere in this section, the ranks compare positions, not metric
values. Its classification and regression columns are the same numbers as
the table of the next subsection.

| system | kind | classification average rank | classification place | regression average rank | regression place | both tasks average rank | both tasks place |
|---|---:|---:|---:|---:|---:|---:|---:|
| ExtraTrees | scikit-learn | 9.77 | 2 | 9.71 | 1 | 9.74 | 1 |
| RandomForest | scikit-learn | 10.33 | 4 | 10.11 | 4 | 10.22 | 2 |
| prs-fit | EvoDAG | 11.97 | 11 | 9.89 | 2 | 10.85 | 3 |
| prs-fit-all | EvoDAG | 10.50 | 5 | 11.86 | 9 | 11.23 | 4 |
| GradientBoosting | scikit-learn | 10.30 | 3 | 12.20 | 10 | 11.32 | 5 |
| sim-rnd | EvoDAG | 12.13 | 12 | 11.34 | 7 | 11.71 | 6 |
| sim-fit | EvoDAG | 12.47 | 15 | 11.20 | 6 | 11.78 | 7 |
| prs-rnd | EvoDAG | 12.97 | 16 | 10.77 | 5 | 11.78 | 7 |
| ads-fit--fit-all | EvoDAG | 15.77 | 22 | 9.91 | 3 | 12.62 | 9 |
| rnd-rnd | EvoDAG | 9.70 | 1 | 15.63 | 19 | 12.89 | 10 |
| prs-rnd-all | EvoDAG | 13.07 | 17 | 12.74 | 11 | 12.89 | 10 |
| agr-fit--fit | EvoDAG | 11.50 | 10 | 14.09 | 14 | 12.89 | 10 |
| agr-fit-all | EvoDAG | 10.90 | 6 | 15.34 | 17 | 13.29 | 13 |
| agr-fit | EvoDAG | 11.33 | 8 | 15.00 | 15 | 13.31 | 14 |
| ads-fit--fit | EvoDAG | 15.50 | 21 | 11.46 | 8 | 13.32 | 15 |
| agr-rnd | EvoDAG | 10.97 | 7 | 15.97 | 21 | 13.66 | 16 |
| sim-fit-all | EvoDAG | 14.60 | 19 | 12.94 | 12 | 13.71 | 17 |
| agr-rnd-all | EvoDAG | 11.33 | 8 | 15.97 | 21 | 13.83 | 18 |
| agr-rnd--fit | EvoDAG | 12.20 | 13 | 15.46 | 18 | 13.95 | 19 |
| fit-fit | EvoDAG | 12.37 | 14 | 15.80 | 20 | 14.22 | 20 |
| sim-rnd-all | EvoDAG | 15.87 | 23 | 13.14 | 13 | 14.40 | 21 |
| ads-rnd | EvoDAG | 14.07 | 18 | 15.23 | 16 | 14.69 | 22 |
| ads-rnd-all | EvoDAG | 17.37 | 25 | 16.09 | 23 | 16.68 | 23 |
| MLP | scikit-learn | 15.27 | 20 | 21.94 | 25 | 18.86 | 24 |
| KNeighbors | scikit-learn | 20.03 | 26 | 19.17 | 24 | 19.57 | 25 |
| DecisionTree | scikit-learn | 16.23 | 24 | 22.69 | 26 | 19.71 | 26 |
| SVR / SVC | scikit-learn | 22.87 | 29 | 23.40 | 27 | 23.15 | 27 |
| LinearRegression / LogisticRegression | scikit-learn | 20.50 | 28 | 26.29 | 28 | 23.62 | 28 |
| LinearSVR / LinearSVC | scikit-learn | 20.23 | 27 | 28.94 | 31 | 24.92 | 29 |
| AdaBoost | scikit-learn | 23.97 | 30 | 26.46 | 29 | 25.31 | 30 |
| SGD | scikit-learn | 27.20 | 31 | 27.49 | 30 | 27.35 | 31 |
| PassiveAggressive | scikit-learn | 28.57 | 32 | 29.66 | 32 | 29.15 | 32 |

- Classification: 30 datasets, Friedman test p-value 1.81e-38.
- Regression: 35 datasets, Friedman test p-value 6.87e-77.
- Both tasks: 65 datasets, Friedman test p-value 1.48e-116.

Best EvoDAG configuration: classification `rnd-rnd` (place 1); regression `prs-fit` (place 2); both tasks `prs-fit` (place 3).

In the pooled ranking ExtraTrees (9.74) and RandomForest (10.22) take the
first two places and `prs-fit` the third (10.85), ahead of `prs-fit-all`
(11.23) and GradientBoosting (11.32); the 20 EvoDAG configurations take places
3 to 23, all of them ahead of the other nine scikit-learn algorithms (MLP,
24th, has 18.86). The Friedman test rejects equal ranks (p = 1.48e-116 over
the 65 datasets) but says nothing about any pair, so places that differ by a
fraction of a rank should not be read as real differences. `rnd-rnd` is the
best EvoDAG configuration, and the first system, in classification; `prs-fit`
is the best in regression (second, behind ExtraTrees) and in the pooled
ranking. The systems that move most between the classification and the
regression rankings are `rnd-rnd` (place 1 to 19), the agreement
configurations (from places 6 to 13 to places 14 to 21), LinearSVR /
LinearSVC (27 to 31) and GradientBoosting (3 to 10), which rank worse in
regression, and `ads-fit--fit-all` (22 to 3), `ads-fit--fit` (21 to 8),
`sim-rnd-all` (23 to 13) and `prs-rnd` (16 to 5), which rank better; the last
place (PassiveAggressive) is the same in the three rankings. These statements
describe the stored results only; the reasons for the moves were not measured.

### EvoDAG against the same competitors

Average ranks among the 32 shared systems; the difference is regression minus
classification (a negative difference is a better place in regression).

| system | kind | classification average rank | regression average rank | difference |
|---|---:|---:|---:|---:|
| ExtraTrees | scikit-learn | 9.77 | 9.71 | -0.05 |
| RandomForest | scikit-learn | 10.33 | 10.11 | -0.22 |
| prs-fit | EvoDAG | 11.97 | 9.89 | -2.08 |
| prs-fit-all | EvoDAG | 10.50 | 11.86 | +1.36 |
| GradientBoosting | scikit-learn | 10.30 | 12.20 | +1.90 |
| sim-rnd | EvoDAG | 12.13 | 11.34 | -0.79 |
| sim-fit | EvoDAG | 12.47 | 11.20 | -1.27 |
| prs-rnd | EvoDAG | 12.97 | 10.77 | -2.20 |
| rnd-rnd | EvoDAG | 9.70 | 15.63 | +5.93 |
| agr-fit--fit | EvoDAG | 11.50 | 14.09 | +2.59 |
| ads-fit--fit-all | EvoDAG | 15.77 | 9.91 | -5.85 |
| prs-rnd-all | EvoDAG | 13.07 | 12.74 | -0.32 |
| agr-fit-all | EvoDAG | 10.90 | 15.34 | +4.44 |
| agr-fit | EvoDAG | 11.33 | 15.00 | +3.67 |
| agr-rnd | EvoDAG | 10.97 | 15.97 | +5.00 |
| ads-fit--fit | EvoDAG | 15.50 | 11.46 | -4.04 |
| agr-rnd-all | EvoDAG | 11.33 | 15.97 | +4.64 |
| sim-fit-all | EvoDAG | 14.60 | 12.94 | -1.66 |
| agr-rnd--fit | EvoDAG | 12.20 | 15.46 | +3.26 |
| fit-fit | EvoDAG | 12.37 | 15.80 | +3.43 |
| sim-rnd-all | EvoDAG | 15.87 | 13.14 | -2.72 |
| ads-rnd | EvoDAG | 14.07 | 15.23 | +1.16 |
| ads-rnd-all | EvoDAG | 17.37 | 16.09 | -1.28 |
| MLP | scikit-learn | 15.27 | 21.94 | +6.68 |
| DecisionTree | scikit-learn | 16.23 | 22.69 | +6.45 |
| KNeighbors | scikit-learn | 20.03 | 19.17 | -0.86 |
| SVR / SVC | scikit-learn | 22.87 | 23.40 | +0.53 |
| LinearRegression / LogisticRegression | scikit-learn | 20.50 | 26.29 | +5.79 |
| LinearSVR / LinearSVC | scikit-learn | 20.23 | 28.94 | +8.71 |
| AdaBoost | scikit-learn | 23.97 | 26.46 | +2.49 |
| SGD | scikit-learn | 27.20 | 27.49 | +0.29 |
| PassiveAggressive | scikit-learn | 28.57 | 29.66 | +1.09 |

Friedman test p-value: classification 1.81e-38; regression 6.87e-77.

The best EvoDAG configuration of each task, its place among the 32 systems in the order of the average ranks, and the common algorithms with a lower (better) average rank.

| task | best EvoDAG configuration | average rank | place | common algorithms above it |
|---|---:|---:|---:|---:|
| classification | rnd-rnd | 9.70 | 1 of 32 | 0 |
| regression | prs-fit | 9.89 | 2 of 32 | 1 (ExtraTrees) |

### The shared configurations

The 20 shared configurations ranked among themselves.

| configuration | classification average rank | regression average rank |
|---|---:|---:|
| fit-fit | 8.70 | 12.66 |
| rnd-rnd | 6.20 | 12.60 |
| sim-rnd | 8.33 | 8.49 |
| sim-fit | 8.63 | 8.37 |
| prs-rnd | 9.43 | 7.86 |
| prs-fit | 8.27 | 7.00 |
| ads-rnd | 10.07 | 12.26 |
| ads-fit--fit | 11.33 | 8.57 |
| agr-rnd | 7.30 | 13.03 |
| agr-fit | 7.53 | 12.09 |
| agr-rnd-all | 7.83 | 12.86 |
| agr-fit-all | 7.23 | 12.31 |
| sim-rnd-all | 11.87 | 9.97 |
| sim-fit-all | 10.57 | 9.97 |
| prs-rnd-all | 9.37 | 9.74 |
| prs-fit-all | 7.20 | 8.86 |
| agr-fit--fit | 7.73 | 10.97 |
| agr-rnd--fit | 8.37 | 12.29 |
| ads-rnd-all | 13.00 | 12.89 |
| ads-fit--fit-all | 11.83 | 7.11 |

Friedman test p-value: classification 2.82e-06; regression 1.83e-10.

Agreement of the two orderings of the average ranks: Spearman's rho -0.249, Kendall's tau-b -0.185 (p-values: Spearman 0.29, Kendall 0.256).

### Analysis

Against the same twelve competitors, EvoDAG is near the top in both tasks.
Its best configuration is first of 32 in classification (`rnd-rnd`, 9.70) and
second of 32 in regression (`prs-fit`, 9.89, behind ExtraTrees, 9.71). The
tree ensembles lead the scikit-learn algorithms in both tasks: ExtraTrees,
RandomForest and GradientBoosting are second, fourth and third in
classification, and first, fourth and tenth in regression. GradientBoosting is
the competitor that loses most ground among the three: in regression seven
EvoDAG configurations are ahead of it.

The other nine scikit-learn algorithms are behind every EvoDAG configuration
in regression and behind most of them in classification, where MLP (15.27,
20th) is ahead of `ads-fit--fit`, `ads-fit--fit-all`, `sim-rnd-all` and
`ads-rnd-all`, and DecisionTree (16.23, 24th) of `ads-rnd-all`. MLP,
DecisionTree, LinearRegression / LogisticRegression and LinearSVR / LinearSVC
rank between 5.8 and 8.7 places worse in regression than in classification;
among the EvoDAG configurations the largest moves are `rnd-rnd`, 5.93 places
worse, and `ads-fit--fit-all`, 5.85 places better. The Friedman tests reject
equal ranks among the 32 systems in both tasks (p = 1.81e-38 and 6.87e-77),
but no pairwise test was run on these tables, so differences of a fraction of
a rank should not be read as real differences.

The configurations do not keep their order. Ranked among themselves, the
Friedman test finds differences in both tasks (p = 2.82e-06 in classification
and 1.83e-10 in regression), but the two orderings are unrelated or slightly
reversed: Spearman's rho is -0.249 and Kendall's tau-b -0.185, with p-values
of 0.29 and 0.256, so there is no evidence that the order in one task predicts
the order in the other. `rnd-rnd`, first in classification, is 16th in
regression; the six agreement configurations, between the 3rd and the 10th
place in classification, are between the 11th and the 20th in regression;
`prs-fit` moves from 8th to first and `ads-fit--fit-all` from 18th to second.
The regression results cover only repeat 0, and the reasons for the change of
order were not measured.

The Performance page of the user site leaves `default` out, as the
classification experiments do since `default` was removed from them: its
tables have the 20 configurations and the 17 regressors. The ranks, the
Friedman p-values and the pairwise tests without `default` (190 pairs) were
made with the stored results and the scripts as they are, removing `default`
from `CONFIGS` in memory, run from this directory:

```python
import summary, pairwise, compare
summary.configs.CONFIGS.pop('default')
summary.main(['--repeats', '1', '--output', '../../experiments/regression/site/summary-rmse-20.md'])
pairwise.main(['--output', '../../experiments/regression/site/pairwise-20.md'])
compare.main(['--output', '../../experiments/regression/site/compare-20.md'])
```

(`pairwise` and `compare` share the `configs` module of `summary`.) Without
`default`, `prs-fit` is first of the 20 configurations (7.00) and second of
the 37 systems by RMSE (10.57), behind HistGradientBoosting (9.14) and ahead
of `ads-fit--fit-all` (10.69); 21 of the 190 pairs are significant, the same
pairs as with `default`. The comparison of the two tasks leaves `default` out
in both cases.

### The fitness of 0.20.0 against the previous one

The previous campaign of repeat 0 (commit `f4d1df8`, EvoDAG 0.19.0) ran the same
nine configurations on the same 350 folds with the old regression fitness:
`-SAE` on the training half and `-RSE` on the validation half. The table gives
the average rank of each configuration in the RMSE table of the nine EvoDAG
configurations of each campaign (ranked within its own campaign, 35 datasets),
the number of datasets where the mean RMSE of the new campaign is lower or
higher than that of the old one for the same configuration, the median ratio
of the new mean RMSE to the old one, and the CPU hours (sum of
`fit_seconds`).

| configuration | old average rank | new average rank | datasets with lower RMSE | datasets with higher RMSE | median RMSE ratio new / old | CPU hours old | CPU hours new |
|---|---:|---:|---:|---:|---:|---:|---:|
| prs-fit | 3.83 | 3.89 | 20 | 15 | 0.9995 | 250 | 242 |
| sim-fit | 4.29 | 4.46 | 18 | 17 | 0.9998 | 219 | 212 |
| prs-rnd | 4.54 | 4.54 | 20 | 15 | 0.9995 | 229 | 225 |
| default | 4.77 | 5.17 | 21 | 14 | 0.9999 | 179 | 183 |
| sim-rnd | 4.89 | 4.74 | 21 | 14 | 0.9997 | 209 | 201 |
| ads-fit--fit | 5.20 | 4.11 | 24 | 11 | 0.9972 | 818 | 838 |
| rnd-rnd | 5.26 | 6.17 | 16 | 19 | 1.0003 | 145 | 152 |
| fit-fit | 5.83 | 5.86 | 23 | 12 | 0.9980 | 266 | 268 |
| ads-rnd | 6.37 | 6.03 | 21 | 14 | 0.9992 | 649 | 646 |

Friedman test p-value of the configurations: 0.00417 in the old campaign and
0.000729 in the new one. Total CPU time: 2 965 hours in the old campaign and
2 968 hours in the new one. Among all 26 systems of the RMSE table (the nine
configurations and the seventeen regressors), the best EvoDAG configuration is
`prs-fit` in both campaigns, fourth in both (average rank 7.57 before, 7.46
now), behind HistGradientBoosting, ExtraTrees and RandomForest.

Eight of the nine configurations have a lower mean RMSE on more datasets than
not, but the median ratios are within 0.3 % of 1 and no paired test was run,
so the change of fitness should not be read as a clear improvement or
deterioration. The largest move in the ranks is `ads-fit--fit` (from sixth to
second), with `rnd-rnd` moving from seventh to last; the reasons were not
measured.

## Status and next step

The first campaign of repeat 0 (commit `f4d1df8`, before EvoDAG 0.20.0) used
the regression engine of that time, which ignored `fitness_function`: it
measured an individual with `-SAE`, the sum of absolute errors, on the training
half, and with `-RSE`, the relative squared error, on the validation half that
drives the early stopping and chooses the final model. In classification one
configurable measure (macro-F1 in these experiments) is used in both halves.

As of EvoDAG 0.20.0 the regression engine takes the measure from
`fitness_function`, `"RSE"` (the default) or `"RAE"`, and uses the same measure
on the training and on the validation half. The results above (the sections
Results and "Classification and regression") come from the new engine, with
RSE, in the campaigns of repeat 0 described in Results; the comparison with
the first campaign is in "The fitness of 0.20.0 against the previous one". The
EvoDAG results of the first campaign are kept, as they were, in the ignored
directory `experiments/regression/results-sae-rse/`; the scikit-learn results
were not rerun and are shared by both campaigns.

Repeats 1 to 9 of the five 10 × 10-CV tasks were not run and are left for a
later campaign.

### The agreement configurations and the `-all` variants

The first campaigns had 8 of the 21 configurations of `benchmarks/ecj2022/`:
the six agreement configurations and the six `-all` variants had been left
out (the `-all` variants to keep the campaign affordable). A review of the run
of the Performance page (fix-1) added the twelve to `configs.py`, so that every
configuration of the classification experiments that runs in regression is
here; only `nvs-rnd` is missing, because novelty search is not implemented in
regression. The twelve were submitted for repeat 0 on 2026-12-18 with

```bash
.venv/bin/python benchmarks/regression/submit.py --repeats 1 --no-sklearn --configs agr-rnd agr-fit agr-rnd-all agr-fit-all sim-rnd-all sim-fit-all prs-rnd-all prs-fit-all agr-fit--fit agr-rnd--fit ads-rnd-all ads-fit--fit-all
```

(12 × 350 = 4 200 units, 126 000 members), with the same commit for every
unit; each `result.json` records it. The campaign finished: the result files
were written between 2026-12-18 at 23:48 and 2026-12-20 at 06:20 (local
time), every one of the 4 200 units has its 30 members, no member wrote an
error. The twelve took 3 967 CPU hours (the sum
of `fit_seconds`), against 2 968 for the first nine. The tables of Results,
the pairwise tests and the comparison of the two tasks above have the 21
configurations; `compare.py` takes the shared configurations by name, so it
ranks the 20 shared configurations. The Nemenyi table of `pairwise.py`
(Demšar 2006) stops at 10 systems, so with the 21 configurations it reports
the critical difference as not computed.
