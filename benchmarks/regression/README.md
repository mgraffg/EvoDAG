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

The campaign of repeat 0 was run on the cluster (three nodes of about 60 cores
and 240 GB) with commit `32058f3`, EvoDAG 0.20.0, whose regression engine uses
`fitness_function` `"RSE"` (the default of `default_parameters_r.json`) on the
training and on the validation half; every `result.json` records the commit,
the version, `git_dirty` false and `fitness_function` `"RSE"`. Scope: repeat 0
of every task (350 folds: 10 per dataset), the nine configurations of
`configs.py` with 30 members per unit (3 150 units, 94 500 members) and the
seventeen scikit-learn regressors on the same folds (5 950 fits). The
regressors do not depend on EvoDAG's fitness and were not rerun: fifteen ran
with the first campaign of repeat 0 (commit `f4d1df8`), and SGD and
PassiveAggressive, the counterparts of two classifiers of the classification
experiments, were added afterwards and ran on the same 350 folds with commit
`c214379` (every fold's JSON records its commit, with `git_dirty` false).
Every unit and every fit finished, with no member error, no scikit-learn error
and no resubmission, so the 35 datasets are complete in every table. The other
nine repeats of the five 10 × 10-CV tasks are not run yet.

- Wall time: submitted on 2026-12-16 at 17:53 and finished on 2026-12-17 at
  17:07 (local time), about 23 h 14 min, after a smoke run (`--smoke`).
- CPU time (the sum of `fit_seconds`): 2 968 hours for the EvoDAG members;
  14.5 hours for the fifteen scikit-learn regressors of the first campaign, and
  0.011 hours for SGD and 0.014 hours for PassiveAggressive (700 fits).

The tables were made with
`.venv/bin/python benchmarks/regression/summary.py --repeats 1`. Average ranks
over the 35 datasets, in the order the summary prints them, and the p-values
of the Friedman test. The scores of the scikit-learn regressors are those of
the first campaign; their ranks change only because the EvoDAG systems they
are ranked with changed.

#### RMSE of the EvoDAG configurations

| system | average rank |
|---|---:|
| prs-fit | 3.89 |
| ads-fit--fit | 4.11 |
| sim-fit | 4.46 |
| prs-rnd | 4.54 |
| sim-rnd | 4.74 |
| default | 5.17 |
| fit-fit | 5.86 |
| ads-rnd | 6.03 |
| rnd-rnd | 6.17 |

Friedman test p-value over the 35 complete datasets: 0.000729.

#### RMSE of EvoDAG and the scikit-learn regressors

| system | average rank |
|---|---:|
| HistGradientBoosting | 6.03 |
| ExtraTrees | 7.03 |
| RandomForest | 7.31 |
| prs-fit | 7.46 |
| ads-fit--fit | 7.74 |
| sim-fit | 8.06 |
| prs-rnd | 8.17 |
| sim-rnd | 8.34 |
| GradientBoosting | 8.74 |
| default | 8.91 |
| ads-rnd | 9.74 |
| fit-fit | 9.83 |
| rnd-rnd | 10.03 |
| KNeighbors | 13.89 |
| MLP | 16.20 |
| DecisionTree | 16.31 |
| BayesianRidge | 16.69 |
| Ridge | 17.31 |
| SVR | 17.49 |
| LinearRegression | 18.00 |
| AdaBoost | 19.31 |
| SGD | 19.74 |
| Lasso | 20.66 |
| LinearSVR | 21.97 |
| ElasticNet | 22.43 |
| PassiveAggressive | 23.34 |

Friedman test p-value over the 35 complete datasets: 1.39e-88.

#### R² of EvoDAG and the scikit-learn regressors

| system | average rank |
|---|---:|
| HistGradientBoosting | 6.11 |
| ExtraTrees | 7.06 |
| RandomForest | 7.57 |
| prs-fit | 7.63 |
| ads-fit--fit | 7.77 |
| sim-fit | 8.03 |
| prs-rnd | 8.14 |
| sim-rnd | 8.29 |
| GradientBoosting | 8.69 |
| default | 8.91 |
| ads-rnd | 9.74 |
| fit-fit | 9.83 |
| rnd-rnd | 10.09 |
| KNeighbors | 13.83 |
| MLP | 16.14 |
| DecisionTree | 16.43 |
| BayesianRidge | 16.69 |
| SVR | 17.34 |
| Ridge | 17.43 |
| LinearRegression | 18.20 |
| AdaBoost | 19.06 |
| SGD | 19.71 |
| Lasso | 20.66 |
| LinearSVR | 21.69 |
| ElasticNet | 22.03 |
| PassiveAggressive | 23.69 |

Friedman test p-value over the 35 complete datasets: 4.37e-87.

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
| rnd-rnd | 18.37 |
| default | 19.77 |
| fit-fit | 20.37 |
| sim-rnd | 21.06 |
| sim-fit | 21.29 |
| prs-rnd | 22.60 |
| prs-fit | 23.54 |
| ads-rnd | 25.03 |
| ads-fit--fit | 25.97 |

Friedman test p-value over the 35 complete datasets: 2.31e-158.

### Pairwise tests and the regression default

The Friedman test of the nine configurations (p = 0.000729) says that some
of them differ, not which pairs. `pairwise.py` runs the pairwise tests that
decide whether a configuration should replace `default` in regression:

```bash
.venv/bin/python benchmarks/regression/pairwise.py
.venv/bin/python benchmarks/regression/pairwise.py --output pairwise.md --repeats 1 --root DIR
```

Method: a two-sided Wilcoxon signed-rank test (`scipy.stats.wilcoxon`,
`zero_method="wilcox"`) on the paired per-dataset mean test RMSEs of each of
the 36 pairs, with Holm's correction over the 36 tests, and the Nemenyi
critical difference of the average ranks (Demšar 2006) as a global view. It
reads the results that `summary.py` reads (`--repeats` is 1 by default, the
scope of the campaign; `--output` and `--root` as in `summary.py`) and uses the
datasets where every configuration has a result, here all 35. A pair whose
RMSEs are equal on every dataset is not tested and gets p = 1 (none is here);
scipy is optional, and without it only the ranks and the critical difference
are printed. The numbers below were made with
`.venv/bin/python benchmarks/regression/pairwise.py --output experiments/regression/pairwise.md`.

`default` and the three best configurations by average rank (the ratio is the
median over the datasets of the RMSE of the first divided by that of the
second; wins and losses are the datasets where the first has a lower or a
higher RMSE):

| pair (a vs b) | median RMSE ratio a / b | datasets a < b | datasets a > b | p | Holm p | significant |
|---|---:|---:|---:|---:|---:|---:|
| prs-fit vs ads-fit--fit | 1.0000 | 17 | 18 | 0.5988 | 1 | no |
| prs-fit vs sim-fit | 0.9991 | 23 | 12 | 0.09677 | 1 | no |
| prs-fit vs default | 0.9973 | 22 | 13 | 0.01013 | 0.3242 | no |
| ads-fit--fit vs sim-fit | 0.9996 | 20 | 15 | 0.8652 | 1 | no |
| ads-fit--fit vs default | 0.9995 | 20 | 15 | 0.7402 | 1 | no |
| sim-fit vs default | 0.9985 | 23 | 12 | 0.01508 | 0.4373 | no |

Nemenyi critical difference at alpha 0.05 (k = 9, N = 35, q = 3.102):
CD = 2.03. Within CD of the best (`prs-fit`, 3.89): `prs-fit`,
`ads-fit--fit`, `sim-fit`, `prs-rnd`, `sim-rnd`, `default` and `fit-fit`;
only `ads-rnd` (6.03) and `rnd-rnd` (6.17) are farther.

All 36 pairs, `a` being the configuration with the better average rank:

| pair (a vs b) | median RMSE ratio a / b | datasets a < b | datasets a > b | p | Holm p | significant |
|---|---:|---:|---:|---:|---:|---:|
| prs-fit vs ads-fit--fit | 1.0000 | 17 | 18 | 0.5988 | 1 | no |
| prs-fit vs sim-fit | 0.9991 | 23 | 12 | 0.09677 | 1 | no |
| prs-fit vs prs-rnd | 0.9997 | 22 | 13 | 0.08104 | 1 | no |
| prs-fit vs sim-rnd | 0.9985 | 21 | 14 | 0.2516 | 1 | no |
| prs-fit vs default | 0.9973 | 22 | 13 | 0.01013 | 0.3242 | no |
| prs-fit vs fit-fit | 0.9959 | 23 | 12 | 0.2726 | 1 | no |
| prs-fit vs ads-rnd | 0.9931 | 25 | 10 | 0.008678 | 0.2864 | no |
| prs-fit vs rnd-rnd | 0.9955 | 26 | 9 | 0.0009603 | 0.03457 | yes |
| ads-fit--fit vs sim-fit | 0.9996 | 20 | 15 | 0.8652 | 1 | no |
| ads-fit--fit vs prs-rnd | 0.9997 | 21 | 14 | 0.9678 | 1 | no |
| ads-fit--fit vs sim-rnd | 0.9996 | 20 | 15 | 0.8779 | 1 | no |
| ads-fit--fit vs default | 0.9995 | 20 | 15 | 0.7402 | 1 | no |
| ads-fit--fit vs fit-fit | 0.9968 | 23 | 12 | 0.4809 | 1 | no |
| ads-fit--fit vs ads-rnd | 0.9917 | 23 | 12 | 0.09022 | 1 | no |
| ads-fit--fit vs rnd-rnd | 0.9969 | 26 | 9 | 0.03271 | 0.7851 | no |
| sim-fit vs prs-rnd | 0.9998 | 18 | 17 | 0.7158 | 1 | no |
| sim-fit vs sim-rnd | 1.0000 | 18 | 16 | 0.8308 | 1 | no |
| sim-fit vs default | 0.9985 | 23 | 12 | 0.01508 | 0.4373 | no |
| sim-fit vs fit-fit | 0.9965 | 23 | 12 | 0.3423 | 1 | no |
| sim-fit vs ads-rnd | 0.9876 | 25 | 10 | 0.01582 | 0.4373 | no |
| sim-fit vs rnd-rnd | 0.9961 | 24 | 11 | 0.001428 | 0.04997 | yes |
| prs-rnd vs sim-rnd | 0.9994 | 21 | 14 | 0.1397 | 1 | no |
| prs-rnd vs default | 0.9982 | 21 | 14 | 0.02196 | 0.5711 | no |
| prs-rnd vs fit-fit | 0.9962 | 22 | 13 | 0.3855 | 1 | no |
| prs-rnd vs ads-rnd | 0.9935 | 24 | 11 | 0.02196 | 0.5711 | no |
| prs-rnd vs rnd-rnd | 0.9978 | 24 | 11 | 0.01013 | 0.3242 | no |
| sim-rnd vs default | 0.9997 | 18 | 17 | 0.2383 | 1 | no |
| sim-rnd vs fit-fit | 0.9966 | 22 | 13 | 0.4809 | 1 | no |
| sim-rnd vs ads-rnd | 0.9895 | 25 | 10 | 0.01508 | 0.4373 | no |
| sim-rnd vs rnd-rnd | 0.9965 | 24 | 11 | 0.007408 | 0.2519 | no |
| default vs fit-fit | 0.9969 | 19 | 16 | 0.8652 | 1 | no |
| default vs ads-rnd | 0.9972 | 21 | 14 | 0.318 | 1 | no |
| default vs rnd-rnd | 0.9991 | 23 | 12 | 0.01121 | 0.3364 | no |
| fit-fit vs ads-rnd | 1.0026 | 15 | 20 | 0.6563 | 1 | no |
| fit-fit vs rnd-rnd | 1.0003 | 17 | 18 | 0.9549 | 1 | no |
| ads-rnd vs rnd-rnd | 1.0000 | 17 | 18 | 0.9935 | 1 | no |

(`sim-fit` and `sim-rnd` have the same RMSE on one dataset, which the test
leaves out.) Only two pairs are significant after Holm's correction, `prs-fit`
and `sim-fit` against `rnd-rnd`, the last configuration; no configuration is
significantly better or worse than `default`.

**Recommendation: keep `default` as the regression default.** `prs-fit` has
the best average rank (3.89 against 5.17) and a lower RMSE than `default` on
22 of the 35 datasets, but the margin is small (median RMSE ratio 0.9973,
0.27 %) and not significant once the 36 tests are corrected (raw p 0.0101,
Holm p 0.324); `sim-fit` (Holm p 0.437) and `ads-fit--fit` (Holm p 1) do not
beat `default` either, and the three best configurations are statistically
tied with each other (Holm p 1 for each of their pairs). If a change were made
anyway, `prs-fit` would be the candidate: it is first by average rank and it
costs about as much as `default` (242 against 183 CPU hours in this campaign),
whereas `ads-fit--fit`, tied with it, costs about 3–4 times as much (838). The
evidence is limited to repeat 0, the 35 datasets of OpenML-CTR23 and RMSE.
Changing `default_parameters_r.json` is a separate step: it changes the
results of `EvoDAGRegressor` and re-records the regression golden files.

**The maintainer's decision.** After these tests the maintainer adopted
`prs-fit` as the regression default of EvoDAG 0.20.0:
`default_parameters_r.json` now has `selection` `"pearson"`,
`negative_selection` true, `first_selection` `"random"`,
`heuristic_functions` `"tailored"` and `random_generations` 0 (its
`time_limit` stays 3600 and its `fitness_function` `"RSE"`), and the
regression golden files were re-recorded. The pairwise test did not find
`prs-fit` significantly better than the previous default (Holm p 0.324); the
choice rests on its best average rank at a cost close to that of `default`.
In every table of this campaign `default` names the regression file as it
was when the campaign ran (tournaments on fitness, `random_generations` 1),
not the new file; since `configs.py` keeps `default` meaning "the regression
file", a later campaign would run `prs-fit` twice, under both names.

## Classification and regression

`compare.py` puts the two campaigns side by side: the classification
experiments of `benchmarks/ecj2022/` (macro-F1 on the test set) and the
regression campaign of repeat 0 above (test RMSE). It reads the stored results
of both and runs nothing.

```bash
.venv/bin/python benchmarks/regression/compare.py
.venv/bin/python benchmarks/regression/compare.py --output compare.md --repeats 1 --root DIR
```

It ranks only the systems that exist in both tasks: the EvoDAG
configurations whose name is in both `configs.py` (`shared_configs()`; in the
results below, the 8 of the campaign of repeat 0: `fit-fit`, `rnd-rnd`,
`sim-rnd`, `sim-fit`, `prs-rnd`, `prs-fit`, `ads-rnd`, `ads-fit--fit`;
regression's `default` has no classification counterpart and is left out) and the 12 scikit-learn
algorithms with a counterpart in both (`CLASSIFIER_COUNTERPARTS`, shown as
`Regressor / Classifier` when the names differ). It prints the rank analysis
first, then the two analyses below. On every dataset the systems
are ranked among themselves with the rule of the summaries (1 plus the number
of strictly better systems), and the ranks are averaged over the datasets
where all of them have a result: the 30 classification datasets and the 35
regression datasets. `--repeats N` is passed to the regression summary
(default 1), `--output` writes the Markdown to a file and `--root` is the
experiments directory.

The tasks differ in their datasets (30 UCI problems against 35 OpenML-CTR23
problems), their metrics (macro-F1 against RMSE) and their protocols
(classification uses the official split of a dataset or a stratified 70/30
split, regression the 10 folds of repeat 0 of the OpenML cross-validation), so
the ranks compare positions among the same algorithms, not scores.

### Rank analysis: classification, regression and both tasks

The first table of `compare.py` ranks the 20 common systems three times: in
classification (30 datasets), in regression (35 datasets) and over the 65
datasets of both tasks pooled. On every dataset the 20 systems are ranked by
the metric of its task (macro-F1, higher is better; RMSE, lower is better),
and the ranks are averaged; the place is 1 plus the number of systems with a
lower average rank. The pooled ranking weighs every dataset the same, so
regression (35 datasets) weighs slightly more than classification (30), and,
as everywhere in this section, the ranks compare positions, not metric
values. Its classification and regression columns are the same numbers as
the table of the next subsection.

| system | kind | classification average rank | classification place | regression average rank | regression place | both tasks average rank | both tasks place |
|---|---:|---:|---:|---:|---:|---:|---:|
| ExtraTrees | scikit-learn | 5.67 | 1 | 5.54 | 1 | 5.60 | 1 |
| RandomForest | scikit-learn | 6.30 | 3 | 5.89 | 2 | 6.08 | 2 |
| GradientBoosting | scikit-learn | 6.27 | 2 | 7.17 | 8 | 6.75 | 3 |
| prs-fit | EvoDAG | 7.30 | 5 | 6.40 | 3 | 6.82 | 4 |
| sim-rnd | EvoDAG | 7.60 | 7 | 7.11 | 7 | 7.34 | 5 |
| sim-fit | EvoDAG | 7.80 | 9 | 6.94 | 5 | 7.34 | 5 |
| prs-rnd | EvoDAG | 7.77 | 8 | 7.06 | 6 | 7.38 | 7 |
| rnd-rnd | EvoDAG | 6.43 | 4 | 8.54 | 11 | 7.57 | 8 |
| ads-fit--fit | EvoDAG | 9.43 | 12 | 6.57 | 4 | 7.89 | 9 |
| fit-fit | EvoDAG | 7.40 | 6 | 8.46 | 10 | 7.97 | 10 |
| ads-rnd | EvoDAG | 8.40 | 10 | 8.40 | 9 | 8.40 | 11 |
| MLP | scikit-learn | 9.33 | 11 | 12.86 | 13 | 11.23 | 12 |
| KNeighbors | scikit-learn | 11.90 | 14 | 11.29 | 12 | 11.57 | 13 |
| DecisionTree | scikit-learn | 9.97 | 13 | 13.29 | 14 | 11.75 | 14 |
| LinearRegression / LogisticRegression | scikit-learn | 12.10 | 16 | 14.43 | 16 | 13.35 | 15 |
| SVR / SVC | scikit-learn | 14.23 | 18 | 13.80 | 15 | 14.00 | 16 |
| AdaBoost | scikit-learn | 13.93 | 17 | 15.49 | 17 | 14.77 | 17 |
| LinearSVR / LinearSVC | scikit-learn | 12.00 | 15 | 17.17 | 19 | 14.78 | 18 |
| SGD | scikit-learn | 16.60 | 19 | 15.57 | 18 | 16.05 | 19 |
| PassiveAggressive | scikit-learn | 17.43 | 20 | 18.00 | 20 | 17.74 | 20 |

- Classification: 30 datasets, Friedman test p-value 1.07e-31.
- Regression: 35 datasets, Friedman test p-value 2.23e-58.
- Both tasks: 65 datasets, Friedman test p-value 1.44e-92.

Best EvoDAG configuration: classification `rnd-rnd` (place 4); regression `prs-fit` (place 3); both tasks `prs-fit` (place 4).

In the pooled ranking the three tree ensembles take the first three places
(ExtraTrees 5.60, RandomForest 6.08, GradientBoosting 6.75) and the eight
EvoDAG configurations take places 4 to 11, from `prs-fit` (6.82) to `ads-rnd`
(8.40), all of them ahead of the other nine scikit-learn algorithms (MLP,
twelfth, has 11.23). The gap between GradientBoosting and `prs-fit` is 0.07
of a rank, and the Friedman test, although it rejects equal ranks (p = 1.44e-92
over the 65 datasets), says nothing about any pair, so places that differ by
a fraction of a rank should not be read as real differences. `prs-fit` is
the best EvoDAG configuration of the pooled ranking and of regression;
`rnd-rnd` is the best in classification. The systems that move most between
the classification and the regression rankings are `rnd-rnd` (place 4 to 11),
GradientBoosting (2 to 8), LinearSVR / LinearSVC (15 to 19) and `fit-fit`
(6 to 10), which rank worse in regression, and `ads-fit--fit` (12 to 4),
`sim-fit` (9 to 5) and SVR / SVC (18 to 15), which rank better; the first and
the last places (ExtraTrees and PassiveAggressive) are the same in the three
rankings. These statements describe the stored results only; the reasons for
the moves were not measured.

### EvoDAG against the same competitors

Average ranks among the 20 shared systems; the difference is regression minus
classification (a negative difference is a better place in regression).

| system | kind | classification average rank | regression average rank | difference |
|---|---:|---:|---:|---:|
| ExtraTrees | scikit-learn | 5.67 | 5.54 | -0.12 |
| RandomForest | scikit-learn | 6.30 | 5.89 | -0.41 |
| GradientBoosting | scikit-learn | 6.27 | 7.17 | +0.90 |
| prs-fit | EvoDAG | 7.30 | 6.40 | -0.90 |
| sim-rnd | EvoDAG | 7.60 | 7.11 | -0.49 |
| sim-fit | EvoDAG | 7.80 | 6.94 | -0.86 |
| prs-rnd | EvoDAG | 7.77 | 7.06 | -0.71 |
| rnd-rnd | EvoDAG | 6.43 | 8.54 | +2.11 |
| fit-fit | EvoDAG | 7.40 | 8.46 | +1.06 |
| ads-fit--fit | EvoDAG | 9.43 | 6.57 | -2.86 |
| ads-rnd | EvoDAG | 8.40 | 8.40 | +0.00 |
| MLP | scikit-learn | 9.33 | 12.86 | +3.52 |
| KNeighbors | scikit-learn | 11.90 | 11.29 | -0.61 |
| DecisionTree | scikit-learn | 9.97 | 13.29 | +3.32 |
| LinearRegression / LogisticRegression | scikit-learn | 12.10 | 14.43 | +2.33 |
| SVR / SVC | scikit-learn | 14.23 | 13.80 | -0.43 |
| LinearSVR / LinearSVC | scikit-learn | 12.00 | 17.17 | +5.17 |
| AdaBoost | scikit-learn | 13.93 | 15.49 | +1.55 |
| SGD | scikit-learn | 16.60 | 15.57 | -1.03 |
| PassiveAggressive | scikit-learn | 17.43 | 18.00 | +0.57 |

Friedman test p-value: classification 1.07e-31; regression 2.23e-58.

The best EvoDAG configuration of each task and the common algorithms with a
better average rank:

| task | best EvoDAG configuration | average rank | place | common algorithms above it |
|---|---:|---:|---:|---:|
| classification | rnd-rnd | 6.43 | 4 of 20 | 3 (ExtraTrees, GradientBoosting, RandomForest) |
| regression | prs-fit | 6.40 | 3 of 20 | 2 (ExtraTrees, RandomForest) |

### The shared configurations

The 8 shared configurations ranked among themselves.

| configuration | classification average rank | regression average rank |
|---|---:|---:|
| fit-fit | 3.73 | 5.31 |
| rnd-rnd | 2.93 | 5.51 |
| sim-rnd | 3.80 | 4.26 |
| sim-fit | 3.97 | 4.11 |
| prs-rnd | 4.23 | 4.14 |
| prs-fit | 3.60 | 3.51 |
| ads-rnd | 4.40 | 5.43 |
| ads-fit--fit | 5.27 | 3.69 |

Friedman test p-value: classification 0.0173; regression 0.000446.

Agreement of the two orderings of the average ranks: Spearman's rho -0.238, Kendall's tau-b -0.214 (p-values: Spearman 0.57, Kendall 0.548).

### Analysis

Against the same twelve competitors, EvoDAG is in a similar place in both
tasks. Its best configuration is fourth of 20 in classification (`rnd-rnd`,
6.43) and third of 20 in regression (`prs-fit`, 6.40), and in both tasks the
eight configurations occupy a block in the upper half of the table, between
6.43 and 9.43 in classification and between 6.40 and 8.54 in regression. The
tree ensembles lead in both tasks: ExtraTrees and RandomForest are above every
EvoDAG configuration in classification and in regression. GradientBoosting is
the competitor that changes side: in classification it is above all eight
configurations, although only 0.16 ranks ahead of `rnd-rnd`, and in
regression (7.17) it falls behind five of them (`prs-fit`, `ads-fit--fit`,
`sim-fit`, `prs-rnd`, `sim-rnd`).

The remaining scikit-learn algorithms lose more ground than most EvoDAG
configurations in regression. MLP, DecisionTree, LinearRegression /
LogisticRegression and LinearSVR / LinearSVC rank between 2.3 and 5.2 places
worse in regression than in classification; among the EvoDAG configurations
the largest moves are `ads-fit--fit`, 2.86 places better, and `rnd-rnd`, 2.11
places worse. In classification MLP (9.33) is ahead of `ads-fit--fit` (9.43);
in regression every EvoDAG configuration is ahead of every scikit-learn
algorithm except the three ensembles. The Friedman tests reject equal ranks
among the 20 systems in both tasks (p = 1.07e-31 and 2.23e-58), but no
pairwise test was run, so differences of a fraction of a rank, such as
GradientBoosting against `rnd-rnd` in classification, should not be read as
real differences.

The configurations do not keep their order. Ranked among themselves, the
Friedman test finds differences in both tasks (p = 0.0173 in classification
and 0.000446 in regression), but the two orderings are unrelated or slightly
reversed: Spearman's rho is -0.238 and Kendall's tau-b -0.214, with p-values
of 0.57 and 0.55, so there is no evidence that the order in one task predicts
the order in the other. Two configurations keep their place: `prs-fit` is
second in classification and first in regression, and `ads-rnd` is seventh in
both. The others move: `rnd-rnd` and `fit-fit`, first and third in
classification, are eighth and sixth in regression, while `ads-fit--fit` and
`sim-fit` move up from eighth and fifth to second and third. The spread of the
average ranks among the eight configurations is small in both tasks (2.34
ranks in classification and 2.00 in regression), so these places rest on
modest differences, and the regression results cover only repeat 0. The
reasons for the change of order were not measured.

The Performance page of the user site leaves `default` out, as the
classification experiments do since `default` was removed from them: its
tables have the 8 configurations and the 17 regressors. The ranks and the
Friedman p-values without `default` were made with the stored results and
the scripts as they are, removing `default` from `CONFIGS` in memory:
`summary.main(["--repeats", "1", "--output", ...])` and
`pairwise.main(["--output", ...])` after
`summary.configs.CONFIGS.pop("default")`, run from this directory. The
comparison of the two tasks already leaves it out.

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
RSE, in a second campaign of repeat 0 (commit `32058f3`); the comparison with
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
unit; each `result.json` records it. Their results are pending: the tables of
this file, `compare.py` above and the Performance page still have the first 9
configurations, and are redone when the jobs finish. `compare.py` takes the
shared configurations by name, so it will rank the 20 shared configurations
once their results exist. The Nemenyi table of `pairwise.py` (Demšar 2006)
stops at 10 systems, so with the 21 configurations it reports the critical
difference as not computed.
