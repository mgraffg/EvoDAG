# PowMul compared with the defaults

`PowMul` (`EvoDAG.node.PowMul`) is an opt-in function that computes the power product
w·sign(∏xᵢ)·∏|xᵢ|^αᵢ, with one exponent per argument. The exponents are fitted by one Gauss-Newton step
that starts from αᵢ = 1, which is the product `Mul` computes; the step is kept only if it lowers the training error.
The parameter key `PowMul` switches it on. This report compares each task's default with the same
configuration where `Mul` is replaced by `PowMul` of the same arity (20). These configurations are in
`POWMUL_CONFIGS` of `benchmarks/ecj2022/configs.py` and `benchmarks/regression/configs.py`:

- classification: `rnd-rnd` (the configuration of `default_parameters.json`) against `rnd-rnd-pow`, on the 30
  datasets of `benchmarks/ecj2022/`, one train/test split each, macro-F1 on the test set;
- regression: `prs-fit` (the configuration of `default_parameters_r.json`) against `prs-fit-pow`, on the 35
  datasets of OpenML-CTR23 (`benchmarks/regression/`), the ten folds of repeat 0, test RMSE and R² averaged per dataset.

Every unit is an ensemble of 30 members. The PowMul results were produced on the Slurm cluster from commit
`033b7b9` with a clean tree. The default results are the stored ones (`393fa44` in classification, `32058f3` in
regression). They were reused after rerunning a sample with the current code: the two classification
datasets and the three regression units with the shortest training (banknote, iris; Moneyball r0-f0, r0-f7,
r0-f8) reproduced the stored macro-F1, RMSE and R² exactly. All 30 classification and 350 regression PowMul
units finished on the first submission, with no failures. They took 19.3 CPU hours in classification
(14.0 for the default) and 229.5 in regression (242.2 for the default).

**Reading.** Neither task shows a significant difference.
- **Classification:** PowMul wins on 13 datasets, ties on 6 and loses on 11. The mean macro-F1 difference is -0.0037 and the median 0, with a Wilcoxon p of 0.568.
  Training takes 1.30 times as long (median ratio).
- **Regression:** PowMul has the lower RMSE on 20 of 35 datasets. The median RMSE difference is slightly negative, with p = 0.451.
  The mean RMSE difference is dominated by the datasets whose target has a large scale, so it says little.
  R² gives the same 20 wins, with p = 0.219. The training time is about the same (median ratio 0.96).

With these 30 and 35 datasets, replacing `Mul` by `PowMul` changes individual datasets in both directions
(for example, macro-F1 goes up on IndianLiverPatient and down on car; RMSE gets better on airfoil_self_noise
and worse on video_transcoding) but
not the overall performance.

The rest of this file is the output of
`.venv/bin/python benchmarks/powmul/report.py --output <file>` on the stored results.

# PowMul against the defaults

Date: 2026-12-30.

The PowMul configurations are the defaults with `Mul` replaced by `PowMul` of the same arity (20). Datasets used: 30 in classification and 35 in regression.

Commits of the results:

- `rnd-rnd`: `393fa4431d5819dd48b3f6d47c00214f2c3b86b3`
- `rnd-rnd-pow`: `033b7b9f21b1ffdcf2447afd768790308ff04712`
- `prs-fit`: `32058f33aae9d338cdd77bb9f672bfaa2e928aa3`
- `prs-fit-pow`: `033b7b9f21b1ffdcf2447afd768790308ff04712`

## Classification: `rnd-rnd-pow` against `rnd-rnd`

Datasets used: 30 of 30; one train/test split each, an ensemble of 30 members.

### Macro-F1 (higher is better)

| dataset | `rnd-rnd` | `rnd-rnd-pow` | difference |
|:---|---:|---:|---:|
| ad | 0.9375 | 0.9375 | +0.0000 |
| adult | 0.7915 | 0.7902 | -0.0014 |
| agaricus-lepiota | 0.6978 | 0.6996 | +0.0018 |
| aps-failure | 0.8431 | 0.8444 | +0.0013 |
| banknote | 1.0000 | 1.0000 | +0.0000 |
| bank | 0.7533 | 0.7539 | +0.0006 |
| biodeg | 0.8666 | 0.8784 | +0.0117 |
| car | 0.8047 | 0.7497 | -0.0550 |
| census-income | 0.7678 | 0.7684 | +0.0006 |
| cmc | 0.5231 | 0.5129 | -0.0102 |
| dota2 | 0.5946 | 0.5933 | -0.0012 |
| drug-consumption | 0.1756 | 0.2076 | +0.0320 |
| fertility | 0.4643 | 0.4643 | +0.0000 |
| IndianLiverPatient | 0.6253 | 0.6653 | +0.0400 |
| iris | 0.9333 | 0.9333 | +0.0000 |
| krkopt | 0.2667 | 0.2668 | +0.0001 |
| letter-recognition | 0.6410 | 0.6419 | +0.0009 |
| magic04 | 0.8427 | 0.8438 | +0.0011 |
| ml-prove | 1.0000 | 1.0000 | +0.0000 |
| musk1 | 0.8930 | 0.8938 | +0.0008 |
| musk2 | 0.9487 | 0.9439 | -0.0048 |
| optdigits | 0.9535 | 0.9534 | -0.0001 |
| page-blocks | 0.7756 | 0.7511 | -0.0245 |
| parkinsons | 0.7196 | 0.6848 | -0.0348 |
| pendigits | 0.9373 | 0.9386 | +0.0013 |
| segmentation | 0.9033 | 0.9058 | +0.0025 |
| sensorless | 0.9520 | 0.9487 | -0.0032 |
| tae | 0.4973 | 0.4529 | -0.0444 |
| wine | 0.9827 | 0.9827 | +0.0000 |
| yeast | 0.3957 | 0.3696 | -0.0262 |

PowMul wins 13, ties 6 and loses 11 of 30 datasets; the difference (PowMul minus default) has mean -0.0037 and median +0.0000; Wilcoxon signed-rank test (two-sided): p = 0.568.

### Training time

Median over the datasets of the training seconds of `rnd-rnd-pow` divided by those of `rnd-rnd`: 1.303. Total CPU hours: `rnd-rnd` 14.01, `rnd-rnd-pow` 19.35.

## Regression: `prs-fit-pow` against `prs-fit`

Datasets used: 35 of 35; each value is the mean over the folds of repeat 0, an ensemble of 30 members per fold.

### RMSE (lower is better)

| dataset | `prs-fit` | `prs-fit-pow` | difference |
|:---|---:|---:|---:|
| abalone | 2.105 | 2.092 | -0.0133 |
| airfoil_self_noise | 3.408 | 3.16 | -0.2476 |
| auction_verification | 2852 | 2790 | -62.05 |
| concrete_compressive_strength | 5.722 | 5.745 | +0.02324 |
| physiochemical_protein | 4.68 | 4.815 | +0.1349 |
| superconductivity | 13.45 | 13.45 | -0.002588 |
| geographical_origin_of_music | 16.64 | 16.63 | -0.01862 |
| solar_flare | 0.7722 | 0.7714 | -0.0008651 |
| naval_propulsion_plant | 1.971e-05 | 2.132e-05 | +1.611e-06 |
| white_wine | 0.7081 | 0.7095 | +0.001398 |
| red_wine | 0.6414 | 0.6438 | +0.002346 |
| grid_stability | 0.01078 | 0.01061 | -0.0001672 |
| video_transcoding | 4.134 | 4.752 | +0.6175 |
| wave_energy | 8.566e+04 | 8.603e+04 | +370.8 |
| sarcos | 4.119 | 4.073 | -0.0461 |
| california_housing | 6.005e+04 | 5.992e+04 | -137.1 |
| cpu_activity | 2.395 | 2.401 | +0.006547 |
| diamonds | 919.2 | 853.1 | -66.11 |
| kin8nm | 0.1613 | 0.1629 | +0.001608 |
| pumadyn32nh | 0.02301 | 0.02299 | -1.056e-05 |
| miami_housing | 1.196e+05 | 1.195e+05 | -155.1 |
| cps88wages | 380.3 | 380.2 | -0.1352 |
| socmob | 24 | 23.39 | -0.6114 |
| kings_county | 1.645e+05 | 1.651e+05 | +556.1 |
| brazilian_houses | 3037 | 3042 | +4.744 |
| fps_benchmark | 36.83 | 35.54 | -1.293 |
| health_insurance | 14.47 | 14.47 | -0.005114 |
| fifa | 9134 | 9120 | -14.16 |
| Moneyball | 21.06 | 21.07 | +0.01278 |
| energy_efficiency | 0.4671 | 0.4881 | +0.02097 |
| forest_fires | 46.27 | 46.22 | -0.04616 |
| student_performance_por | 2.729 | 2.734 | +0.005582 |
| QSAR_fish_toxicity | 0.9288 | 0.9266 | -0.002214 |
| cars | 2079 | 2107 | +28.33 |
| space_ga | 0.1121 | 0.1111 | -0.0009992 |

PowMul wins 20, ties 0 and loses 15 of 35 datasets; the difference (PowMul minus default) has mean +14.97 and median -0.0008651; Wilcoxon signed-rank test (two-sided): p = 0.451.

### R² (higher is better)

| dataset | `prs-fit` | `prs-fit-pow` | difference |
|:---|---:|---:|---:|
| abalone | 0.5720 | 0.5774 | +0.0054 |
| airfoil_self_noise | 0.7525 | 0.7866 | +0.0341 |
| auction_verification | 0.9229 | 0.9261 | +0.0032 |
| concrete_compressive_strength | 0.8801 | 0.8790 | -0.0011 |
| physiochemical_protein | 0.4147 | 0.3754 | -0.0394 |
| superconductivity | 0.8454 | 0.8454 | +0.0001 |
| geographical_origin_of_music | 0.1769 | 0.1789 | +0.0020 |
| solar_flare | 0.1165 | 0.1190 | +0.0025 |
| naval_propulsion_plant | 1.0000 | 1.0000 | -0.0000 |
| white_wine | 0.3575 | 0.3550 | -0.0025 |
| red_wine | 0.3644 | 0.3594 | -0.0049 |
| grid_stability | 0.9144 | 0.9170 | +0.0026 |
| video_transcoding | 0.9336 | 0.9123 | -0.0214 |
| wave_energy | 0.4164 | 0.4114 | -0.0051 |
| sarcos | 0.9594 | 0.9603 | +0.0009 |
| california_housing | 0.7284 | 0.7297 | +0.0013 |
| cpu_activity | 0.9825 | 0.9824 | -0.0001 |
| diamonds | 0.9440 | 0.9540 | +0.0100 |
| kin8nm | 0.6249 | 0.6176 | -0.0073 |
| pumadyn32nh | 0.5891 | 0.5900 | +0.0009 |
| miami_housing | 0.8555 | 0.8558 | +0.0004 |
| cps88wages | 0.2945 | 0.2951 | +0.0005 |
| socmob | 0.5092 | 0.5329 | +0.0237 |
| kings_county | 0.7945 | 0.7933 | -0.0012 |
| brazilian_houses | 0.7546 | 0.7545 | -0.0001 |
| fps_benchmark | 0.5444 | 0.5757 | +0.0313 |
| health_insurance | 0.4012 | 0.4016 | +0.0004 |
| fifa | 0.7761 | 0.7767 | +0.0006 |
| Moneyball | 0.9466 | 0.9465 | -0.0001 |
| energy_efficiency | 0.9978 | 0.9976 | -0.0002 |
| forest_fires | -0.0567 | -0.0467 | +0.0100 |
| student_performance_por | 0.2481 | 0.2473 | -0.0007 |
| QSAR_fish_toxicity | 0.5834 | 0.5855 | +0.0021 |
| cars | 0.9495 | 0.9483 | -0.0012 |
| space_ga | 0.6777 | 0.6835 | +0.0058 |

PowMul wins 20, ties 0 and loses 15 of 35 datasets; the difference (PowMul minus default) has mean +0.0015 and median +0.0004; Wilcoxon signed-rank test (two-sided): p = 0.219.

### Training time

Median over the datasets of the training seconds of `prs-fit-pow` divided by those of `prs-fit`: 0.959. Total CPU hours: `prs-fit` 242.23, `prs-fit-pow` 229.49.
