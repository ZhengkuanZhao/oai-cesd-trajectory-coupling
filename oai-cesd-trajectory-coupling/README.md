
Reproducible **statistical-analysis** code for the study of depressive-symptom domain
trajectories and their within- versus between-person coupling with knee-symptom burden in the
Osteoarthritis Initiative (OAI).

> **Scope:** this repository contains **analysis code only**. Code that formats figures, tables
> and the manuscript/supplement documents is intentionally **not** included. The repository
> reproduces the statistical results; figures and tables are produced separately for submission.

## What the code does

- Reconstructs item-level CES-D domains (somatic, depressed affect, loss of positive affect,
  interpersonal) on the standard 0–3 scale and worst-knee WOMAC burden from the OAI long table.
- Estimates growth-curve slopes, data-driven Gaussian-mixture trajectory classes for CES-D total,
  repeated cross-sectional WOMAC–CES-D coupling, and observed-score random-intercept cross-lagged
  panel models (person-mean-centred annual deviations).
- Runs extended robustness analyses: trajectory-class enumeration quality (entropy/APPA/OCC),
  multinomial class-membership regression, informative-attrition analysis with inverse-probability
  weighting, contemporaneous-versus-lagged within-person coupling, cross-lagged path asymmetry,
  WOMAC pain-versus-function decomposition, effect modification by radiographic status, and
  clinical-unit effect sizes with Benjamini–Hochberg FDR.
- Provides two confirmatory steps as self-contained scripts: a formal latent RI-CLPM and
  continuous-ML CFA invariance in `semopy` (`sem/`), and ordinal WLSMV measurement invariance in
  lavaan/R plus time-varying-confounder-adjusted within-person models (`wlsmv_tvc/`).

## Repository layout

```
.
├── run_analysis.py              # orchestrator (Python analysis steps)
├── requirements.txt
├── REPRODUCIBILITY_CHECKLIST.md
├── LICENSE                      # MIT (code only; OAI data excluded)
├── .gitignore                   # excludes restricted data and outputs
├── src/
│   ├── config.py                # paths, CES-D item maps, visits, constants, seed
│   ├── data_prep.py             # item recovery + 0–3 scoring + domain reconstruction
│   ├── run_analyses.py          # growth slopes, GMM classes, cross-sectional, cross-lagged
│   ├── analysis_robustness.py   # extended robustness analyses (descriptive CSV outputs; see mapping)
│   └── external_validation.py   # template stub (no external cohort bundled)
├── sem/
│   ├── run_formal_sem_upgrade.py        # latent RI-CLPM + ML CFA invariance (semopy)
│   ├── models/*.sem                     # generated SEM model specs
│   └── templates/*.py                   # RI-CLPM / invariance templates
├── wlsmv_tvc/
│   ├── build_tvc_lavaan_inputs.py       # builds lavaan inputs + time-varying confounders (OAI ASCII)
│   ├── run_lavaan_wlsmv_invariance.R    # ordinal WLSMV invariance (lavaan)
│   └── models/*.lav                     # generated lavaan model specs
└── data/                        # place restricted OAI-derived inputs here (not committed)
```

## Output-to-supplement mapping

Robustness CSVs are written to `results/supplementary/` with descriptive names. They correspond
to the numbered tables/figures in the manuscript supplement as follows:

| Output file | Supplement item |
|---|---|
| `class_enumeration_quality.csv` | Table S3A |
| `class_posterior_quality.csv` | Table S3B |
| `class_membership_multinomial.csv` | Table S5 |
| `attrition_baseline.csv` / `completion_logistic.csv` / `ipw_growth_slopes.csv` | Table S6A–C |
| `contemporaneous.csv` / `path_asymmetry.csv` / `pain_vs_function.csv` / `kl_effect_modification.csv` | Table S7A–D |
| `clinical_units_fdr.csv` / `fdr_all_paths.csv` | Table S8A–B |
| RI-CLPM + TVC outputs (`sem/`, `wlsmv_tvc/`) | Table S4, Figure S3 |
| Ordinal WLSMV + continuous invariance (`wlsmv_tvc/`, `sem/`) | Table S2 |
| Trajectory clusters, ≥4-wave sample (figure) | Figure S2 |

Core-analysis CSVs (growth slopes, GMM enumeration, cross-sectional correlations, observed-score
cross-lagged coefficients = main-text Table 4) are written to `results/`.

## Requirements

- Python ≥ 3.10 (`pip install -r requirements.txt`: numpy, pandas, scipy, scikit-learn)
- Optional: `semopy` (for `sem/`), `statsmodels` (for the TVC regressions), and R ≥ 4.2 with
  `lavaan` (for `wlsmv_tvc/run_lavaan_wlsmv_invariance.R`)

## Data

The OAI data are **restricted and not included**. Obtain them via the official OAI/NIH route
(https://nda.nih.gov/oai/) and place the derived files in `data/` (see `data/README.md`). The
long table can also be rebuilt from the raw AllClinical ASCII files.

## Reproduce

```bash
pip install -r requirements.txt
# put OAI-derived CSVs in data/ (see data/README.md)
python run_analysis.py            # data prep + core analyses + robustness -> results/

# confirmatory steps (edit absolute paths inside each script first):
pip install semopy && python sem/run_formal_sem_upgrade.py
python wlsmv_tvc/build_tvc_lavaan_inputs.py      # needs OAI ASCII source
Rscript wlsmv_tvc/run_lavaan_wlsmv_invariance.R
```

Outputs are written to `results/`. The core analyses reproduce the published numbers closely
(growth slopes, cross-sectional correlations and observed-score cross-lagged coefficients);
the GMM is stochastic and reproduces class structure up to label switching (complete-nine-wave
n = 2,012).

## Notes on honesty / interpretation

This is an explanatory, observational, single-cohort analysis on tabular data (no imaging
features, no external-validation cohort; `src/external_validation.py` is a labelled stub). The
within-person cross-lagged coupling from knee burden to subsequent depressive symptoms is small;
the knee–depression association is carried mainly by stable between-person differences. Within-
person temporal ordering does not establish causality.

## Citation

If you use this code, please cite the associated article (citation to be added on acceptance).
