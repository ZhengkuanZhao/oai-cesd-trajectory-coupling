# Reproducibility checklist (analysis repository)

## Environment
- [ ] Python >= 3.10 with `requirements.txt` installed (numpy, pandas, scipy, scikit-learn).
- [ ] Optional: `semopy` (sem/), `statsmodels` (TVC regressions), R >= 4.2 + `lavaan` (WLSMV).
- [ ] Fixed seed `SEED = 20260618` (src/config.py) for GMM and bootstrap.

## Data
- [ ] OAI-derived CSVs placed in `data/` (see data/README.md); restricted data obtained via OAI/NIH.
- [ ] CES-D scored 0–3 (raw 1–4 minus 1); positive items reverse-scored; worst-knee WOMAC = max(L,R).

## Analyses (Python; `python run_analysis.py`)
- [ ] data_prep.py loads/inspects the long table.
- [ ] run_analyses.py: growth slopes, GMM enumeration, cross-sectional coupling, observed-score cross-lagged.
- [ ] analysis_robustness.py: robustness statistics (descriptive CSV outputs; see README mapping) (class quality, membership, attrition/IPW,

## Confirmatory steps (separate)
- [ ] sem/run_formal_sem_upgrade.py — latent RI-CLPM + ML CFA invariance (semopy); edit input path.
- [ ] wlsmv_tvc/build_tvc_lavaan_inputs.py + run_lavaan_wlsmv_invariance.R — ordinal WLSMV + TVC; edit paths; needs OAI ASCII.

## Expected reproduction
- [ ] Growth slopes, cross-sectional r and observed-score cross-lagged reproduce closely; complete-9-wave n = 2,012.
- [ ] Latent RI-CLPM reproduces observed-score within-person estimates; substantial between-person random-intercept r.
- [ ] Ordinal WLSMV supports metric/scalar invariance for all four dimensions; somatic within-person coupling persists after TVC adjustment.

## Honesty / scope
- [ ] Analysis-only repo (no figure/table/manuscript generation by design).
- [ ] Observational, single cohort; no external validation (stub only); no imaging/radiomic features.
- [ ] Restricted OAI data not committed; only code is shared under MIT.
