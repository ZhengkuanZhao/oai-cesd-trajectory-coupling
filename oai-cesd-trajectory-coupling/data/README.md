# data/ — restricted OAI-derived inputs (NOT included)

This repository contains **analysis code only**. The Osteoarthritis Initiative (OAI) data
are restricted and are **not committed** here (see `.gitignore`).

## How to obtain the data
Qualified researchers can request OAI data through the official OAI/NIH route:
https://nda.nih.gov/oai/

## Files expected in this folder
Place the following derived files here to reproduce the analyses:
- `longitudinal_cesd_womac.csv` — person-wave long table (item-level CES-D on 0–3 scale,
  four reconstructed domains, CES-D total, worst-knee WOMAC, demographics).
- `baseline_covariates.csv` — baseline KL (V00XRKLR/L), sex, age, BMI, cohort, visit types.
- `participant_wave_counts.csv` — complete-CES-D wave count per participant.
- `individual_growth_slopes.csv` — per-participant baseline level + linear/quadratic slopes.
- `trajectory_class_assignments.csv` — GMM class + posterior probability per complete-9-wave participant.

The long table can also be rebuilt from the raw OAI AllClinical ASCII files by placing them at
`data/raw/AllClinical_ASCII/` (see `src/data_prep.py`).
