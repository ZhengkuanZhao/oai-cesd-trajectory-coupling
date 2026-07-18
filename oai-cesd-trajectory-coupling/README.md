# Analysis methods

This repository contains data-processing and statistical-analysis source code.

## Runtime

- Python 3.11 or later
- R 4.3 or later
- R package `lavaan`

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
Rscript -e 'install.packages("lavaan", repos="https://cloud.r-project.org")'
```

## Execution

All input and output paths are supplied at runtime.

```bash
python src/rebuild_long_from_oai.py --oai-root /local/oai --output work/long.csv

python src/prepare_sem_inputs.py \
  --long work/long.csv \
  --baseline /local/baseline_kl.csv \
  --outdir work/sem

Rscript R/run_invariance.R work/sem results/invariance
Rscript R/run_riclpm.R work/sem results/riclpm

python src/summarize_primary.py \
  --key-paths results/riclpm/key_paths.csv \
  --output results/riclpm/crosslags_fdr.csv

python src/run_observed_sensitivity.py \
  --data work/long.csv \
  --baseline /local/baseline_kl.csv \
  --kl2-only \
  --outdir results/observed

python src/run_tvc_sensitivity.py \
  --long work/long.csv \
  --oai-root /local/oai \
  --eligible-ids work/sem/riclpm_kl2.csv \
  --outdir results/time_varying

python src/summarize_descriptive.py \
  --long work/long.csv \
  --baseline /local/baseline_kl.csv \
  --outdir results/descriptive

python -m pytest -q
```

The baseline input must contain `ID` or `id`, `V00XRKLR`, and `V00XRKLL`. Generated files are ignored by version control.
