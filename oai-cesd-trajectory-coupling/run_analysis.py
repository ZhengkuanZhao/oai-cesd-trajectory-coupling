#!/usr/bin/env python3
"""
run_analysis.py — orchestrate the statistical analysis for the OAI depressive-symptom
trajectory study (ANALYSIS ONLY; no figure/table/document generation).

Runs (Python): data preparation, core trajectory/coupling analyses, and the extended
robustness analyses. The formal SEM (semopy) and ordinal-WLSMV + time-varying-confounding
(lavaan/R) steps are documented separately below and are run from sem/ and wlsmv_tvc/.
Outputs are written to results/.
"""
from __future__ import annotations
import subprocess, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"


def step(script, args=None):
    print(f"\n=== {script} {' '.join(args or [])} ===")
    subprocess.run([sys.executable, str(SRC / script)] + (args or []), check=True)


if __name__ == "__main__":
    # 1. Prepare / inspect the long dataset (place OAI-derived data in data/ first)
    step("data_prep.py")
    # 2. Core analyses: growth slopes, GMM trajectory classes, cross-sectional, cross-lagged
    step("run_analyses.py", ["--quick"])
    # 3. Extended robustness: class quality, membership, attrition/IPW, contemporaneous vs
    #    lagged, path asymmetry, pain/function, KL modification, clinical units + FDR
    step("analysis_robustness.py")

    print("""
Python analysis complete. Results are in results/.

Two confirmatory analyses are provided as separate, self-contained steps because they
require additional toolchains and (for the WLSMV/confounding step) the restricted OAI
ASCII source files. Edit the absolute paths at the top of each script before running:

  Formal latent RI-CLPM + continuous-ML CFA invariance (Python + semopy):
      pip install semopy
      python sem/run_formal_sem_upgrade.py

  Ordinal WLSMV invariance (R + lavaan) and time-varying-confounding-adjusted models:
      python wlsmv_tvc/build_tvc_lavaan_inputs.py      # builds lavaan inputs + TVC models (needs OAI ASCII)
      Rscript wlsmv_tvc/run_lavaan_wlsmv_invariance.R  # fits ordinal WLSMV invariance
""")
