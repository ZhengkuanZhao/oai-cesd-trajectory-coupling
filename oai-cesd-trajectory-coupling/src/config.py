#!/usr/bin/env python3
"""config.py — configuration for the OAI depressive-symptom trajectory ANALYSIS repo.

This repository contains analysis code only (no figure/table/document generation).
It expects the restricted OAI-derived dataset to be placed under data/ locally
(see data/README.md); the data are not distributed with the code.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]        # repository root (code/)
DATA = ROOT / "data"                               # user-supplied OAI-derived data
RESULTS = ROOT / "results"                         # analysis outputs (created on run)
RESULTS.mkdir(exist_ok=True)

# Shipped/derived longitudinal dataset (person-wave long format). Place locally.
LONG_DATASET = DATA / "longitudinal_cesd_womac.csv"

# OPTIONAL raw input (restricted OAI). If present, data_prep can rebuild the long table.
RAW_ASCII_DIR = DATA / "raw" / "AllClinical_ASCII"

# back-compat alias used by some modules
PKG = ROOT

VISITS = {"V00": 0, "V01": 12, "V03": 24, "V05": 36, "V06": 48,
          "V07": 60, "V08": 72, "V09": 84, "V10": 96}

DOMAIN_ITEM_NUMBERS = {
    "positive_loss": [4, 8, 12, 16],
    "somatic":       [2, 5, 7, 11, 13, 20],
    "interpersonal": [15, 19],
    "depressed":     [1, 3, 6, 9, 10, 14, 17, 18],
}
DOMAINS = ["somatic", "depressed", "positive_loss", "interpersonal"]
DOMAIN_DISPLAY = {"somatic": "Somatic symptoms", "depressed": "Depressed affect",
                  "positive_loss": "Loss of positive affect",
                  "interpersonal": "Interpersonal problems"}

WOMAC_WORST_TOTAL = "womac_total_worst"

SEED = 20260618
GMM_MAX_CLASSES = 5
MIN_CLASS_FRACTION = 0.05
MIN_WAVES_FOR_SLOPE = 4
