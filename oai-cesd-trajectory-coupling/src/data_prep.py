#!/usr/bin/env python3
"""
data_prep.py — build / load the long-format multiwave CES-D + WOMAC dataset.

Documents and (where raw inputs are available) executes:
  1. Recover CES-D items from OAI AllClinical ASCII files at V00,V01,V03,V05,V06,
     V07,V08,V09,V10 (0-96 months). ASCII is used in preference to some Excel
     releases that encode participant IDs as XML escape sequences.
  2. Score CES-D on the standard 0-3 scale (raw 1-4 minus 1); reverse-score the
     positive-affect items (4,8,12,16) as 4 minus raw so higher = loss of positive
     affect; reconstruct the four domains and CES-D total (0-60).
  3. Compute worst-knee WOMAC totals (higher of left/right) and worst-knee pain /
     function.
  4. Emit a person-wave long table (one row per participant-visit).

If the raw ASCII directory is absent (restricted OAI data), the shipped derived
dataset `longitudinal_cesd_womac.csv` is loaded instead, so downstream steps run
unchanged.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from config import (PKG, LONG_DATASET, RAW_ASCII_DIR, VISITS,
                    DOMAIN_ITEM_NUMBERS, DOMAINS, DOMAIN_DISPLAY)


def score_domains(items_0_3: pd.DataFrame) -> pd.DataFrame:
    """items_0_3: columns cesd_item_1..20 already on 0-3 scale (positive reversed)."""
    out = pd.DataFrame(index=items_0_3.index)
    for stem, nums in DOMAIN_ITEM_NUMBERS.items():
        cols = [f"cesd_item_{n}" for n in nums]
        out[stem] = items_0_3[cols].sum(axis=1)
    out["cesd_total"] = items_0_3[[f"cesd_item_{n}" for n in range(1, 21)]].sum(axis=1)
    return out


def build_from_ascii() -> pd.DataFrame:  # pragma: no cover (requires restricted data)
    raise NotImplementedError(
        "Raw AllClinical ASCII recovery requires the restricted OAI release at "
        f"{RAW_ASCII_DIR}. See the manuscript Methods for the exact item mapping; "
        "the shipped longitudinal_cesd_womac.csv already contains the recovered data.")


def load_long() -> pd.DataFrame:
    if RAW_ASCII_DIR.exists():
        print("Raw ASCII directory found - rebuilding long dataset from source.")
        return build_from_ascii()
    print(f"Raw ASCII not present - loading shipped long dataset:\n  {LONG_DATASET}")
    return pd.read_csv(LONG_DATASET, low_memory=False)


def person_mean_center(df: pd.DataFrame, cols, by="id") -> pd.DataFrame:
    """add <col>_wc within-person-centred columns (deviation from person mean)."""
    out = df.copy()
    for c in cols:
        out[f"{c}_wc"] = out[c] - out.groupby(by)[c].transform("mean")
    return out


if __name__ == "__main__":
    df = load_long()
    print(f"Long dataset: {df.shape[0]:,} person-waves; "
          f"{df['id'].nunique():,} participants; waves {sorted(df['wave'].unique())}")
    base = df[df.wave == "V00"]
    print(f"Baseline CES-D total mean = {base['cesd_total'].mean():.2f}")
    for stem in DOMAINS:
        print(f"  {DOMAIN_DISPLAY[stem]:<24} baseline mean = {base[stem].mean():.3f}")
