#!/usr/bin/env python3
"""Rebuild the CES-D/WOMAC person-wave table from OAI AllClinical ASCII files."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd


WAVES = OrderedDict(
    [("V00", 0), ("V01", 12), ("V03", 24), ("V05", 36), ("V06", 48),
     ("V07", 60), ("V08", 72), ("V09", 84), ("V10", 96)]
)
DOMAINS = {
    "somatic": [1, 2, 5, 7, 11, 13, 20],
    "depressed": [3, 6, 9, 10, 14, 17, 18],
    "positive_loss": [4, 8, 12, 16],
    "interpersonal": [15, 19],
}
POSITIVE_ITEMS = {4, 8, 12, 16}


def numeric(series: pd.Series) -> pd.Series:
    direct = pd.to_numeric(series, errors="coerce")
    labelled = pd.to_numeric(
        series.astype(str).str.extract(r"^\s*(-?\d+(?:\.\d+)?)\s*:", expand=False),
        errors="coerce",
    )
    return direct.fillna(labelled)


def row_sum_complete(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    return frame[columns].sum(axis=1, min_count=len(columns))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oai-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline_path = args.oai_root / "AllClinical00.txt"
    baseline = pd.read_csv(
        baseline_path,
        sep="|",
        usecols=["ID", "V00AGE", "P01BMI", "V00INCOME2", "V00EDCV", "V00MARITST", "V00SMKNOW"],
        low_memory=False,
    )
    baseline = baseline.rename(
        columns={
            "ID": "id", "V00AGE": "v00age", "P01BMI": "p01bmi",
            "V00INCOME2": "v00income2", "V00EDCV": "v00edcv",
            "V00MARITST": "v00maritst", "V00SMKNOW": "v00smknow",
        }
    )
    baseline["id"] = pd.to_numeric(baseline["id"], errors="coerce").astype("Int64")
    for column in baseline.columns[1:]:
        baseline[column] = numeric(baseline[column])
    all_ids = baseline[["id"]].drop_duplicates()

    parts = []
    for wave, month in WAVES.items():
        source = args.oai_root / f"AllClinical{wave[1:]}.txt"
        cesd_source = [f"{wave}CESD{item}" for item in range(1, 21)]
        womac_source = [
            f"{wave}WOMKPR", f"{wave}WOMKPL", f"{wave}WOMSTFR",
            f"{wave}WOMSTFL", f"{wave}WOMADLR", f"{wave}WOMADLL",
        ]
        data = pd.read_csv(source, sep="|", usecols=["ID", *cesd_source, *womac_source], low_memory=False)
        data = data.rename(columns={"ID": "id"})
        data["id"] = pd.to_numeric(data["id"], errors="coerce").astype("Int64")
        frame = all_ids.merge(data, on="id", how="left")
        for item, source_column in enumerate(cesd_source, start=1):
            raw = numeric(frame[source_column])
            scored = 4 - raw if item in POSITIVE_ITEMS else raw - 1
            frame[f"cesd_item_{item}"] = scored.where(raw.between(1, 4))
        item_columns = [f"cesd_item_{item}" for item in range(1, 21)]
        frame["cesd_items_complete"] = frame[item_columns].notna().sum(axis=1)
        frame["cesd_total"] = row_sum_complete(frame, item_columns)
        for domain, items in DOMAINS.items():
            columns = [f"cesd_item_{item}" for item in items]
            frame[domain] = row_sum_complete(frame, columns)

        rename = {
            f"{wave}WOMKPR": "womkpr", f"{wave}WOMKPL": "womkpl",
            f"{wave}WOMSTFR": "womstfr", f"{wave}WOMSTFL": "womstfl",
            f"{wave}WOMADLR": "womadlr", f"{wave}WOMADLL": "womadll",
        }
        frame = frame.rename(columns=rename)
        for column in rename.values():
            frame[column] = numeric(frame[column])
        frame["womac_total_right"] = frame[["womkpr", "womstfr", "womadlr"]].sum(axis=1, min_count=3)
        frame["womac_total_left"] = frame[["womkpl", "womstfl", "womadll"]].sum(axis=1, min_count=3)
        frame["womac_total_worst"] = frame[["womac_total_right", "womac_total_left"]].max(axis=1, skipna=True)
        frame.loc[frame[["womac_total_right", "womac_total_left"]].isna().all(axis=1), "womac_total_worst"] = np.nan
        frame["wave"] = wave
        frame["month"] = month
        frame["year"] = month / 12
        keep = [
            "id", "wave", "month", "year", *item_columns, "cesd_items_complete",
            "cesd_total", "somatic", "depressed", "positive_loss", "interpersonal",
            "womkpr", "womkpl", "womstfr", "womstfl", "womadlr", "womadll",
            "womac_total_right", "womac_total_left", "womac_total_worst",
        ]
        parts.append(frame[keep])
    result = pd.concat(parts, ignore_index=True).merge(baseline, on="id", how="left")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result):,} rows for {result['id'].nunique():,} participants")


if __name__ == "__main__":
    main()
