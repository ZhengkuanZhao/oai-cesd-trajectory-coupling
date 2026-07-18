#!/usr/bin/env python3
"""Prepare de-identified wide SEM inputs from the OAI-derived long table."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


WAVES = ["V00", "V01", "V03", "V05", "V06", "V07", "V08", "V09", "V10"]
DOMAINS = {
    "somatic": [1, 2, 5, 7, 11, 13, 20],
    "depressed": [3, 6, 9, 10, 14, 17, 18],
    "positive_loss": [4, 8, 12, 16],
    "interpersonal": [15, 19],
}


def parse_kl(value):
    text = str(value).strip()
    return float(text[0]) if text and text[0] in "01234" else np.nan


def wide(long: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    parts = []
    for time_index, wave in enumerate(WAVES):
        part = long.loc[long["wave"] == wave, ["id", *variables]].copy()
        part = part.rename(columns={name: f"{name}_t{time_index}" for name in variables})
        parts.append(part.drop_duplicates("id"))
    result = parts[0]
    for part in parts[1:]:
        result = result.merge(part, on="id", how="outer")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--long", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="CSV/TXT containing ID/id, V00XRKLR and V00XRKLL")
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    long = pd.read_csv(args.long, low_memory=False)
    sep = "|" if args.baseline.suffix.lower() == ".txt" else ","
    baseline = pd.read_csv(args.baseline, sep=sep, low_memory=False)
    baseline = baseline.rename(columns={"ID": "id"})
    baseline["id"] = pd.to_numeric(baseline["id"], errors="coerce").astype("Int64")
    baseline["kl_r"] = baseline["V00XRKLR"].map(parse_kl)
    baseline["kl_l"] = baseline["V00XRKLL"].map(parse_kl)
    baseline["kl_max"] = baseline[["kl_r", "kl_l"]].max(axis=1)
    eligible = set(baseline.loc[baseline["kl_max"] >= 2, "id"])

    for sample_name, sample in {
        "all_oai": long,
        "kl2": long[long["id"].isin(eligible)].copy(),
    }.items():
        ri = wide(sample, [*DOMAINS.keys(), "womac_total_worst"])
        ri.to_csv(args.outdir / f"riclpm_{sample_name}.csv", index=False)
        for domain, items in DOMAINS.items():
            item_names = [f"cesd_item_{item}" for item in items]
            inv = wide(sample, item_names)
            rename = {}
            for time_index in range(len(WAVES)):
                for item in items:
                    rename[f"cesd_item_{item}_t{time_index}"] = f"i{item:02d}_t{time_index}"
            inv = inv.rename(columns=rename)
            inv.to_csv(args.outdir / f"invariance_{domain}_{sample_name}.csv", index=False)
        print(f"{sample_name}: {sample['id'].nunique()} participants")


if __name__ == "__main__":
    main()
