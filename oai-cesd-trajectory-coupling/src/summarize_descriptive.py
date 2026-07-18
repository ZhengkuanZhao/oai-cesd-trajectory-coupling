#!/usr/bin/env python3
"""Summarize longitudinal scores, availability, and worst-knee side selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DOMAINS = ["somatic", "depressed", "positive_loss", "interpersonal"]


def parse_oai_number(series: pd.Series) -> pd.Series:
    direct = pd.to_numeric(series, errors="coerce")
    labelled = pd.to_numeric(
        series.astype(str).str.extract(r"^\s*(-?\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )
    return direct.fillna(labelled)


def load_eligibility(path: Path) -> pd.DataFrame:
    separator = "|" if path.suffix.lower() == ".txt" else ","
    baseline = pd.read_csv(path, sep=separator, low_memory=False)
    baseline = baseline.rename(columns={"ID": "id"})
    baseline["id"] = pd.to_numeric(baseline["id"], errors="coerce").astype("Int64")
    baseline["kl_right"] = parse_oai_number(baseline["V00XRKLR"])
    baseline["kl_left"] = parse_oai_number(baseline["V00XRKLL"])
    baseline["kl_max"] = baseline[["kl_right", "kl_left"]].max(axis=1)
    return baseline[["id", "kl_right", "kl_left", "kl_max"]]


def profile(long: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for domain in DOMAINS:
        for month, group in long.groupby("month", sort=True):
            values = group[domain].dropna()
            n = len(values)
            mean = values.mean()
            sd = values.std(ddof=1)
            half_width = 1.96 * sd / np.sqrt(n)
            rows.append(
                {
                    "domain": domain,
                    "month": int(month),
                    "n": n,
                    "mean": mean,
                    "sd": sd,
                    "ci_low": mean - half_width,
                    "ci_high": mean + half_width,
                }
            )
    return pd.DataFrame(rows)


def availability(long: pd.DataFrame) -> pd.DataFrame:
    return (
        long.groupby(["wave", "month"], sort=False)
        .agg(
            complete_cesd=("cesd_total", lambda x: int(x.notna().sum())),
            complete_cesd_womac=(
                "cesd_total",
                lambda x: int(
                    (x.notna() & long.loc[x.index, "womac_total_worst"].notna()).sum()
                ),
            ),
        )
        .reset_index()
    )


def side_audit(long: pd.DataFrame, baseline: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = long.merge(baseline, on="id", how="left")
    data = data[data["kl_max"] >= 2].copy()
    right = data["womac_total_right"]
    left = data["womac_total_left"]
    data["selected_side"] = np.select(
        [right.notna() & (left.isna() | (right > left)), left.notna() & (right.isna() | (left > right))],
        ["right", "left"],
        default="tie_or_missing",
    )
    determined = data[data["selected_side"].isin(["right", "left"])].copy()
    determined["selected_side_baseline_kl2"] = np.where(
        determined["selected_side"].eq("right"),
        determined["kl_right"] >= 2,
        determined["kl_left"] >= 2,
    )
    side_counts = determined.groupby("id")["selected_side"].agg(
        determined_waves="size", distinct_selected_sides="nunique"
    )
    eligible_switch = side_counts[side_counts["determined_waves"] >= 2]
    unilateral = baseline[
        baseline["kl_max"].ge(2)
        & ((baseline["kl_right"].ge(2)) ^ (baseline["kl_left"].ge(2)))
    ]["id"]
    baseline_wave = determined[determined["month"].eq(0)]
    summary = pd.DataFrame(
        [
            {
                "primary_participants": int(data["id"].nunique()),
                "participants_with_two_determined_waves": int(len(eligible_switch)),
                "participants_switching_selected_side": int(
                    (eligible_switch["distinct_selected_sides"] > 1).sum()
                ),
                "participants_switching_selected_side_percent": float(
                    100 * (eligible_switch["distinct_selected_sides"] > 1).mean()
                ),
                "determined_person_waves": int(len(determined)),
                "selected_side_without_baseline_kl2_person_waves": int(
                    (~determined["selected_side_baseline_kl2"]).sum()
                ),
                "selected_side_without_baseline_kl2_percent": float(
                    100 * (~determined["selected_side_baseline_kl2"]).mean()
                ),
                "unilateral_baseline_oa_participants": int(unilateral.nunique()),
                "unilateral_participants_with_determined_baseline_side": int(
                    baseline_wave[baseline_wave["id"].isin(unilateral)]["id"].nunique()
                ),
                "unilateral_baseline_worst_side_not_oa": int(
                    (~baseline_wave.loc[
                        baseline_wave["id"].isin(unilateral), "selected_side_baseline_kl2"
                    ]).sum()
                ),
            }
        ]
    )
    return summary, determined[
        ["id", "wave", "month", "selected_side", "selected_side_baseline_kl2"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--long", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    long = pd.read_csv(args.long, low_memory=False)
    baseline = load_eligibility(args.baseline)
    eligible = set(baseline.loc[baseline["kl_max"] >= 2, "id"])
    primary = long[long["id"].isin(eligible)].copy()
    profile(primary).to_csv(args.outdir / "domain_profiles.csv", index=False)
    availability(primary).to_csv(args.outdir / "measure_availability.csv", index=False)
    summary, detail = side_audit(primary, baseline)
    summary.to_csv(args.outdir / "worst_knee_side_summary.csv", index=False)
    detail.to_csv(args.outdir / "worst_knee_side_person_waves.csv", index=False)


if __name__ == "__main__":
    main()
