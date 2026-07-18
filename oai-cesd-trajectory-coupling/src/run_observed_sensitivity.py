#!/usr/bin/env python3
"""Recompute annual within-person cross-lagged models with valid cluster bootstrap.

The script treats the participant as the resampling unit, retains multiplicity when a
participant is sampled more than once, and includes visit year in every primary model.
It writes machine-readable estimates and a compact audit table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DOMAINS = {
    "somatic": "Somatic symptoms",
    "depressed": "Depressed affect",
    "positive_loss": "Loss of positive affect",
    "interpersonal": "Interpersonal problems",
}
KNEE = "womac_total_worst"


def build_pairs(long: pd.DataFrame, domain: str) -> pd.DataFrame:
    rows: list[tuple[float, ...]] = []
    source = long.sort_values(["id", "year"])
    for participant, group in source.groupby("id", sort=False):
        group = group.dropna(subset=[domain, KNEE, "year"]).copy()
        if len(group) < 2:
            continue
        mood = group[domain] - group[domain].mean()
        knee = group[KNEE] - group[KNEE].mean()
        year = group["year"].to_numpy(float)
        mood_values = mood.to_numpy(float)
        knee_values = knee.to_numpy(float)
        for index in range(len(group) - 1):
            if np.isclose(year[index + 1] - year[index], 1.0):
                rows.append(
                    (
                        participant,
                        year[index],
                        mood_values[index],
                        knee_values[index],
                        mood_values[index + 1],
                        knee_values[index + 1],
                    )
                )
    pairs = pd.DataFrame(
        rows,
        columns=["id", "year_t", "mood_t", "knee_t", "mood_next", "knee_next"],
    )
    for column in ["mood_t", "knee_t", "mood_next", "knee_next", "year_t"]:
        sd = pairs[column].std(ddof=1)
        pairs[f"{column}_z"] = (pairs[column] - pairs[column].mean()) / sd
    return pairs


def design(pairs: pd.DataFrame, direction: str):
    if direction == "knee_to_mood":
        outcome = pairs["mood_next_z"].to_numpy(float)
        predictors = [pairs["mood_t_z"].to_numpy(float), pairs["knee_t_z"].to_numpy(float)]
        cross_index = 2
    elif direction == "mood_to_knee":
        outcome = pairs["knee_next_z"].to_numpy(float)
        predictors = [pairs["knee_t_z"].to_numpy(float), pairs["mood_t_z"].to_numpy(float)]
        cross_index = 2
    else:
        raise ValueError(direction)
    matrix = np.column_stack(
        [np.ones(len(pairs)), *predictors, pairs["year_t_z"].to_numpy(float)]
    )
    return matrix, outcome, cross_index


def participant_sufficient_statistics(
    pairs: pd.DataFrame, matrix: np.ndarray, outcome: np.ndarray
):
    ids = pairs["id"].to_numpy()
    unique_ids, inverse = np.unique(ids, return_inverse=True)
    p = matrix.shape[1]
    xtx = np.zeros((len(unique_ids), p, p), dtype=float)
    xty = np.zeros((len(unique_ids), p), dtype=float)
    for row_index, participant_index in enumerate(inverse):
        x = matrix[row_index]
        xtx[participant_index] += np.outer(x, x)
        xty[participant_index] += x * outcome[row_index]
    return unique_ids, xtx, xty


def solve(xtx: np.ndarray, xty: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(xtx, xty, rcond=None)[0]


def cluster_bootstrap(
    pairs: pd.DataFrame,
    direction: str,
    n_boot: int,
    rng: np.random.Generator,
):
    matrix, outcome, cross_index = design(pairs, direction)
    estimate = solve(matrix.T @ matrix, matrix.T @ outcome)
    unique_ids, xtx, xty = participant_sufficient_statistics(pairs, matrix, outcome)
    draws = np.empty(n_boot, dtype=float)
    n_participants = len(unique_ids)
    for boot_index in range(n_boot):
        sampled = rng.integers(0, n_participants, size=n_participants)
        counts = np.bincount(sampled, minlength=n_participants).astype(float)
        boot_xtx = np.tensordot(counts, xtx, axes=(0, 0))
        boot_xty = np.tensordot(counts, xty, axes=(0, 0))
        draws[boot_index] = solve(boot_xtx, boot_xty)[cross_index]
    ci_low, ci_high = np.quantile(draws, [0.025, 0.975])
    p_value = 2 * min(
        (np.count_nonzero(draws <= 0) + 1) / (n_boot + 1),
        (np.count_nonzero(draws >= 0) + 1) / (n_boot + 1),
    )
    p_value = min(p_value, 1.0)
    return estimate[cross_index], ci_low, ci_high, p_value, draws.std(ddof=1)


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    ranked = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(ranked)
    adjusted[order] = np.minimum(ranked, 1.0)
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--kl2-only", action="store_true")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    long = pd.read_csv(args.data, low_memory=False)
    if args.kl2_only:
        if args.baseline is None:
            raise ValueError("--baseline is required with --kl2-only")
        sep = "|" if args.baseline.suffix.lower() == ".txt" else ","
        baseline = pd.read_csv(args.baseline, sep=sep, low_memory=False)
        baseline = baseline.rename(columns={"ID": "id"})
        baseline["id"] = pd.to_numeric(baseline["id"], errors="coerce").astype("Int64")

        def parse_kl(value):
            text = str(value).strip()
            return float(text[0]) if text and text[0] in "01234" else np.nan

        baseline["kl_right"] = baseline["V00XRKLR"].map(parse_kl)
        baseline["kl_left"] = baseline["V00XRKLL"].map(parse_kl)
        baseline["kl_max"] = baseline[["kl_right", "kl_left"]].max(axis=1)
        eligible = set(baseline.loc[baseline["kl_max"] >= 2, "id"])
        long = long[long["id"].isin(eligible)].copy()
        print(f"Restricted to baseline radiographic knee OA: {long['id'].nunique()} participants")
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    for domain_key, domain_label in DOMAINS.items():
        pairs = build_pairs(long, domain_key)
        pairs.to_csv(args.outdir / f"pairs_{domain_key}.csv", index=False)
        for direction, path_label in [
            ("knee_to_mood", "Knee burden to next depressive domain"),
            ("mood_to_knee", "Depressive domain to next knee burden"),
        ]:
            estimate, low, high, p_value, boot_se = cluster_bootstrap(
                pairs, direction, args.bootstrap, rng
            )
            rows.append(
                {
                    "domain_key": domain_key,
                    "domain": domain_label,
                    "direction": direction,
                    "path": path_label,
                    "standardized_beta": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "bootstrap_se": boot_se,
                    "bootstrap_p": p_value,
                    "participants": pairs["id"].nunique(),
                    "lagged_observations": len(pairs),
                    "time_adjustment": "linear visit year",
                    "bootstrap_replicates": args.bootstrap,
                }
            )
    results = pd.DataFrame(rows)
    results["fdr_q"] = bh_adjust(results["bootstrap_p"].to_numpy(float))
    results.to_csv(args.outdir / "primary_cross_lagged_corrected.csv", index=False)
    display = results.copy()
    display["estimate_95ci"] = display.apply(
        lambda row: (
            f"{row.standardized_beta:.3f} "
            f"({row.ci_low:.3f} to {row.ci_high:.3f})"
        ),
        axis=1,
    )
    print(
        display[
            [
                "domain",
                "direction",
                "estimate_95ci",
                "bootstrap_p",
                "fdr_q",
                "participants",
                "lagged_observations",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
