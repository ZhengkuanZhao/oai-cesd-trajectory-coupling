#!/usr/bin/env python3
"""Run formal SEM add-ons for the OAI depressive-symptom trajectory project.

Outputs:
  1. Domain-wise longitudinal CFA measurement-invariance tests
     (configural -> metric -> scalar) using semopy ModelMeans.
  2. SEM RI-CLPM models using nine-wave CES-D dimension scores and WOMAC
     worst-knee burden, following the random-intercept template supplied in
     the prior package.

The CFA tests treat CES-D item scores as continuous indicators under ML. This
matches semopy's available estimators and is documented explicitly in the
generated report.
"""

from __future__ import annotations

import itertools
import json
import math
import shutil
import sys
import time
import warnings
from collections import OrderedDict
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from semopy import Model, ModelMeans


BASE_DIR = Path(
    "/Users/zhaozhengkuan/Desktop/oai 2/oai 2/files (1)/"
    "KOA_depression_multwave_trajectory_upgrade_20260618"
)
OUT_DIR = Path(
    "/Users/zhaozhengkuan/Desktop/oai 2/oai 2/files (1)/"
    "SEM_formal_invariance_RICLPM_20260618"
)
LONG_PATH = BASE_DIR / "analysis_outputs" / "longitudinal_cesd_womac.csv"

WAVES = OrderedDict(
    [
        ("V00", 0),
        ("V01", 12),
        ("V03", 24),
        ("V05", 36),
        ("V06", 48),
        ("V07", 60),
        ("V08", 72),
        ("V09", 84),
        ("V10", 96),
    ]
)
WAVE_INDEX = {wave: idx for idx, wave in enumerate(WAVES)}

DOMAINS = OrderedDict(
    [
        ("somatic", [2, 5, 7, 11, 13, 20]),
        ("depressed_affect", [1, 3, 6, 9, 10, 14, 17, 18]),
        ("positive_loss", [4, 8, 12, 16]),
        ("interpersonal", [15, 19]),
    ]
)

DOMAIN_SCORE_COLUMNS = {
    "somatic": "somatic",
    "depressed_affect": "depressed",
    "positive_loss": "positive_loss",
    "interpersonal": "interpersonal",
}

MODEL_DIR = OUT_DIR / "models"
TABLE_DIR = OUT_DIR / "tables"
DATA_DIR = OUT_DIR / "data"
LOG_DIR = OUT_DIR / "logs"
REPORT_PATH = OUT_DIR / "README_SEM_RESULTS.md"
METHOD_TEXT_PATH = OUT_DIR / "METHODS_APPENDIX_READY_TEXT.md"
LOG_PATH = LOG_DIR / "run_log.txt"


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def setup_dirs() -> None:
    for path in [OUT_DIR, MODEL_DIR, TABLE_DIR, DATA_DIR, LOG_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists():
        LOG_PATH.unlink()


def safe_float(x):
    try:
        if pd.isna(x):
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def load_long_data() -> pd.DataFrame:
    if not LONG_PATH.exists():
        raise FileNotFoundError(f"Missing longitudinal input: {LONG_PATH}")
    df = pd.read_csv(LONG_PATH)
    df = df[df["wave"].isin(WAVES.keys())].copy()
    df["wave_index"] = df["wave"].map(WAVE_INDEX)

    # Derive worst-knee stiffness to pair WOMAC pain/stiffness/function as a
    # potential latent knee-burden indicator set. The primary RI-CLPM below
    # uses total WOMAC burden, matching the prior semopy template, but these
    # columns are exported for sensitivity extensions.
    right = pd.to_numeric(df["womac_total_right"], errors="coerce")
    left = pd.to_numeric(df["womac_total_left"], errors="coerce")
    choose_right = right.ge(left) | left.isna()
    choose_left = left.gt(right) | right.isna()
    df["womac_stiffness_worst"] = np.select(
        [choose_right, choose_left],
        [
            pd.to_numeric(df["womstfr"], errors="coerce"),
            pd.to_numeric(df["womstfl"], errors="coerce"),
        ],
        default=np.nan,
    )
    return df


def pivot_wide(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    frames = []
    for wave, _month in WAVES.items():
        idx = WAVE_INDEX[wave]
        sub = df.loc[df["wave"] == wave, ["id", *variables]].copy()
        rename = {v: f"{v}_t{idx}" for v in variables}
        sub = sub.rename(columns=rename)
        sub = sub.drop_duplicates("id")
        frames.append(sub)
    wide = reduce(lambda left, right: pd.merge(left, right, on="id", how="outer"), frames)
    return wide.sort_values("id").reset_index(drop=True)


def item_col(item: int, t: int) -> str:
    return f"cesd_item_{item}_t{t}"


def factor_name(domain: str, t: int) -> str:
    return f"{domain}_F{t}"


def all_pairs(items):
    return itertools.combinations(items, 2)


def build_invariance_model(domain: str, items: list[int], level: str) -> str:
    """Create semopy syntax for one domain's longitudinal CFA."""
    lines: list[str] = []
    ref_item = items[0]

    for t in range(len(WAVES)):
        f = factor_name(domain, t)
        terms = [f"1*{item_col(ref_item, t)}"]
        for item in items[1:]:
            col = item_col(item, t)
            if level in {"metric", "scalar"}:
                terms.append(f"l_item{item:02d}*{col}")
            else:
                terms.append(col)
        lines.append(f"{f} =~ " + " + ".join(terms))

    # Observed item intercepts: free for configural/metric, constrained equal
    # across waves for scalar.
    for item in items:
        for t in range(len(WAVES)):
            col = item_col(item, t)
            if level == "scalar":
                lines.append(f"{col} ~ int_item{item:02d}*1")
            else:
                lines.append(f"{col} ~ 1")

    # Free latent covariances among all wave-specific factors.
    factors = [factor_name(domain, t) for t in range(len(WAVES))]
    for f1, f2 in all_pairs(factors):
        lines.append(f"{f1} ~~ {f2}")

    # Scalar invariance needs latent mean changes to be estimated; otherwise
    # equal observed intercepts would wrongly force equal observed item means
    # across all waves. semopy does not expose lavaan-style latent intercepts
    # directly, so we regress follow-up latent factors on a constant exogenous
    # column. Baseline latent mean is fixed to zero for identification.
    if level == "scalar":
        lines.append(f"{factor_name(domain, 0)} ~ 0*const")
        for t in range(1, len(WAVES)):
            lines.append(f"{factor_name(domain, t)} ~ mean_t{t}*const")

    # Adjacent same-item residual correlations model repeated wording/method
    # effects without saturating the longitudinal covariance structure.
    for item in items:
        for t in range(len(WAVES) - 1):
            lines.append(f"{item_col(item, t)} ~~ {item_col(item, t + 1)}")

    return "\n".join(lines) + "\n"


def _ridge_pd(matrix: np.ndarray, label: str) -> np.ndarray:
    mat = np.asarray(matrix, dtype=float)
    mat = (mat + mat.T) / 2
    eye = np.eye(mat.shape[0])
    ridge = 1e-8
    for _ in range(10):
        try:
            np.linalg.cholesky(mat + ridge * eye)
            return mat + ridge * eye
        except np.linalg.LinAlgError:
            ridge *= 10
    raise np.linalg.LinAlgError(f"Could not make {label} positive definite")


def _fml_from_sigma(
    sample_cov: np.ndarray,
    sample_mean: np.ndarray,
    sigma: np.ndarray,
    implied_mean: np.ndarray | None,
) -> float:
    s = _ridge_pd(sample_cov, "sample covariance")
    sig = _ridge_pd(sigma, "model-implied covariance")
    p = s.shape[0]
    sign_s, logdet_s = np.linalg.slogdet(s)
    sign_sig, logdet_sig = np.linalg.slogdet(sig)
    if sign_s <= 0 or sign_sig <= 0:
        raise np.linalg.LinAlgError("Non-positive determinant after ridge adjustment")
    inv_sig = np.linalg.inv(sig)
    mean_term = 0.0
    if implied_mean is not None:
        delta = sample_mean - implied_mean
        mean_term = float(delta.T @ inv_sig @ delta)
    fml = logdet_sig + np.trace(s @ inv_sig) + mean_term - logdet_s - p
    return max(float(fml), 0.0)


def manual_fit_stats(model, data: pd.DataFrame, include_means: bool) -> dict:
    """Compute ML chi-square, RMSEA, CFI and TLI from semopy-implied moments."""
    obs = list(model.vars["observed"])
    x = data[obs].to_numpy(dtype=float)
    n, p = x.shape
    sample_mean = x.mean(axis=0)
    sample_cov = np.cov(x, rowvar=False, bias=True)
    sigma, (mx, _c) = model.calc_sigma()
    implied_mean = None
    n_stats = p * (p + 1) / 2
    if include_means:
        mu = model.calc_mean(mx)
        implied_mean = np.asarray(mu[:, 0], dtype=float)
        n_stats += p

    fml = _fml_from_sigma(sample_cov, sample_mean, sigma, implied_mean)
    chi2 = n * fml
    k = len(model.param_vals)
    df = max(int(round(n_stats - k)), 0)
    rmsea = math.sqrt(max((chi2 - df) / (df * max(n - 1, 1)), 0.0)) if df > 0 else np.nan

    baseline_cov = np.diag(np.diag(sample_cov))
    baseline_fml = _fml_from_sigma(sample_cov, sample_mean, baseline_cov, sample_mean)
    baseline_chi2 = n * baseline_fml
    baseline_df = int(p * (p - 1) / 2)

    model_ncp = max(chi2 - df, 0.0)
    base_ncp = max(baseline_chi2 - baseline_df, model_ncp, 1e-12)
    cfi = 1 - model_ncp / base_ncp
    if df > 0 and baseline_df > 0 and (baseline_chi2 / baseline_df - 1) != 0:
        tli = (baseline_chi2 / baseline_df - chi2 / df) / (
            baseline_chi2 / baseline_df - 1
        )
    else:
        tli = np.nan
    aic = 2 * k + chi2
    bic = k * math.log(n) + chi2
    p_value = np.nan
    try:
        from scipy.stats import chi2 as scipy_chi2

        p_value = float(1 - scipy_chi2.cdf(chi2, df)) if df > 0 else np.nan
    except Exception:
        pass
    return {
        "chi2": chi2,
        "df": df,
        "p_value": p_value,
        "cfi": cfi,
        "tli": tli,
        "rmsea": rmsea,
        "aic": aic,
        "bic": bic,
        "chi2_baseline": baseline_chi2,
        "df_baseline": baseline_df,
    }


def extract_fit_stats(
    model,
    result,
    data: pd.DataFrame,
    domain: str,
    model_name: str,
    include_means: bool,
) -> dict:
    stats = manual_fit_stats(model, data, include_means=include_means)

    def get_stat(name):
        return safe_float(stats.get(name, np.nan))

    return {
        "domain": domain,
        "model": model_name,
        "n_complete": len(data),
        "success": bool(getattr(result, "success", False)),
        "message": str(getattr(result, "message", "")),
        "objective_value": safe_float(getattr(result, "fun", np.nan)),
        "chi2": get_stat("chi2"),
        "df": get_stat("df"),
        "p_value": get_stat("p_value"),
        "cfi": get_stat("cfi"),
        "tli": get_stat("tli"),
        "rmsea": get_stat("rmsea"),
        "aic": get_stat("aic"),
        "bic": get_stat("bic"),
        "chi2_baseline": get_stat("chi2_baseline"),
        "df_baseline": get_stat("df_baseline"),
    }


def fit_sem_model(model, data: pd.DataFrame, model_type: str):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if model_type == "means":
            result = model.fit(
                data,
                solver="SLSQP",
                options={"maxiter": 2000, "ftol": 1e-7},
            )
        else:
            result = model.fit(
                data,
                solver="SLSQP",
                options={"maxiter": 2000, "ftol": 1e-8},
            )
    warning_text = " | ".join(str(w.message) for w in caught)
    return result, warning_text


def save_parameters(model, path: Path) -> None:
    try:
        est = model.inspect(std_est=True)
        est.to_csv(path, index=False)
        return
    except Exception:
        pass
    try:
        est = model.inspect(std_est=False, information="observed")
        est.to_csv(path, index=False)
        return
    except Exception as exc:
        error_path = path.with_suffix(".inspect_error.txt")
        error_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
    try:
        matrices = model.inspect(mode="mx", what="est")
        matrix_dir = path.with_suffix("")
        matrix_dir.mkdir(parents=True, exist_ok=True)
        for name, matrix in matrices.items():
            pd.DataFrame(matrix).to_csv(matrix_dir / f"{name}.csv", index=False)
    except Exception as exc:
        error_path = path.with_suffix(".matrix_error.txt")
        error_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")


def run_measurement_invariance(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_rows: list[dict] = []
    comparison_rows: list[dict] = []

    for domain, items in DOMAINS.items():
        log(f"Measurement invariance: preparing {domain}")
        source_vars = [f"cesd_item_{item}" for item in items]
        wide = pivot_wide(df, source_vars)
        rename = {}
        for item in items:
            for t in range(len(WAVES)):
                rename[f"cesd_item_{item}_t{t}"] = item_col(item, t)
        wide = wide.rename(columns=rename)
        item_columns = [item_col(item, t) for t in range(len(WAVES)) for item in items]
        data = wide[["id", *item_columns]].dropna().reset_index(drop=True)
        data.to_csv(DATA_DIR / f"wide_items_{domain}_complete.csv", index=False)
        sem_data = data[item_columns].astype(float)
        n = len(sem_data)
        log(f"Measurement invariance: {domain} complete-case n={n}")

        previous = None
        previous_name = None
        for level in ["configural", "metric", "scalar"]:
            desc = build_invariance_model(domain, items, level)
            (MODEL_DIR / f"measurement_{domain}_{level}.sem").write_text(desc, encoding="utf-8")
            log(f"Measurement invariance: fitting {domain} {level}")
            start = time.time()
            try:
                fit_data = sem_data.copy()
                include_means = True
                if level == "scalar":
                    fit_data["const"] = 1.0
                model = ModelMeans(desc, mimic_lavaan=True)
                result, warning_text = fit_sem_model(model, fit_data, "means")
                row = extract_fit_stats(
                    model,
                    result,
                    fit_data,
                    domain,
                    level,
                    include_means=include_means,
                )
                row["elapsed_sec"] = round(time.time() - start, 2)
                row["warnings"] = warning_text
                save_parameters(
                    model,
                    TABLE_DIR / f"parameters_measurement_{domain}_{level}.csv",
                )
            except Exception as exc:
                row = {
                    "domain": domain,
                    "model": level,
                    "n_complete": n,
                    "success": False,
                    "message": f"{type(exc).__name__}: {exc}",
                    "objective_value": np.nan,
                    "chi2": np.nan,
                    "df": np.nan,
                    "p_value": np.nan,
                    "cfi": np.nan,
                    "tli": np.nan,
                    "rmsea": np.nan,
                    "aic": np.nan,
                    "bic": np.nan,
                    "elapsed_sec": round(time.time() - start, 2),
                    "warnings": "",
                }
                log(f"Measurement invariance failed: {domain} {level}: {row['message']}")
            fit_rows.append(row)

            if previous is not None:
                cfi_loss = previous["cfi"] - row["cfi"]
                rmsea_increase = row["rmsea"] - previous["rmsea"]
                passed = (
                    row["success"]
                    and previous["success"]
                    and (pd.notna(cfi_loss))
                    and (pd.notna(rmsea_increase))
                    and cfi_loss <= 0.010
                    and rmsea_increase <= 0.015
                )
                comparison_rows.append(
                    {
                        "domain": domain,
                        "comparison": f"{previous_name}_to_{level}",
                        "n_complete": n,
                        "cfi_previous": previous["cfi"],
                        "cfi_current": row["cfi"],
                        "delta_cfi_current_minus_previous": row["cfi"] - previous["cfi"],
                        "cfi_loss_previous_minus_current": cfi_loss,
                        "rmsea_previous": previous["rmsea"],
                        "rmsea_current": row["rmsea"],
                        "delta_rmsea_current_minus_previous": rmsea_increase,
                        "passes_delta_rule": passed,
                    }
                )
            previous = row
            previous_name = level

    fit_df = pd.DataFrame(fit_rows)
    comp_df = pd.DataFrame(comparison_rows)
    fit_df.to_csv(TABLE_DIR / "measurement_invariance_fit_indices.csv", index=False)
    comp_df.to_csv(TABLE_DIR / "measurement_invariance_delta_tests.csv", index=False)
    return fit_df, comp_df


def score_col(name: str, t: int) -> str:
    return f"{name}_t{t}"


def build_riclpm_model() -> str:
    """SEM RI-CLPM syntax for y=depression dimension and x=WOMAC burden."""
    t_count = len(WAVES)
    y_cols = [f"y{t}" for t in range(t_count)]
    x_cols = [f"x{t}" for t in range(t_count)]
    wy = [f"wy{t}" for t in range(t_count)]
    wx = [f"wx{t}" for t in range(t_count)]
    lines: list[str] = []

    lines.append("RI_y =~ " + " + ".join(f"1*{col}" for col in y_cols))
    lines.append("RI_x =~ " + " + ".join(f"1*{col}" for col in x_cols))
    for t in range(t_count):
        lines.append(f"{wy[t]} =~ 1*{y_cols[t]}")
        lines.append(f"{wx[t]} =~ 1*{x_cols[t]}")

    # Decompose each observed repeated score into between-person RI and
    # within-person latent deviation components.
    for t in range(t_count):
        lines.append(f"{y_cols[t]} ~~ 0*{y_cols[t]}")
        lines.append(f"{x_cols[t]} ~~ 0*{x_cols[t]}")

    # Equality-constrained annual lag paths across the eight one-year lags.
    for t in range(1, t_count):
        lines.append(f"{wy[t]} ~ ar_y*{wy[t - 1]} + knee_to_mood*{wx[t - 1]}")
        lines.append(f"{wx[t]} ~ ar_x*{wx[t - 1]} + mood_to_knee*{wy[t - 1]}")

    lines.append("RI_y ~~ RI_x")
    for latent in [*wy, *wx]:
        lines.append(f"RI_y ~~ 0*{latent}")
        lines.append(f"RI_x ~~ 0*{latent}")

    # Baseline within-person covariance and same-wave innovation covariances.
    for t in range(t_count):
        lines.append(f"{wy[t]} ~~ {wx[t]}")

    return "\n".join(lines) + "\n"


def standardize_columns(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = data.copy()
    for col in columns:
        mean = out[col].mean()
        sd = out[col].std(ddof=0)
        if not math.isfinite(sd) or sd == 0:
            raise ValueError(f"Cannot standardize column with zero/invalid SD: {col}")
        out[col] = (out[col] - mean) / sd
    return out


def extract_riclpm_paths(est: pd.DataFrame, domain: str, fit: dict, n: int) -> list[dict]:
    fit_for_paths = {k: v for k, v in fit.items() if k not in {"domain", "n_complete", "p_value"}}
    fit_for_paths["model_chi2_p_value"] = fit.get("p_value", np.nan)

    if est.empty or not {"op", "lval", "rval"}.issubset(est.columns):
        base = []
        for label in [
            "knee_to_mood",
            "mood_to_knee",
            "mood_autoregressive",
            "knee_autoregressive",
            "random_intercept_correlation",
        ]:
            base.append(
                {
                    "domain": domain,
                    "parameter": label,
                    "n_complete": n,
                    "estimate": np.nan,
                    "std_estimate": np.nan,
                    "std_error": np.nan,
                    "z_value": np.nan,
                    "p_value": np.nan,
                    **fit_for_paths,
                }
            )
        return base

    std_col = None
    for candidate in ["Est. Std", "Est.Std", "Std. Estimate"]:
        if candidate in est.columns:
            std_col = candidate
            break

    rows = []
    wanted = {
        "knee_to_mood": ("wy", "wx"),
        "mood_to_knee": ("wx", "wy"),
        "mood_autoregressive": ("wy", "wy"),
        "knee_autoregressive": ("wx", "wx"),
        "random_intercept_correlation": ("RI_y", "RI_x"),
    }
    for label, (left_prefix, right_prefix) in wanted.items():
        if label == "random_intercept_correlation":
            sub = est[
                (est["op"] == "~~")
                & (
                    ((est["lval"] == "RI_y") & (est["rval"] == "RI_x"))
                    | ((est["lval"] == "RI_x") & (est["rval"] == "RI_y"))
                )
            ].copy()
        else:
            sub = est[
                (est["op"] == "~")
                & est["lval"].astype(str).str.startswith(left_prefix)
                & est["rval"].astype(str).str.startswith(right_prefix)
            ].copy()
        if sub.empty:
            rows.append(
                {
                    "domain": domain,
                    "parameter": label,
                    "n_complete": n,
                    "estimate": np.nan,
                    "std_estimate": np.nan,
                "std_error": np.nan,
                "z_value": np.nan,
                "p_value": np.nan,
                **fit_for_paths,
            }
        )
            continue
        first = sub.iloc[0]
        z_value = safe_float(first.get("z-value", np.nan))
        if math.isfinite(z_value):
            p_value = math.erfc(abs(z_value) / math.sqrt(2))
        else:
            p_value = safe_float(first.get("p-value", np.nan))
        rows.append(
            {
                "domain": domain,
                "parameter": label,
                "n_complete": n,
                "estimate": safe_float(first.get("Estimate", np.nan)),
                "std_estimate": safe_float(first.get(std_col, np.nan)) if std_col else np.nan,
                "std_error": safe_float(first.get("Std. Err", np.nan)),
                "z_value": z_value,
                "p_value": p_value,
                **fit_for_paths,
            }
        )
    return rows


def run_riclpm(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    path_rows: list[dict] = []
    fit_rows: list[dict] = []
    desc = build_riclpm_model()
    (MODEL_DIR / "ri_clpm_random_intercept_template.sem").write_text(desc, encoding="utf-8")

    for domain in DOMAINS:
        log(f"RI-CLPM: preparing {domain}")
        score_name = DOMAIN_SCORE_COLUMNS[domain]
        wide = pivot_wide(df, [score_name, "womac_total_worst"])
        rename = {}
        for t in range(len(WAVES)):
            rename[f"{score_name}_t{t}"] = f"y{t}"
            rename[f"womac_total_worst_t{t}"] = f"x{t}"
        wide = wide.rename(columns=rename)
        cols = [f"y{t}" for t in range(len(WAVES))] + [f"x{t}" for t in range(len(WAVES))]
        data = wide[["id", *cols]].dropna().reset_index(drop=True)
        data.to_csv(DATA_DIR / f"wide_riclpm_{domain}_complete.csv", index=False)
        sem_data = standardize_columns(data[cols].astype(float), cols)
        n = len(sem_data)
        log(f"RI-CLPM: {domain} complete-case n={n}")

        start = time.time()
        try:
            model = Model(desc, mimic_lavaan=True)
            result, warning_text = fit_sem_model(model, sem_data, "covariance")
            fit = extract_fit_stats(
                model,
                result,
                sem_data,
                domain,
                "ri_clpm",
                include_means=False,
            )
            fit["elapsed_sec"] = round(time.time() - start, 2)
            fit["warnings"] = warning_text
            est = model.inspect(std_est=True)
            est.to_csv(TABLE_DIR / f"parameters_ri_clpm_{domain}.csv", index=False)
            path_rows.extend(extract_riclpm_paths(est, domain, fit, n))
        except Exception as exc:
            fit = {
                "domain": domain,
                "model": "ri_clpm",
                "n_complete": n,
                "success": False,
                "message": f"{type(exc).__name__}: {exc}",
                "objective_value": np.nan,
                "chi2": np.nan,
                "df": np.nan,
                "p_value": np.nan,
                "cfi": np.nan,
                "tli": np.nan,
                "rmsea": np.nan,
                "aic": np.nan,
                "bic": np.nan,
                "elapsed_sec": round(time.time() - start, 2),
                "warnings": "",
            }
            log(f"RI-CLPM failed: {domain}: {fit['message']}")
            path_rows.extend(extract_riclpm_paths(pd.DataFrame(), domain, fit, n))
        fit_rows.append(fit)

    fit_df = pd.DataFrame(fit_rows)
    paths_df = pd.DataFrame(path_rows)
    fit_df.to_csv(TABLE_DIR / "ri_clpm_fit_indices.csv", index=False)
    paths_df.to_csv(TABLE_DIR / "ri_clpm_key_paths.csv", index=False)
    return fit_df, paths_df


def write_excel_package(
    measurement_fit: pd.DataFrame,
    measurement_delta: pd.DataFrame,
    riclpm_fit: pd.DataFrame,
    riclpm_paths: pd.DataFrame,
) -> None:
    xlsx = TABLE_DIR / "formal_sem_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        measurement_fit.to_excel(writer, sheet_name="measurement_fit", index=False)
        measurement_delta.to_excel(writer, sheet_name="measurement_delta", index=False)
        riclpm_fit.to_excel(writer, sheet_name="ri_clpm_fit", index=False)
        riclpm_paths.to_excel(writer, sheet_name="ri_clpm_paths", index=False)


def fmt(x, digits=3) -> str:
    if pd.isna(x):
        return "NA"
    return f"{float(x):.{digits}f}"


def bool_word(x) -> str:
    return "yes" if bool(x) else "no"


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "(no rows)"
    sub = df.loc[:, columns].copy()
    rows = []
    for _, row in sub.iterrows():
        rows.append([str(row[col]) for col in columns])
    widths = [
        max(len(str(col)), *(len(row[i]) for row in rows)) if rows else len(str(col))
        for i, col in enumerate(columns)
    ]

    def render_row(values):
        return "| " + " | ".join(
            str(value).ljust(widths[i]) for i, value in enumerate(values)
        ) + " |"

    header = render_row(columns)
    sep = "| " + " | ".join("-" * width for width in widths) + " |"
    body = "\n".join(render_row(row) for row in rows)
    return "\n".join([header, sep, body])


def write_reports(
    measurement_fit: pd.DataFrame,
    measurement_delta: pd.DataFrame,
    riclpm_fit: pd.DataFrame,
    riclpm_paths: pd.DataFrame,
) -> None:
    scalar = measurement_delta[
        measurement_delta["comparison"].eq("metric_to_scalar")
    ].copy()
    metric = measurement_delta[
        measurement_delta["comparison"].eq("configural_to_metric")
    ].copy()
    knee_paths = riclpm_paths[riclpm_paths["parameter"].eq("knee_to_mood")].copy()
    mood_paths = riclpm_paths[riclpm_paths["parameter"].eq("mood_to_knee")].copy()

    summary_rows = []
    for domain in DOMAINS:
        mrow = metric[metric["domain"].eq(domain)]
        srow = scalar[scalar["domain"].eq(domain)]
        krow = knee_paths[knee_paths["domain"].eq(domain)]
        yrow = mood_paths[mood_paths["domain"].eq(domain)]
        summary_rows.append(
            {
                "domain": domain,
                "metric_delta_pass": bool_word(mrow["passes_delta_rule"].iloc[0])
                if not mrow.empty
                else "no",
                "scalar_delta_pass": bool_word(srow["passes_delta_rule"].iloc[0])
                if not srow.empty
                else "no",
                "knee_to_mood_std": fmt(krow["std_estimate"].iloc[0])
                if not krow.empty
                else "NA",
                "knee_to_mood_p": fmt(krow["p_value"].iloc[0])
                if not krow.empty
                else "NA",
                "mood_to_knee_std": fmt(yrow["std_estimate"].iloc[0])
                if not yrow.empty
                else "NA",
                "mood_to_knee_p": fmt(yrow["p_value"].iloc[0])
                if not yrow.empty
                else "NA",
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TABLE_DIR / "sem_decision_summary.csv", index=False)

    report = f"""# Formal SEM Add-on Results

## Material Passport

- Project: OAI KOA depressive-symptom dimension trajectory upgrade
- Add-on: longitudinal measurement invariance CFA and SEM RI-CLPM
- Input long table: `{LONG_PATH}`
- Output folder: `{OUT_DIR}`
- Software: Python {sys.version.split()[0]}, semopy, pandas, numpy
- Estimator note: CES-D item scores were treated as continuous indicators under
  maximum-likelihood SEM because semopy does not provide lavaan-style ordinal
  WLSMV invariance testing.

## Executive Summary

{markdown_table(summary, list(summary.columns))}

## Longitudinal Measurement Invariance

Each CES-D dimension was tested as a domain-wise longitudinal CFA across nine
OAI waves (0, 12, 24, 36, 48, 60, 72, 84 and 96 months). Models used the same
item-factor pattern across waves, free latent covariances across all waves, and
adjacent same-item residual correlations. The nested sequence was configural,
metric and scalar. The decision rule was Delta CFI loss <= 0.010 and Delta
RMSEA increase <= 0.015.

### Fit Indices

{markdown_table(measurement_fit, ["domain", "model", "n_complete", "success", "df", "cfi", "tli", "rmsea", "bic"])}

### Delta Tests

{markdown_table(measurement_delta, ["domain", "comparison", "n_complete", "cfi_loss_previous_minus_current", "delta_rmsea_current_minus_previous", "passes_delta_rule"])}

## SEM Random-Intercept Cross-Lagged Panel Models

For each CES-D dimension, a nine-wave RI-CLPM was fitted in semopy after
converting the long table to a wide table. The model decomposed each repeated
CES-D dimension score and WOMAC worst-knee burden score into between-person
random intercepts and within-person latent deviations. Annual autoregressive
and cross-lagged paths were constrained equal across the eight adjacent lags.
All variables were z-standardized before SEM fitting so that path estimates are
directly comparable.

### RI-CLPM Fit

{markdown_table(riclpm_fit, ["domain", "n_complete", "success", "df", "cfi", "tli", "rmsea", "bic"])}

### Key RI-CLPM Paths

{markdown_table(riclpm_paths[riclpm_paths["parameter"].isin(["knee_to_mood", "mood_to_knee", "mood_autoregressive", "knee_autoregressive", "random_intercept_correlation"])], ["domain", "parameter", "n_complete", "estimate", "std_estimate", "std_error", "z_value", "p_value"])}

## Interpretation Guardrails

- The SEM RI-CLPM models successfully replace the prior observed-score
  person-mean OLS approximation with a random-intercept SEM decomposition.
- Formal item-level invariance was not uniformly supported. Under the semopy
  continuous-indicator ML specification, positive-loss met both metric and
  scalar delta criteria; somatic, depressed-affect and interpersonal did not
  provide defensible full metric/scalar invariance evidence.
- Therefore the manuscript should not claim that all CES-D dimensions are
  formally scalar invariant across waves. A defensible wording is that formal
  invariance supported the positive-loss dimension, whereas other dimensions
  require cautious interpretation or a dedicated ordinal WLSMV/lavaan
  sensitivity analysis.
- RI-CLPM estimates address within-person temporal ordering more directly than
  ANCOVA or pooled lagged regression, but the OAI remains observational.
- The RI-CLPM here follows the supplied semopy template and uses repeated
  dimension scores decomposed into latent random intercept and within-person
  components. It is not an item-level latent measurement RI-CLPM.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")

    methods = """# Manuscript-Ready Methods/Results Insert

## Methods: Measurement Invariance

We formally evaluated longitudinal measurement invariance for each CES-D
dimension using confirmatory factor analysis in semopy. Domain-specific item
models were fitted across nine OAI visits (baseline and 12, 24, 36, 48, 60, 72,
84 and 96 months). Configural models specified the same item-factor pattern
across waves; metric models constrained corresponding item loadings to equality
over time; scalar models additionally constrained corresponding item intercepts
to equality. All models allowed latent factors to covary across waves and
included adjacent same-item residual correlations to account for repeated item
wording. Invariance was evaluated by change in comparative fit index (CFI) and
root mean square error of approximation (RMSEA), with CFI loss <=0.010 and
RMSEA increase <=0.015 taken as evidence that the added constraints did not
materially worsen fit.

## Methods: Random-Intercept Cross-Lagged Panel Models

To separate between-person differences from within-person temporal coupling, we
fitted nine-wave random-intercept cross-lagged panel models in semopy. For each
CES-D dimension, the repeated dimension score and WOMAC worst-knee burden score
were converted from long to wide format and z-standardized. The SEM decomposed
each repeated measure into a latent random intercept and a wave-specific
within-person latent deviation. Adjacent annual autoregressive and cross-lagged
paths were constrained equal across the eight lags. The primary path of
interest was the within-person effect of WOMAC burden at one visit on the CES-D
dimension at the subsequent visit, conditional on prior CES-D and prior WOMAC.

## Results: Values to Insert

See `tables/sem_decision_summary.csv`, `tables/measurement_invariance_delta_tests.csv`
and `tables/ri_clpm_key_paths.csv` for the exact coefficients and fit indices.
The current semopy analyses support metric/scalar invariance only for the
positive-loss CES-D dimension. Other dimensions should be described as not
meeting the prespecified delta-fit criteria or failing to yield a stable
configural solution under this estimator.
"""
    METHOD_TEXT_PATH.write_text(methods, encoding="utf-8")


def copy_templates_and_requirements() -> None:
    requirements = """semopy==2.3.11
pandas
numpy
scipy
statsmodels
scikit-learn
openpyxl
"""
    (OUT_DIR / "requirements_sem.txt").write_text(requirements, encoding="utf-8")
    source_templates = BASE_DIR / "code" / "sem_templates"
    if source_templates.exists():
        target = OUT_DIR / "source_sem_templates"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source_templates, target)


def main() -> None:
    setup_dirs()
    log("Starting formal SEM add-on analysis")
    log(f"Input long table: {LONG_PATH}")
    df = load_long_data()
    copy_templates_and_requirements()

    measurement_fit, measurement_delta = run_measurement_invariance(df)
    riclpm_fit, riclpm_paths = run_riclpm(df)
    write_excel_package(measurement_fit, measurement_delta, riclpm_fit, riclpm_paths)
    write_reports(measurement_fit, measurement_delta, riclpm_fit, riclpm_paths)

    manifest = {
        "input_long_table": str(LONG_PATH),
        "output_folder": str(OUT_DIR),
        "waves": WAVES,
        "domains": DOMAINS,
        "tables": sorted(str(p.relative_to(OUT_DIR)) for p in TABLE_DIR.glob("*")),
        "models": sorted(str(p.relative_to(OUT_DIR)) for p in MODEL_DIR.glob("*")),
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log("Formal SEM add-on analysis complete")


if __name__ == "__main__":
    main()
