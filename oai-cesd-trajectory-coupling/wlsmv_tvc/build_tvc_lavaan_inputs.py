#!/usr/bin/env python3
"""Build lavaan WLSMV inputs and time-varying confounding analyses.

This script creates:
  - domain-wise complete-case ordinal CES-D item wide files for lavaan;
  - X-ray KL/JSN/mJSW longitudinal structural progression variables;
  - medication/comorbidity time-varying covariates from AllClinical files;
  - lagged within-person regression sensitivity models adjusted for the
    time-varying covariates.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


BASE = Path(
    "/Users/zhaozhengkuan/Desktop/oai 2/oai 2/files (1)/"
    "KOA_depression_multwave_trajectory_upgrade_20260618"
)
OAI = Path("/Users/OAI数据库")
OUT = Path(
    "/Users/zhaozhengkuan/Desktop/oai 2/oai 2/files (1)/"
    "Ordinal_WLSMV_TVC_Confounding_20260618"
)
DATA = OUT / "data"
TABLES = OUT / "tables"
LOGS = OUT / "logs"
MODELS = OUT / "models"
LONG = BASE / "analysis_outputs" / "longitudinal_cesd_womac.csv"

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
IMAGE_WAVES = OrderedDict(
    [("V00", 0), ("V01", 12), ("V03", 24), ("V05", 36), ("V06", 48), ("V08", 72), ("V10", 96)]
)

DOMAINS = OrderedDict(
    [
        ("somatic", [2, 5, 7, 11, 13, 20]),
        ("depressed_affect", [1, 3, 6, 9, 10, 14, 17, 18]),
        ("positive_loss", [4, 8, 12, 16]),
        ("interpersonal", [15, 19]),
    ]
)
DOMAIN_SCORE = {
    "somatic": "somatic",
    "depressed_affect": "depressed",
    "positive_loss": "positive_loss",
    "interpersonal": "interpersonal",
}


def log(msg: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (LOGS / "build_tvc_lavaan_inputs.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def setup() -> None:
    for p in [DATA, TABLES, LOGS, MODELS]:
        p.mkdir(parents=True, exist_ok=True)
    lf = LOGS / "build_tvc_lavaan_inputs.log"
    if lf.exists():
        lf.unlink()


def read_pipe(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(path, sep="|", usecols=usecols, low_memory=False)


def clean_num(s) -> pd.Series:
    out = pd.to_numeric(s, errors="coerce")
    out = out.mask(out.isin([7, 8, 9, 77, 88, 99, 777, 888, 999]))
    return out


def to_binary(s) -> pd.Series:
    x = clean_num(s)
    return np.where(x.isna(), np.nan, np.where(x > 0, 1.0, 0.0))


def load_long() -> pd.DataFrame:
    df = pd.read_csv(LONG, low_memory=False)
    df = df[df["wave"].isin(WAVES)].copy()
    df["wave_index"] = df["wave"].map(WAVE_INDEX)
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    return df


def pivot_wide(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    frames = []
    for wave in WAVES:
        idx = WAVE_INDEX[wave]
        sub = df.loc[df["wave"].eq(wave), ["id", *variables]].copy()
        sub = sub.rename(columns={v: f"{v}_t{idx}" for v in variables})
        sub = sub.drop_duplicates("id")
        frames.append(sub)
    out = frames[0]
    for nxt in frames[1:]:
        out = out.merge(nxt, on="id", how="outer")
    return out.sort_values("id").reset_index(drop=True)


def build_lavaan_item_wides(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for domain, items in DOMAINS.items():
        vars_ = [f"cesd_item_{i}" for i in items]
        wide = pivot_wide(df, vars_)
        rename = {}
        item_cols = []
        for item in items:
            for t in range(len(WAVES)):
                old = f"cesd_item_{item}_t{t}"
                new = f"i{item:02d}_t{t}"
                rename[old] = new
                item_cols.append(new)
        wide = wide.rename(columns=rename)
        cc = wide[["id", *item_cols]].dropna().copy()
        for c in item_cols:
            cc[c] = pd.to_numeric(cc[c], errors="coerce").round().astype(int)
            cc[c] = cc[c].clip(0, 3)
        out_path = DATA / f"lavaan_ordinal_items_{domain}.csv"
        cc.to_csv(out_path, index=False)
        rows.append(
            {
                "domain": domain,
                "n_complete": len(cc),
                "n_items": len(items),
                "n_ordered_indicators": len(item_cols),
                "file": str(out_path),
            }
        )
    avail = pd.DataFrame(rows)
    avail.to_csv(TABLES / "lavaan_domain_item_wide_availability.csv", index=False)
    return avail


def find_col(columns: list[str], target: str) -> str | None:
    lookup = {c.upper(): c for c in columns}
    return lookup.get(target.upper())


def load_structure() -> pd.DataFrame:
    sq_dir = OAI / "X-Ray Image Assessments_ASCII" / "Semi-Quant Scoring_ASCII"
    q_dir = OAI / "X-Ray Image Assessments_ASCII" / "Quant JSW_ASCII"
    parts = []
    for wave in IMAGE_WAVES:
        sq_path = sq_dir / f"kxr_sq_bu{wave[1:]}.txt"
        if not sq_path.exists():
            continue
        sq = read_pipe(sq_path)
        cols = list(sq.columns)
        id_col = find_col(cols, "ID")
        kl_col = find_col(cols, f"{wave}XRKL")
        jsm_col = find_col(cols, f"{wave}XRJSM")
        jsl_col = find_col(cols, f"{wave}XRJSL")
        keep = [id_col]
        for c in [kl_col, jsm_col, jsl_col]:
            if c and c not in keep:
                keep.append(c)
        sq = sq[keep].copy()
        sq["id"] = pd.to_numeric(sq[id_col], errors="coerce").astype("Int64")
        sq["kl"] = clean_num(sq[kl_col]) if kl_col else np.nan
        sq["jsn_m"] = clean_num(sq[jsm_col]) if jsm_col else np.nan
        sq["jsn_l"] = clean_num(sq[jsl_col]) if jsl_col else np.nan
        sq["jsn_row_max"] = np.nanmax(sq[["jsn_m", "jsn_l"]].to_numpy(float), axis=1)
        agg = sq.groupby("id", dropna=True).agg(kl_max=("kl", "max"), jsn_max=("jsn_row_max", "max")).reset_index()

        q_path = q_dir / f"kxr_qjsw_duryea{wave[1:]}.txt"
        if q_path.exists():
            q = read_pipe(q_path)
            qcols = list(q.columns)
            qid = find_col(qcols, "ID")
            mcm = find_col(qcols, f"{wave}MCMJSW")
            xm = find_col(qcols, f"{wave}XMJSW")
            q = q[[c for c in [qid, mcm, xm] if c]].copy()
            q["id"] = pd.to_numeric(q[qid], errors="coerce").astype("Int64")
            if mcm:
                q["mjsw"] = clean_num(q[mcm])
            elif xm:
                q["mjsw"] = clean_num(q[xm])
            else:
                q["mjsw"] = np.nan
            qagg = q.groupby("id", dropna=True).agg(mjsw_min=("mjsw", "min")).reset_index()
            agg = agg.merge(qagg, on="id", how="left")
        else:
            agg["mjsw_min"] = np.nan

        agg["wave"] = wave
        agg["month"] = IMAGE_WAVES[wave]
        parts.append(agg)
    out = pd.concat(parts, ignore_index=True)
    base = out[out["wave"].eq("V00")][["id", "kl_max", "jsn_max", "mjsw_min"]].rename(
        columns={"kl_max": "kl_base", "jsn_max": "jsn_base", "mjsw_min": "mjsw_base"}
    )
    out = out.merge(base, on="id", how="left")
    out["kl_delta_from_base"] = out["kl_max"] - out["kl_base"]
    out["jsn_delta_from_base"] = out["jsn_max"] - out["jsn_base"]
    out["mjsw_loss_from_base"] = out["mjsw_base"] - out["mjsw_min"]
    out["kl_progress_ge1"] = np.where(out["kl_delta_from_base"].notna(), (out["kl_delta_from_base"] >= 1).astype(float), np.nan)
    out["jsn_progress_ge1"] = np.where(out["jsn_delta_from_base"].notna(), (out["jsn_delta_from_base"] >= 1).astype(float), np.nan)
    out["mjsw_loss_ge_0_5"] = np.where(out["mjsw_loss_from_base"].notna(), (out["mjsw_loss_from_base"] >= 0.5).astype(float), np.nan)
    out["struct_progress_any"] = np.nanmax(
        out[["kl_progress_ge1", "jsn_progress_ge1", "mjsw_loss_ge_0_5"]].to_numpy(float), axis=1
    )
    out.to_csv(DATA / "xray_structure_progression_observed.csv", index=False)
    return out


MED_STEMS = [
    "TYLEN",
    "NSAIDS",
    "NSAIDRX",
    "COXIBS",
    "PNMEDT",
    "GLUC",
    "RXNSAID",
    "RXCOX2",
    "RXRFCXB",
]
INJ_STEMS = [
    "KNINJ",
    "STRINJR",
    "STRINJL",
    "HYAINJR",
    "HYAINJL",
    "INJR12",
    "INJL12",
    "AINJR12",
    "AINJL12",
    "MINJR12",
    "MINJL12",
    "HYINJCV",
    "STINJCV",
]
COMORB_STEMS = ["ASTHMA", "LUNG", "DIAB", "CANCER"]


def load_time_varying_clinical() -> pd.DataFrame:
    rows = []
    for wave in WAVES:
        path = OAI / "AllClinical_ASCII" / f"AllClinical{wave[1:]}.txt"
        if not path.exists():
            continue
        header = pd.read_csv(path, sep="|", nrows=0)
        cols = list(header.columns)
        usecols = ["ID"]
        wanted = []
        for stem in [*MED_STEMS, *INJ_STEMS, "COMORB", *COMORB_STEMS, "MEDINS"]:
            c = find_col(cols, f"{wave}{stem}")
            if c:
                wanted.append((stem, c))
                usecols.append(c)
        dat = read_pipe(path, usecols=list(dict.fromkeys(usecols)))
        dat["id"] = pd.to_numeric(dat["ID"], errors="coerce").astype("Int64")
        tmp = pd.DataFrame({"id": dat["id"]})
        for stem, col in wanted:
            tmp[stem.lower()] = to_binary(dat[col]) if stem != "COMORB" else clean_num(dat[col])
        for stem in MED_STEMS:
            if stem.lower() not in tmp:
                tmp[stem.lower()] = np.nan
        for stem in INJ_STEMS:
            if stem.lower() not in tmp:
                tmp[stem.lower()] = np.nan
        tmp["analgesic_any"] = np.nanmax(tmp[[s.lower() for s in MED_STEMS]].to_numpy(float), axis=1)
        tmp["injection_any"] = np.nanmax(tmp[[s.lower() for s in INJ_STEMS]].to_numpy(float), axis=1)
        if "comorb" in tmp:
            tmp["comorb_count"] = tmp["comorb"]
        else:
            present = [s.lower() for s in COMORB_STEMS if s.lower() in tmp]
            tmp["comorb_count"] = tmp[present].sum(axis=1, min_count=1) if present else np.nan
        tmp["medication_or_injection_any"] = np.nanmax(tmp[["analgesic_any", "injection_any"]].to_numpy(float), axis=1)
        tmp["wave"] = wave
        tmp["month"] = WAVES[wave]
        rows.append(tmp)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(DATA / "time_varying_medication_comorbidity_observed.csv", index=False)
    return out


def merge_tvc(long_df: pd.DataFrame, struct: pd.DataFrame, clinical: pd.DataFrame) -> pd.DataFrame:
    keep_struct = [
        "id",
        "wave",
        "kl_max",
        "jsn_max",
        "mjsw_min",
        "kl_delta_from_base",
        "jsn_delta_from_base",
        "mjsw_loss_from_base",
        "kl_progress_ge1",
        "jsn_progress_ge1",
        "mjsw_loss_ge_0_5",
        "struct_progress_any",
    ]
    out = long_df.merge(struct[keep_struct], on=["id", "wave"], how="left")
    clinical_keep = [
        "id",
        "wave",
        "analgesic_any",
        "injection_any",
        "medication_or_injection_any",
        "comorb_count",
    ]
    out = out.merge(clinical[clinical_keep], on=["id", "wave"], how="left")
    out = out.sort_values(["id", "wave_index"]).copy()
    locf_cols = [
        "kl_max",
        "jsn_max",
        "mjsw_min",
        "kl_delta_from_base",
        "jsn_delta_from_base",
        "mjsw_loss_from_base",
        "kl_progress_ge1",
        "jsn_progress_ge1",
        "mjsw_loss_ge_0_5",
        "struct_progress_any",
        "comorb_count",
    ]
    out[[f"{c}_locf" for c in locf_cols]] = out.groupby("id", observed=True)[locf_cols].ffill()
    out.to_csv(DATA / "longitudinal_with_time_varying_confounders.csv", index=False)
    return out


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    if not math.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def fit_cluster_ols(df: pd.DataFrame, formula: str):
    mod = smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["id"].astype(str)})
    return mod


def extract_param(mod, term: str) -> dict:
    return {
        "estimate": mod.params.get(term, np.nan),
        "std_error": mod.bse.get(term, np.nan),
        "z_or_t": mod.tvalues.get(term, np.nan),
        "p_value": mod.pvalues.get(term, np.nan),
        "ci_low": mod.conf_int().loc[term, 0] if term in mod.params.index else np.nan,
        "ci_high": mod.conf_int().loc[term, 1] if term in mod.params.index else np.nan,
    }


def run_tvc_models(long_tvc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lag_rows = []
    domains = list(DOMAINS.keys())
    score_map = DOMAIN_SCORE
    base_cols = [
        "id",
        "wave_index",
        "wave",
        "year",
        "womac_total_worst",
        "kl_max_locf",
        "jsn_max_locf",
        "mjsw_loss_from_base_locf",
        "struct_progress_any_locf",
        "analgesic_any",
        "injection_any",
        "medication_or_injection_any",
        "comorb_count_locf",
    ]
    available = long_tvc[base_cols + list(score_map.values())].copy()
    for domain, score in score_map.items():
        cur = available.rename(columns={score: "domain_t"}).copy()
        nxt = available[["id", "wave_index", score]].rename(
            columns={"wave_index": "next_wave_index", score: "domain_next"}
        )
        cur["next_wave_index"] = cur["wave_index"] + 1
        merged = cur.merge(nxt, on=["id", "next_wave_index"], how="left")
        merged["domain"] = domain
        lag_rows.append(merged)
    lag = pd.concat(lag_rows, ignore_index=True)
    lag = lag.rename(columns={"womac_total_worst": "womac_t"})
    lag = lag[lag["next_wave_index"].le(len(WAVES) - 1)].copy()
    lag.to_csv(DATA / "lagged_tvc_modeling_rows_all_domains.csv", index=False)

    model_rows = []
    diag_rows = []
    confounders = [
        "kl_max_locf",
        "jsn_max_locf",
        "mjsw_loss_from_base_locf",
        "struct_progress_any_locf",
        "analgesic_any",
        "injection_any",
        "medication_or_injection_any",
        "comorb_count_locf",
    ]
    for domain in domains:
        d = lag[lag["domain"].eq(domain)].copy()
        needed = ["domain_next", "domain_t", "womac_t", *confounders]
        d = d.dropna(subset=["domain_next", "domain_t", "womac_t"]).copy()
        for col in ["domain_next", "domain_t", "womac_t", *confounders]:
            d[col] = pd.to_numeric(d[col], errors="coerce")

        # Carry a complete-case adjusted sample for fair basic vs adjusted comparison.
        adjusted = d.dropna(subset=needed).copy()
        diag_rows.append(
            {
                "domain": domain,
                "lag_rows_basic_available": len(d),
                "lag_rows_tvc_complete": len(adjusted),
                "participants_tvc_complete": adjusted["id"].nunique(),
            }
        )
        if len(adjusted) < 100:
            continue

        demean_cols = ["domain_next", "domain_t", "womac_t", *confounders]
        for col in demean_cols:
            adjusted[f"{col}_dm"] = adjusted[col] - adjusted.groupby("id")[col].transform("mean")
            adjusted[f"{col}_z"] = zscore(adjusted[f"{col}_dm"])
        adjusted["year_c"] = adjusted["year"] - adjusted["year"].mean()

        formulas = {
            "within_lag_basic_same_sample": "domain_next_z ~ domain_t_z + womac_t_z + year_c",
            "within_lag_tvc_adjusted": (
                "domain_next_z ~ domain_t_z + womac_t_z + "
                "kl_max_locf_z + jsn_max_locf_z + mjsw_loss_from_base_locf_z + "
                "struct_progress_any_locf_z + analgesic_any_z + injection_any_z + "
                "medication_or_injection_any_z + comorb_count_locf_z + year_c"
            ),
        }
        for model_name, formula in formulas.items():
            try:
                mod = fit_cluster_ols(adjusted, formula)
                p = extract_param(mod, "womac_t_z")
                row = {
                    "domain": domain,
                    "model": model_name,
                    "n_lag_rows": int(mod.nobs),
                    "n_participants": adjusted["id"].nunique(),
                    "r_squared": mod.rsquared,
                    "primary_term": "womac_t_z",
                    **p,
                }
                model_rows.append(row)
                (TABLES / f"tvc_model_{domain}_{model_name}_summary.txt").write_text(
                    mod.summary().as_text(), encoding="utf-8"
                )
            except Exception as exc:
                model_rows.append(
                    {
                        "domain": domain,
                        "model": model_name,
                        "n_lag_rows": len(adjusted),
                        "n_participants": adjusted["id"].nunique(),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    model_df = pd.DataFrame(model_rows)
    diag_df = pd.DataFrame(diag_rows)
    model_df.to_csv(TABLES / "time_varying_confounder_adjusted_lagged_models.csv", index=False)
    diag_df.to_csv(TABLES / "time_varying_confounder_model_availability.csv", index=False)
    return model_df, diag_df


def write_reports(lavaan_avail: pd.DataFrame, tvc_model: pd.DataFrame, tvc_diag: pd.DataFrame) -> None:
    def md_table(df: pd.DataFrame, max_rows=30):
        d = df.head(max_rows).copy()
        cols = list(d.columns)
        rows = [[str(x) for x in row] for row in d.to_numpy()]
        widths = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c) for i, c in enumerate(cols)]
        def rline(vals):
            return "| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(vals)) + " |"
        return "\n".join([rline(cols), "| " + " | ".join("-" * w for w in widths) + " |", *[rline(r) for r in rows]])

    report = f"""# Ordinal WLSMV and Time-Varying Confounding Add-on

## Material Passport

- Input longitudinal table: `{LONG}`
- OAI source directory: `{OAI}`
- Output directory: `{OUT}`
- Python analysis: `code/build_tvc_lavaan_inputs.py`
- R/lavaan analysis: `code/run_lavaan_wlsmv_invariance.R`

## Lavaan WLSMV Inputs

Domain-wise complete-case ordinal item files were generated for baseline plus
12, 24, 36, 48, 60, 72, 84 and 96 months.

{md_table(lavaan_avail)}

## Time-Varying Confounder Data

Structural variables were assembled from OAI semi-quantitative X-ray files:
worst-knee KL grade, maximum JSN score, mJSW loss from baseline and any
structural progression. Medication and comorbidity variables came from
AllClinical annual/biennial records and were aligned to the CES-D/WOMAC waves.

### Lagged Modeling Availability

{md_table(tvc_diag)}

### Within-Person Lagged Models

The primary coefficient is standardized prior-visit WOMAC burden predicting
next-visit CES-D dimension after demeaning by participant. The adjusted model
adds time-varying KL/JSN/mJSW progression, analgesic/NSAID/glucocorticoid
medication, injections and comorbidity burden.

{md_table(tvc_model)}

## Interpretation Guardrails

- These models are sensitivity analyses for time-varying confounding, not proof
  of causal effects.
- Structural progression is only directly observed at imaging waves and was
  carried forward between imaging visits.
- Medication indicators are broad any-use variables derived from available OAI
  clinical fields, not dose-specific pharmacoepidemiologic exposure measures.
- Lavaan WLSMV results are written separately by the R script once completed.
"""
    (OUT / "README_ORDINAL_WLSMV_TVC.md").write_text(report, encoding="utf-8")


def write_excel(lavaan_avail, struct, clinical, long_tvc, tvc_model, tvc_diag):
    xlsx = TABLES / "ordinal_wlsmv_tvc_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        lavaan_avail.to_excel(writer, sheet_name="lavaan_inputs", index=False)
        struct.head(5000).to_excel(writer, sheet_name="structure_observed_head", index=False)
        clinical.head(5000).to_excel(writer, sheet_name="clinical_tvc_head", index=False)
        tvc_diag.to_excel(writer, sheet_name="tvc_availability", index=False)
        tvc_model.to_excel(writer, sheet_name="tvc_models", index=False)


def main() -> None:
    setup()
    log("Loading longitudinal CES-D/WOMAC table")
    long_df = load_long()
    log("Building lavaan ordinal item wide files")
    lavaan_avail = build_lavaan_item_wides(long_df)
    log("Building X-ray structural progression variables")
    struct = load_structure()
    log("Building medication/comorbidity time-varying variables")
    clinical = load_time_varying_clinical()
    log("Merging time-varying covariates into longitudinal table")
    long_tvc = merge_tvc(long_df, struct, clinical)
    log("Running time-varying confounder adjusted lagged models")
    tvc_model, tvc_diag = run_tvc_models(long_tvc)
    write_excel(lavaan_avail, struct, clinical, long_tvc, tvc_model, tvc_diag)
    write_reports(lavaan_avail, tvc_model, tvc_diag)
    manifest = {
        "input_longitudinal_table": str(LONG),
        "output_directory": str(OUT),
        "waves": WAVES,
        "image_waves": IMAGE_WAVES,
        "domains": DOMAINS,
        "domain_score_columns": DOMAIN_SCORE,
    }
    (OUT / "manifest_python.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log("Completed Python data build and TVC models")


if __name__ == "__main__":
    main()
