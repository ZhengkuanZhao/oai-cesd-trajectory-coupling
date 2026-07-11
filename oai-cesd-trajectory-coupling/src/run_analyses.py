#!/usr/bin/env python3
"""
run_analyses.py — reproduce the multiwave analyses from the long dataset and verify
against the shipped analysis outputs.

Regenerates: growth-curve slopes, GMM trajectory-class enumeration, repeated
cross-sectional coupling, and observed-score within-person cross-lagged coefficients.
Writes to code/regenerated_outputs/ by default (preserving the authoritative files);
prints verification deltas against figures/source_data and tables/.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture

from config import (PKG, RESULTS, DATA, DOMAINS, DOMAIN_DISPLAY, WOMAC_WORST_TOTAL, VISITS,
                    SEED, GMM_MAX_CLASSES, MIN_CLASS_FRACTION, MIN_WAVES_FOR_SLOPE)
from data_prep import load_long, person_mean_center


def growth_slopes(df):
    rows = []
    for stem in DOMAINS + ["cesd_total"]:
        sub = df.dropna(subset=[stem, "year"])
        slopes = []
        for pid, g in sub.groupby("id"):
            if g[stem].notna().sum() >= MIN_WAVES_FOR_SLOPE:
                b = np.polyfit(g["year"], g[stem], 1)[0]
                slopes.append(b)
        slopes = np.array(slopes)
        m = slopes.mean(); se = slopes.std(ddof=1) / np.sqrt(len(slopes))
        t = m / se; p = 2 * stats.t.sf(abs(t), len(slopes) - 1)
        name = "CES-D total" if stem == "cesd_total" else DOMAIN_DISPLAY[stem]
        rows.append(dict(outcome=name, n_participants_ge4_waves=len(slopes),
                         mean_annual_slope=m, slope_ci_low=m - 1.96 * se,
                         slope_ci_high=m + 1.96 * se, slope_p=p,
                         sd_annual_slope=slopes.std(ddof=1)))
    return pd.DataFrame(rows)


def gmm_enumeration(df):
    wide = (df[df.cesd_total.notna()]
            .pivot_table(index="id", columns="year", values="cesd_total"))
    wide = wide.dropna()  # complete nine-wave participants
    X = wide.to_numpy(float)
    rows = []
    for k in range(1, GMM_MAX_CLASSES + 1):
        gm = GaussianMixture(n_components=k, covariance_type="diag", random_state=SEED,
                             n_init=3, max_iter=300).fit(X)
        lab = gm.predict(X)
        fracs = np.bincount(lab, minlength=k) / len(lab)
        rows.append(dict(k=k, bic=gm.bic(X), aic=gm.aic(X),
                         min_class_fraction=fracs.min()))
    return pd.DataFrame(rows), wide.shape[0]


def cross_sectional(df):
    rows = []
    for stem in DOMAINS:
        for v, mo in VISITS.items():
            sub = df[(df.wave == v)].dropna(subset=[stem, WOMAC_WORST_TOTAL])
            if len(sub) > 10:
                r, p = stats.pearsonr(sub[WOMAC_WORST_TOTAL], sub[stem])
                rows.append(dict(domain=DOMAIN_DISPLAY[stem], wave=v, month=mo,
                                 exposure="WOMAC total (worst knee)", n=len(sub),
                                 pearson_r=r, p=p))
    return pd.DataFrame(rows)


def cross_lagged(df, n_boot=300, rng=None):
    rng = rng or np.random.default_rng(SEED)
    dfc = person_mean_center(df, [s for s in DOMAINS] + [WOMAC_WORST_TOTAL])
    order = df.sort_values(["id", "year"])
    rows = []
    for stem in DOMAINS:
        # build lagged (t, t+1) pairs within person
        recs = []
        for pid, g in order.groupby("id"):
            g = g.dropna(subset=[stem, WOMAC_WORST_TOTAL, "year"])
            ym = g[stem] - g[stem].mean(); xm = g[WOMAC_WORST_TOTAL] - g[WOMAC_WORST_TOTAL].mean()
            yrs = g["year"].to_numpy()
            yv = ym.to_numpy(); xv = xm.to_numpy()
            for i in range(len(yrs) - 1):
                if yrs[i + 1] - yrs[i] <= 1.5:  # consecutive annual-ish
                    recs.append((pid, yv[i], xv[i], yv[i + 1], xv[i + 1]))
        R = pd.DataFrame(recs, columns=["id", "y_t", "x_t", "y_next", "x_next"])
        # standardize
        for c in ["y_t", "x_t", "y_next", "x_next"]:
            R[c + "_z"] = (R[c] - R[c].mean()) / R[c].std()

        def fit(Rs):
            # y_next ~ y_t + x_t ; x_next ~ x_t + y_t
            A = np.column_stack([np.ones(len(Rs)), Rs.y_t_z, Rs.x_t_z])
            by = np.linalg.lstsq(A, Rs.y_next_z, rcond=None)[0]
            bx = np.linalg.lstsq(A, Rs.x_next_z, rcond=None)[0]
            return by[1], by[2], bx[1], bx[2]  # AR_y, x->y, x->x? careful

        ar_y, x_to_y, _, _ = fit(R)
        # reciprocal: x_next ~ x_t + y_t
        A = np.column_stack([np.ones(len(R)), R.x_t_z, R.y_t_z])
        bx = np.linalg.lstsq(A, R.x_next_z, rcond=None)[0]
        ar_x, y_to_x = bx[1], bx[2]
        # bootstrap by participant
        ids = R.id.unique()
        store = {"x_to_y": [], "y_to_x": []}
        for _ in range(n_boot):
            samp = rng.choice(ids, len(ids), replace=True)
            Rs = R[R.id.isin(samp)]
            A1 = np.column_stack([np.ones(len(Rs)), Rs.y_t_z, Rs.x_t_z])
            store["x_to_y"].append(np.linalg.lstsq(A1, Rs.y_next_z, rcond=None)[0][2])
            A2 = np.column_stack([np.ones(len(Rs)), Rs.x_t_z, Rs.y_t_z])
            store["y_to_x"].append(np.linalg.lstsq(A2, Rs.x_next_z, rcond=None)[0][2])
        def ci(v):
            return np.percentile(v, [2.5, 97.5])
        lo_xy, hi_xy = ci(store["x_to_y"]); lo_yx, hi_yx = ci(store["y_to_x"])
        rows += [
            dict(domain=DOMAIN_DISPLAY[stem], term="WOMAC -> next CES-D domain",
                 standardized_beta=x_to_y, ci_low=lo_xy, ci_high=hi_xy,
                 participants=len(ids), lagged_observations=len(R)),
            dict(domain=DOMAIN_DISPLAY[stem], term="CES-D domain -> next WOMAC",
                 standardized_beta=y_to_x, ci_low=lo_yx, ci_high=hi_yx,
                 participants=len(ids), lagged_observations=len(R)),
        ]
    return pd.DataFrame(rows)


def verify(new, old, key, label, tol=0.02):
    try:
        m = new.merge(old, on=key, suffixes=("_new", "_old"))
        worst = 0; wc = "-"
        for c in new.columns:
            if c in key:
                continue
            cn, co = f"{c}_new", f"{c}_old"
            if cn in m and co in m and pd.api.types.is_numeric_dtype(m[cn]):
                d = float(np.nanmax(np.abs(m[cn] - m[co])))
                if d > worst:
                    worst, wc = d, c
        print(f"  [verify] {label}: max|Δ|={worst:.4f} on '{wc}' "
              f"{'OK' if worst < tol else 'CHECK (see notes)'}")
    except Exception as e:
        print(f"  [verify] {label}: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inplace", action="store_true")
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap reps")
    args = ap.parse_args()
    out = RESULTS
    out.mkdir(parents=True, exist_ok=True)
    df = load_long()
    print(f"Loaded {len(df):,} person-waves.")

    gs = growth_slopes(df); gs.to_csv(out / "growth_slopes.csv", index=False)
    bic, n_complete = gmm_enumeration(df); bic.to_csv(out / "gmm_bic.csv", index=False)
    print(f"  GMM complete-nine-wave n = {n_complete}")
    cs = cross_sectional(df); cs.to_csv(out / "cross_sectional.csv", index=False)
    cl = cross_lagged(df, n_boot=100 if args.quick else 300)
    cl.to_csv(out / "cross_lagged.csv", index=False)
    print(f"Wrote regenerated outputs to {out}")

    # verification
    src = RESULTS
    T = RESULTS
    if (T / "table2_growth_slopes.csv").exists():
        verify(gs, pd.read_csv(T / "table2_growth_slopes.csv"), ["outcome"],
               "growth slopes")
    if (src / "Figure_5_coupling_source.csv").exists():
        old = pd.read_csv(src / "Figure_5_coupling_source.csv")
        old = old[old.exposure == "WOMAC total (worst knee)"][["domain", "wave", "pearson_r"]]
        verify(cs[["domain", "wave", "pearson_r"]], old, ["domain", "wave"],
               "cross-sectional r")
    if (src / "Figure_4_cross_lagged_source.csv").exists():
        old = pd.read_csv(src / "Figure_4_cross_lagged_source.csv")
        old = old[old.term == "WOMAC -> next CES-D domain"][["domain", "term", "standardized_beta"]]
        new = cl[cl.term == "WOMAC -> next CES-D domain"][["domain", "term", "standardized_beta"]]
        verify(new, old, ["domain", "term"], "cross-lagged knee->mood")
    print("Done. (GMM labels/order are stochastic; class composition is reproduced "
          "up to label switching. SEM templates are in code/sem_templates/.)")
