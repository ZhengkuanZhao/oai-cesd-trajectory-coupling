#!/usr/bin/env python3
"""
analysis_extended.py — additional, reviewer-oriented analyses on the EXISTING
multiwave OAI data (no new variables). Produces the statistics underlying the robustness
supplementary tables. Output CSVs use descriptive names; the mapping to the numbered
supplementary tables in the manuscript is:
NOTE: figure generation is intentionally NOT part of this analysis repo.

Contents
  class_enumeration_quality.csv      -> Supplementary Table S3A (GMM enumeration: BIC/AIC, entropy, min fraction)
  class_posterior_quality.csv        -> Supplementary Table S3B (APPA, OCC)
  class_membership_multinomial.csv   -> Supplementary Table S5  (multinomial RRR vs 'very low stable')
  attrition_baseline.csv             -> Supplementary Table S6A (completers vs non-completers)
  completion_logistic.csv            -> Supplementary Table S6B (nine-wave completion logistic)
  ipw_growth_slopes.csv              -> Supplementary Table S6C (inverse-probability-weighted slopes)
  within_person_contemporaneous.csv  -> Supplementary Table S7A (same-wave within-person coupling)
  cross_lagged_path_asymmetry.csv    -> Supplementary Table S7B (knee->mood vs mood->knee)
  pain_vs_function_coupling.csv      -> Supplementary Table S7C (WOMAC pain vs function)
  kl_effect_modification.csv         -> Supplementary Table S7D (KL>=2 effect modification)
  clinical_units_fdr.csv             -> Supplementary Table S8A (clinical-unit effects + FDR)
  fdr_all_paths.csv                  -> Supplementary Table S8B (BH-FDR, all primary paths)
  fig_trajectory_clusters_ge4.png    -> Supplementary Figure S2 (k-means clusters, >=4-wave sample)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture

from config import (PKG, DATA, RESULTS, DOMAINS, DOMAIN_DISPLAY,
                    WOMAC_WORST_TOTAL, SEED, GMM_MAX_CLASSES, MIN_WAVES_FOR_SLOPE)

SUP = RESULTS
RNG = np.random.default_rng(SEED)



def fp(p):
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")


def z(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / np.nanstd(a)


def logit_irls(X, y, max_iter=100, tol=1e-9):
    """binary logistic MLE via IRLS. X includes intercept. returns beta, se."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = np.clip(p * (1 - p), 1e-9, None)
        zad = eta + (y - p) / W
        XtW = X.T * W
        try:
            beta_new = np.linalg.solve(XtW @ X, XtW @ zad)
        except np.linalg.LinAlgError:
            beta_new = np.linalg.lstsq(XtW @ X, XtW @ zad, rcond=None)[0]
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    eta = np.clip(X @ beta, -30, 30); p = 1 / (1 + np.exp(-eta))
    W = np.clip(p * (1 - p), 1e-9, None)
    cov = np.linalg.inv((X.T * W) @ X)
    return beta, np.sqrt(np.diag(cov))


# ---------------------------------------------------------------- load data
long = pd.read_csv(DATA / "longitudinal_cesd_womac.csv", low_memory=False)
base = pd.read_csv(DATA / "baseline_covariates.csv", low_memory=False)
assign = pd.read_csv(DATA / "trajectory_class_assignments.csv")
wc = pd.read_csv(DATA / "participant_wave_counts.csv")


def kl_int(s):
    s = str(s)
    return int(s[0]) if s[:1] in list("01234") else np.nan


base["kl_r"] = base["V00XRKLR"].map(kl_int)
base["kl_l"] = base["V00XRKLL"].map(kl_int)
base["kl_max"] = base[["kl_r", "kl_l"]].max(axis=1)
base["kl_ge2"] = (base["kl_max"] >= 2).astype(float)
base["female"] = (base["P02SEX"].astype(str).str[0] == "2").astype(float)
base["age"] = pd.to_numeric(base["v00age"], errors="coerce")
base["bmi"] = pd.to_numeric(base["p01bmi"], errors="coerce")

# baseline worst-knee WOMAC + CES-D total
bl = long[long.wave == "V00"][["id", WOMAC_WORST_TOTAL, "womac_pain_worst",
                               "womac_function_worst", "cesd_total"] + DOMAINS]
bl = bl.rename(columns={WOMAC_WORST_TOTAL: "womac_bl", "cesd_total": "cesd_bl"})
B = base.merge(bl, on="id", how="left").merge(
    wc, on="id", how="left")
B["complete9"] = (B["complete_cesd_waves"] == 9).astype(float)
B["retain4"] = (B["complete_cesd_waves"] >= MIN_WAVES_FOR_SLOPE).astype(float)


# ============================================================ S7 + S8
def s7_s8():
    wide = (long[long.cesd_total.notna()]
            .pivot_table(index="id", columns="year", values="cesd_total").dropna())
    X = wide.to_numpy(float)
    recs = []
    for k in range(1, GMM_MAX_CLASSES + 1):
        gm = GaussianMixture(k, covariance_type="diag", random_state=SEED,
                             n_init=3, max_iter=300).fit(X)
        if k == 1:
            ent = 1.0; frac = 1.0
        else:
            P = np.clip(gm.predict_proba(X), 1e-12, 1)
            ent = 1 - (-(P * np.log(P)).sum()) / (len(X) * np.log(k))
            lab = gm.predict(X); frac = (np.bincount(lab, minlength=k) / len(lab)).min()
        recs.append(dict(k=k, bic=gm.bic(X), aic=gm.aic(X),
                         min_class_fraction=frac, relative_entropy=ent))
    bic = pd.DataFrame(recs)
    bic["bic"] = bic["bic"].round(1); bic["aic"] = bic["aic"].round(1)
    bic["min_class_fraction"] = bic["min_class_fraction"].round(3)
    bic["relative_entropy"] = bic["relative_entropy"].round(3)
    bic.columns = ["k (classes)", "BIC", "AIC", "Minimum class fraction", "Relative entropy"]
    bic.to_csv(SUP / "class_enumeration_quality.csv", index=False)

    # S8 APPA / OCC from shipped posterior_max
    rows = []
    n = len(assign)
    for c in sorted(assign.trajectory_class.unique()):
        sub = assign[assign.trajectory_class == c]
        appa = sub.posterior_max.mean()
        prev = len(sub) / n
        occ = (appa / (1 - appa)) / (prev / (1 - prev))
        rows.append(dict(Class=int(c), Label=sub.class_label.iloc[0], n=len(sub),
                         **{"%": round(100 * prev, 1), "APPA": round(appa, 3),
                            "OCC": round(occ, 1)}))
    pd.DataFrame(rows).to_csv(SUP / "class_posterior_quality.csv",
                              index=False)
    return ent


# ============================================================ S9 multinomial
def s9():
    d = B.merge(assign[["id", "trajectory_class"]], on="id", how="inner")
    preds = ["womac_bl", "kl_ge2", "age", "bmi", "female"]
    d = d.dropna(subset=preds + ["trajectory_class"])
    Xcont = ["womac_bl", "age", "bmi"]
    Xs = d[preds].copy()
    for c in Xcont:
        Xs[c] = z(Xs[c])
    X = Xs.to_numpy(float); yv = d["trajectory_class"].to_numpy(int)
    classes = np.array(sorted(np.unique(yv)))
    ref = classes[0]

    def fit_rrr(Xb, yb):
        clf = LogisticRegression(C=1e6, max_iter=6000, solver="lbfgs")
        clf.fit(Xb, yb)
        cl = list(clf.classes_)
        ri = cl.index(ref)
        return clf.coef_ - clf.coef_[ri], cl  # baseline-category coefs

    coef, cl = fit_rrr(X, yv)
    # participant bootstrap CIs
    boot = []
    ids = d.index.to_numpy()
    for _ in range(200):
        bi = RNG.choice(len(ids), len(ids), replace=True)
        try:
            cb, clb = fit_rrr(X[bi], yv[bi])
            if clb == cl:
                boot.append(cb)
        except Exception:
            pass
    boot = np.array(boot)
    lab = {1: "very low stable", 2: "low increasing", 3: "low declining",
           4: "mild increasing", 5: "elevated increasing"}
    pname = ["WOMAC total (per SD)", "Radiographic KOA (KL\u22652)",
             "Age (per SD)", "BMI (per SD)", "Female"]
    rows = []
    for ci, c in enumerate(cl):
        if c == ref:
            continue
        for pi, pn in enumerate(pname):
            rr = np.exp(coef[ci, pi])
            lo, hi = (np.exp(np.percentile(boot[:, ci, pi], [2.5, 97.5]))
                      if len(boot) else (np.nan, np.nan))
            rows.append(dict(**{"Class (vs very low stable)": f"{c}: {lab.get(c, c)}",
                                "Predictor": pn,
                                "RRR (95% CI)": f"{rr:.2f} ({lo:.2f}\u2013{hi:.2f})"}))
    pd.DataFrame(rows).to_csv(SUP / "class_membership_multinomial.csv",
                              index=False)
    return len(d)


# ============================================================ S10 attrition
def s10():
    preds = ["womac_bl", "cesd_bl", "kl_ge2", "age", "bmi", "female"]
    d = B.dropna(subset=preds + ["complete9"]).copy()
    # baseline comparison completers (9) vs not
    rows = []
    comp = d[d.complete9 == 1]; ncomp = d[d.complete9 == 0]
    def desc(col, lab, pct=False):
        if pct:
            a, b = comp[col].mean() * 100, ncomp[col].mean() * 100
            t, p = stats.ttest_ind(comp[col], ncomp[col], equal_var=False)
            return dict(Characteristic=lab, **{"Completers (9 waves)": f"{a:.1f}%",
                        "Non-completers": f"{b:.1f}%", "P": fp(p)})
        a, b = comp[col].mean(), ncomp[col].mean()
        sa, sb = comp[col].std(), ncomp[col].std()
        t, p = stats.ttest_ind(comp[col], ncomp[col], equal_var=False)
        return dict(Characteristic=lab, **{"Completers (9 waves)": f"{a:.1f} ({sa:.1f})",
                    "Non-completers": f"{b:.1f} ({sb:.1f})", "P": fp(p)})
    rows = [desc("age", "Age, years"), desc("bmi", "BMI, kg/m\u00b2"),
            desc("female", "Female", pct=True), desc("kl_ge2", "Radiographic KOA (KL\u22652)", pct=True),
            desc("womac_bl", "Baseline worst-knee WOMAC total"),
            desc("cesd_bl", "Baseline CES-D total")]
    pd.DataFrame(rows).to_csv(SUP / "attrition_baseline.csv", index=False)

    # completion logistic (odds ratios)
    Xs = d[preds].copy()
    for c in ["womac_bl", "cesd_bl", "age", "bmi"]:
        Xs[c] = z(Xs[c])
    X = np.column_stack([np.ones(len(Xs)), Xs.to_numpy(float)])
    beta, se = logit_irls(X, d["complete9"].to_numpy(float))
    names = ["Intercept", "WOMAC total (per SD)", "CES-D total (per SD)",
             "Radiographic KOA (KL\u22652)", "Age (per SD)", "BMI (per SD)", "Female"]
    rows = []
    for i in range(1, len(names)):
        orr = np.exp(beta[i]); lo = np.exp(beta[i] - 1.96 * se[i]); hi = np.exp(beta[i] + 1.96 * se[i])
        pz = 2 * stats.norm.sf(abs(beta[i] / se[i]))
        rows.append(dict(Predictor=names[i], **{"OR (95% CI)": f"{orr:.2f} ({lo:.2f}\u2013{hi:.2f})",
                                                 "P": fp(pz)}))
    pd.DataFrame(rows).to_csv(SUP / "completion_logistic.csv", index=False)
    return d


# ----- within-person pair construction (reused by several analyses) ---------
def build_pairs(domain, xcol):
    df = long.sort_values(["id", "year"]).dropna(subset=[domain, xcol, "year"])
    recs = []
    for pid, g in df.groupby("id"):
        ym = (g[domain] - g[domain].mean()).to_numpy()
        xm = (g[xcol] - g[xcol].mean()).to_numpy()
        yr = g["year"].to_numpy()
        for i in range(len(yr) - 1):
            if yr[i + 1] - yr[i] <= 1.5:
                recs.append((pid, ym[i], xm[i], ym[i + 1], xm[i + 1]))
    P = pd.DataFrame(recs, columns=["id", "y_t", "x_t", "y_next", "x_next"])
    return P


def lagged_beta(P, direction="x_to_y", standardize=True):
    Q = P.copy()
    if standardize:
        for c in ["y_t", "x_t", "y_next", "x_next"]:
            Q[c] = (Q[c] - Q[c].mean()) / Q[c].std()
    if direction == "x_to_y":
        A = np.column_stack([np.ones(len(Q)), Q.y_t, Q.x_t]); b = np.linalg.lstsq(A, Q.y_next, rcond=None)[0]
        return b[2]
    A = np.column_stack([np.ones(len(Q)), Q.x_t, Q.y_t]); b = np.linalg.lstsq(A, Q.x_next, rcond=None)[0]
    return b[2]


def boot_ci(P, fn, nboot=200):
    ids = P.id.unique(); gb = {i: P[P.id == i] for i in ids}
    vals = []
    for _ in range(nboot):
        samp = RNG.choice(ids, len(ids), replace=True)
        Qs = pd.concat([gb[i] for i in samp], ignore_index=True)
        vals.append(fn(Qs))
    return np.percentile(vals, [2.5, 97.5]), np.array(vals)


# ============================================================ S12 contemporaneous
def s12():
    rows = []
    for stem in DOMAINS:
        df = long.dropna(subset=[stem, WOMAC_WORST_TOTAL])
        yw = df[stem] - df.groupby("id")[stem].transform("mean")
        xw = df[WOMAC_WORST_TOTAL] - df.groupby("id")[WOMAC_WORST_TOTAL].transform("mean")
        yz, xz = z(yw), z(xw)
        # standardized slope = correlation (single predictor)
        bsl = np.corrcoef(xz, yz)[0, 1]
        # participant bootstrap
        tmp = pd.DataFrame({"id": df.id.values, "x": xz, "y": yz})
        ids = tmp.id.unique(); gb = {i: tmp[tmp.id == i] for i in ids}
        vals = []
        for _ in range(200):
            samp = RNG.choice(ids, len(ids), replace=True)
            Qs = pd.concat([gb[i] for i in samp], ignore_index=True)
            vals.append(np.corrcoef(Qs.x, Qs.y)[0, 1])
        lo, hi = np.percentile(vals, [2.5, 97.5])
        p = 2 * min((np.array(vals) <= 0).mean(), (np.array(vals) >= 0).mean())
        rows.append(dict(Domain=DOMAIN_DISPLAY[stem],
                         **{"Contemporaneous within-person \u03b2 (95% CI)":
                            f"{bsl:.3f} ({lo:.3f}\u2013{hi:.3f})", "P": fp(max(p, 1e-4))}))
    pd.DataFrame(rows).to_csv(SUP / "contemporaneous.csv", index=False)
    return rows


# ============================================================ S13 asymmetry + S14 pain/func + S15 KL + S16 clinical
def s13_s14_s15_s16():
    s13, s14, s15, s16 = [], [], [], []
    fdr_rows = []
    klmap = B.set_index("id")["kl_ge2"].to_dict()
    for stem in DOMAINS:
        P = build_pairs(stem, WOMAC_WORST_TOTAL)

        def diff_fn(Q):
            return lagged_beta(Q, "x_to_y") - lagged_beta(Q, "y_to_x")
        ky = lagged_beta(P, "x_to_y"); yk = lagged_beta(P, "y_to_x")
        (lo, hi), vals = boot_ci(P, diff_fn, 200)
        pdiff = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
        # bootstrap p-values for each direction (self-contained, no external table)
        _, vky = boot_ci(P, lambda Q: lagged_beta(Q, "x_to_y"), 200)
        _, vyk = boot_ci(P, lambda Q: lagged_beta(Q, "y_to_x"), 200)
        p_ky = 2 * min((vky <= 0).mean(), (vky >= 0).mean())
        p_yk = 2 * min((vyk <= 0).mean(), (vyk >= 0).mean())
        s13.append(dict(Domain=DOMAIN_DISPLAY[stem],
                        **{"Knee\u2192mood \u03b2": f"{ky:.3f}", "Mood\u2192knee \u03b2": f"{yk:.3f}",
                           "Difference (95% CI)": f"{ky-yk:+.3f} ({lo:+.3f}\u2013{hi:+.3f})",
                           "P": fp(max(pdiff, 1e-4))}))
        # S14 pain vs function knee->mood
        Pp = build_pairs(stem, "womac_pain_worst"); Pf = build_pairs(stem, "womac_function_worst")
        bp = lagged_beta(Pp, "x_to_y"); (lop, hip), _ = boot_ci(Pp, lambda Q: lagged_beta(Q, "x_to_y"), 150)
        bf = lagged_beta(Pf, "x_to_y"); (lof, hif), _ = boot_ci(Pf, lambda Q: lagged_beta(Q, "x_to_y"), 150)
        s14.append(dict(Domain=DOMAIN_DISPLAY[stem],
                        **{"Pain\u2192mood \u03b2 (95% CI)": f"{bp:.3f} ({lop:.3f}\u2013{hip:.3f})",
                           "Function\u2192mood \u03b2 (95% CI)": f"{bf:.3f} ({lof:.3f}\u2013{hif:.3f})"}))
        # S15 KL>=2 effect modification (knee->mood)
        P["kl"] = P.id.map(klmap)
        out = {}
        for grp, lab in [(0.0, "KL<2"), (1.0, "KL\u22652")]:
            Pg = P[P.kl == grp]
            if len(Pg) > 50:
                bg = lagged_beta(Pg, "x_to_y")
                (log_, hig_), _ = boot_ci(Pg, lambda Q: lagged_beta(Q, "x_to_y"), 150)
                out[lab] = f"{bg:.3f} ({log_:.3f}\u2013{hig_:.3f})"
            else:
                out[lab] = "\u2014"
        s15.append(dict(Domain=DOMAIN_DISPLAY[stem],
                        **{"KL<2 knee\u2192mood \u03b2 (95% CI)": out["KL<2"],
                           "KL\u22652 knee\u2192mood \u03b2 (95% CI)": out["KL\u22652"]}))
        # S16 clinical units (unstandardized knee->mood)
        A = np.column_stack([np.ones(len(P)), P.y_t, P.x_t])
        bun = np.linalg.lstsq(A, P.y_next, rcond=None)[0][2]  # CES-D points per WOMAC point
        sd_x = P.x_t.std()
        s16.append(dict(domain=DOMAIN_DISPLAY[stem], std_beta=ky,
                        per_1pt=bun, per_10pt=10 * bun, per_1sd=bun * sd_x, raw_p=p_ky))
        fdr_rows.append(dict(domain=DOMAIN_DISPLAY[stem], term="WOMAC -> next CES-D domain",
                             standardized_beta=ky, bootstrap_p=p_ky))
        fdr_rows.append(dict(domain=DOMAIN_DISPLAY[stem], term="CES-D domain -> next WOMAC",
                             standardized_beta=yk, bootstrap_p=p_yk))
    # FDR across the 4 knee->mood + 4 mood->knee primary tests
    prim = pd.DataFrame(fdr_rows).sort_values("bootstrap_p").reset_index(drop=True)
    m = len(prim); prim["rank"] = np.arange(1, m + 1)
    prim["q"] = (prim.bootstrap_p * m / prim["rank"]).clip(upper=1)
    prim["q"] = prim["q"][::-1].cummin()[::-1]
    qmap = {(r.domain, r.term): r.q for _, r in prim.iterrows()}
    s16df = pd.DataFrame(s16)
    s16df["FDR q (knee\u2192mood)"] = s16df.domain.map(
        lambda d: fp(qmap.get((d, "WOMAC -> next CES-D domain"), np.nan)))
    s16df["Standardized \u03b2"] = s16df.std_beta.round(3)
    s16df["\u0394 CES-D pts per +1 WOMAC pt"] = s16df.per_1pt.round(4)
    s16df["\u0394 per +10 WOMAC pts"] = s16df.per_10pt.round(3)
    s16df["\u0394 per +1 SD within-person WOMAC"] = s16df.per_1sd.round(3)
    s16df["Raw P"] = s16df.raw_p.map(fp)
    s16df = s16df[["domain", "Standardized \u03b2", "\u0394 CES-D pts per +1 WOMAC pt",
                   "\u0394 per +10 WOMAC pts", "\u0394 per +1 SD within-person WOMAC",
                   "Raw P", "FDR q (knee\u2192mood)"]].rename(columns={"domain": "Domain"})
    pd.DataFrame(s13).to_csv(SUP / "path_asymmetry.csv", index=False)
    pd.DataFrame(s14).to_csv(SUP / "pain_vs_function.csv", index=False)
    pd.DataFrame(s15).to_csv(SUP / "kl_effect_modification.csv", index=False)
    s16df.to_csv(SUP / "clinical_units_fdr.csv", index=False)
    prim2 = prim[["domain", "term", "standardized_beta", "bootstrap_p", "q"]].copy()
    prim2.columns = ["Domain", "Path", "Standardized \u03b2", "Raw P", "FDR q"]
    prim2["Standardized \u03b2"] = prim2["Standardized \u03b2"].round(3)
    prim2["Raw P"] = prim2["Raw P"].map(fp); prim2["FDR q"] = prim2["FDR q"].map(fp)
    prim2.to_csv(SUP / "fdr_all_paths.csv", index=False)
    return s13, s14, s15


# ============================================================ S11 IPW growth slopes
def s11():
    preds = ["womac_bl", "cesd_bl", "kl_ge2", "age", "bmi", "female"]
    d = B.dropna(subset=preds + ["retain4"]).copy()
    Xs = d[preds].copy()
    for c in ["womac_bl", "cesd_bl", "age", "bmi"]:
        Xs[c] = z(Xs[c])
    X = np.column_stack([np.ones(len(Xs)), Xs.to_numpy(float)])
    beta, _ = logit_irls(X, d["retain4"].to_numpy(float))
    eta = np.clip(X @ beta, -30, 30); phat = 1 / (1 + np.exp(-eta))
    pmarg = d["retain4"].mean()
    d["sw"] = np.where(d.retain4 == 1, pmarg / phat, 0.0)  # stabilized, retained only
    sw = dict(zip(d.id, d.sw))

    gs = pd.read_csv(DATA / "individual_growth_slopes.csv")
    rows = []
    for key, name in [("somatic", "Somatic symptoms"), ("depressed", "Depressed affect"),
                      ("positive_loss", "Loss of positive affect"),
                      ("interpersonal", "Interpersonal problems")]:
        sub = gs[gs.outcome_key == key].dropna(subset=["annual_linear_slope"]).copy()
        sub = sub[sub.n_waves >= MIN_WAVES_FOR_SLOPE]
        unw = sub.annual_linear_slope.mean()
        sub["w"] = sub.id.map(sw).fillna(0.0)
        sub = sub[sub.w > 0]
        wmean = np.average(sub.annual_linear_slope, weights=sub.w)
        # weighted bootstrap CI
        ids = sub.id.to_numpy(); vals = []
        for _ in range(300):
            bi = RNG.choice(len(ids), len(ids), replace=True)
            vals.append(np.average(sub.annual_linear_slope.to_numpy()[bi],
                                   weights=sub.w.to_numpy()[bi]))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        rows.append(dict(Outcome=name, **{"Unweighted mean slope": round(unw, 3),
                    "IPW mean slope (95% CI)": f"{wmean:.3f} ({lo:.3f}\u2013{hi:.3f})"}))
    pd.DataFrame(rows).to_csv(SUP / "ipw_growth_slopes.csv", index=False)
    return rows


if __name__ == "__main__":
    print("Extended analyses:")
    s7_s8(); print("  S7/S8 enumeration + posterior quality")
    n9 = s9(); print(f"  S9 multinomial membership (n={n9})")
    s10(); print("  S10 attrition + completion logistic")
    s11rows = s11(); print("  S11 IPW growth slopes")
    s12rows = s12(); print("  S12 contemporaneous coupling")
    s13, s14, s15 = s13_s14_s15_s16(); print("  S13-S16 asymmetry / pain-func / KL / clinical+FDR")
    print("All robustness analyses complete. Tables written to results/.")
