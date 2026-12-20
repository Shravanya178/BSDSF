"""End-to-end BSDSF pipeline on any dataset that follows the input schema.

    validate -> score (BSSV) -> measurement quality -> descriptives and contrasts
    -> context profile -> domain models -> calibration -> BDM -> matching (modes A, B, C)
    -> individual records, aggregates, sensitivity -> qualitative first pass -> figures

Every analysis states its population and its label: DESC descriptive, CONF confirmatory at
group level, EXPL exploratory, SENS sensitivity. Nothing here shows that an intervention works;
shortlists are candidates for human review.
"""
from __future__ import annotations
import hashlib, json, platform, shutil, subprocess, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from . import __version__
from . import bdm as BDM
from .bdm import Calibration, build_bdm, CONTEXT_PATTERNS, CONSTRUCT_PATTERNS, PATTERN_LABELS, DOMAINS
from .cohort import wilson, MIN_CELL
from .context import encode_context, exposure_labels
from .ikb import load_ikb
from .io import load_config, load_responses, validate_responses, ROOT, DEFAULT_CONFIG
from .matching import match, MODES, constraint_violations
from .psychometrics import cronbach_alpha, alpha_ci, item_total, alpha_if_deleted, CFA
from .scoring import bssv, code_items, CONSTRUCTS
from . import thematic

SEED = 20261220
NB = 2000  # bootstrap resamples


# ------------------------------------------------------------------ helpers
def holm(p):
    p = np.asarray(p, float); m = len(p); adj = np.full(m, np.nan)
    ok = ~np.isnan(p); idx = np.where(ok)[0]; o = idx[np.argsort(p[ok])]; run = 0; k = len(o)
    for r, i in enumerate(o):
        run = max(run, (k - r) * p[i]); adj[i] = min(1, run)
    return adj


def hedges_g(x, y):
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return (1 - 3 / (4 * (nx + ny) - 9)) * (np.mean(x) - np.mean(y)) / sp


def spearman_ci(x, y):
    m = pd.concat([x, y], axis=1).dropna()
    r = stats.spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic; z = np.arctanh(r); se = 1.06 / np.sqrt(len(m) - 3)
    return r, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), len(m)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def groups_of(d, group_col):
    """('All', d) plus each group with at least MIN_CELL respondents; smaller groups are not reported."""
    out = [("All", d)]
    if group_col:
        for g, sub in d.groupby(group_col, dropna=True):
            if len(sub) >= MIN_CELL:
                out.append((str(g), sub))
    return out


# ------------------------------------------------------------------ empirical layer
def empirical(df, cfg, out: Path, group_col=None, cluster_col=None, run_r=True, rng=None) -> tuple[pd.DataFrame, dict]:
    rng = rng or np.random.default_rng(SEED)
    out.mkdir(parents=True, exist_ok=True)
    X = code_items(df, cfg); sc = bssv(df, cfg); cx = encode_context(df, cfg)
    keep = list(dict.fromkeys(["respondent_id"] + [c for c in (group_col, cluster_col) if c]))
    d = pd.concat([df[keep].reset_index(drop=True), sc.reset_index(drop=True), cx.reset_index(drop=True),
                   X.reset_index(drop=True)], axis=1)
    S = {k: f"S_{k}" for k in CONSTRUCTS}
    R = {"n": int(len(d))}
    lo_, hi_ = cfg["scale"]["min"], cfg["scale"]["max"]

    # item analysis and reliability (DESC)
    rows = []
    for k in CONSTRUCTS:
        its = cfg["constructs"][k]["items"]
        it = item_total(X[its]) if len(its) > 2 else pd.Series({c: X[its].dropna().corr().iloc[0, 1] for c in its})
        aid = alpha_if_deleted(X[its]) if len(its) > 2 else pd.Series({c: np.nan for c in its})
        for q in its:
            x = X[q].dropna()
            rows.append(dict(construct=k, item=q, n=len(x), mean=x.mean(), sd=x.std(), skew=stats.skew(x), median=x.median(),
                             pct_floor=100 * (x == lo_).mean(), pct_ceiling=100 * (x == hi_).mean(),
                             corrected_item_total_r=it[q], alpha_if_deleted=aid[q]))
    pd.DataFrame(rows).to_csv(out / "E01_item_analysis.csv", index=False)
    rel = []
    for k in CONSTRUCTS:
        its = cfg["constructs"][k]["items"]; a_lo, a_hi = alpha_ci(X[its], n_boot=NB, seed=SEED)
        r2 = X[its].dropna().corr().iloc[0, 1] if len(its) == 2 else np.nan
        rel.append(dict(construct=k, n_items=len(its), n_complete=int(X[its].dropna().shape[0]), alpha=cronbach_alpha(X[its]),
                        alpha_ci_low=a_lo, alpha_ci_high=a_hi,
                        spearman_brown_2item=(2 * r2 / (1 + r2)) if len(its) == 2 else np.nan))
    rel = pd.DataFrame(rel)

    # ML CFA (approximation for ordinal items; WLSMV in R is the reference estimator)
    model = {k: cfg["constructs"][k]["items"] for k in CONSTRUCTS}
    cfa_dir = out / "cfa"; cfa_dir.mkdir(exist_ok=True)
    try:
        cfa = CFA(model).fit(X)
        pd.DataFrame([cfa.fit_table()]).to_csv(cfa_dir / "cfa_ml_fit.csv", index=False)
        cfa.std_loadings().to_csv(cfa_dir / "cfa_ml_loadings.csv", index=False)
        cfa.factor_correlations().to_csv(cfa_dir / "cfa_ml_factor_correlations.csv")
        cfa.htmt(X).to_csv(cfa_dir / "cfa_ml_htmt.csv")
        cfa.modification_hints().to_csv(cfa_dir / "cfa_ml_largest_residuals.csv", index=False)
        om = cfa.reliability()
        rel["omega_ml_cfa"] = rel.construct.map(om["omega"]); rel["AVE_ml_cfa"] = rel.construct.map(om["AVE"])
        R["cfa_ml"] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in cfa.fit_table().items()}
    except Exception as e:  # noqa: BLE001 - CFA failure must not stop the framework
        R["cfa_ml"] = {"error": str(e)}
    rel.to_csv(out / "E02_reliability.csv", index=False)
    X.to_csv(cfa_dir / "items_for_cfa.csv", index=False)
    rs = shutil.which("Rscript")
    if run_r and rs:
        p = subprocess.run([rs, str(ROOT / "R" / "cfa_lavaan.R"), str(cfa_dir / "items_for_cfa.csv"), str(cfa_dir)],
                           capture_output=True, text=True)
        R["cfa_wlsmv"] = "done" if p.returncode == 0 else f"R failed: {p.stderr[-500:]}"
    else:
        R["cfa_wlsmv"] = "skipped (Rscript not found or --no-r)"

    # construct descriptives (DESC), all and by group
    rows = []
    for g, sub in groups_of(d, group_col):
        for k in CONSTRUCTS:
            x = sub[S[k]].dropna().to_numpy()
            if len(x) < 2:
                continue
            t = stats.t.ppf(.975, len(x) - 1); se = x.std(ddof=1) / np.sqrt(len(x)); q1, q3 = np.percentile(x, [25, 75])
            rows.append(dict(group=g, construct=k, n=len(x), mean=x.mean(), sd=x.std(ddof=1), median=np.median(x), iqr=q3 - q1,
                             ci_low=x.mean() - t * se, ci_high=x.mean() + t * se,
                             N_normalised=(x.mean() - lo_) / (hi_ - lo_), G_gap=1 - (x.mean() - lo_) / (hi_ - lo_), skew=stats.skew(x)))
    desc = pd.DataFrame(rows); desc.to_csv(out / "E03_construct_descriptives.csv", index=False)
    R["construct_means_all"] = desc[desc.group == "All"].set_index("construct")["mean"].to_dict()

    # construct correlations (DESC): Spearman, Fisher CI with Bonett-Wright SE
    rows = []
    for i, a in enumerate(CONSTRUCTS):
        for b in CONSTRUCTS[i + 1:]:
            r, lo, hi, n = spearman_ci(d[S[a]], d[S[b]])
            rows.append(dict(a=a, b=b, n=n, spearman=r, ci_low=lo, ci_high=hi, pearson=d[S[a]].corr(d[S[b]])))
    pd.DataFrame(rows).to_csv(out / "E04_construct_correlations.csv", index=False)

    # within-person construct contrasts (CONF at group level), Holm within group
    pairs = {"W-B": ("W", "B"), "A-B": ("A", "B"), "SE-B": ("SE", "B"), "K-W": ("K", "W")}
    rows = []
    for g, sub in groups_of(d, group_col):
        for nm, (a, b) in pairs.items():
            diff = (sub[S[a]] - sub[S[b]]).dropna().to_numpy()
            if len(diff) < MIN_CELL:
                continue
            boots = [rng.choice(diff, len(diff)).mean() for _ in range(NB)]
            w = stats.wilcoxon(diff) if np.any(diff != 0) else None
            rows.append(dict(group=g, contrast=nm, n=len(diff), mean_diff=diff.mean(), ci_low=np.percentile(boots, 2.5),
                             ci_high=np.percentile(boots, 97.5), dz=diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan,
                             pct_a_above_b=100 * (diff > 0).mean(), pct_equal=100 * (diff == 0).mean(),
                             wilcoxon_p=w.pvalue if w else np.nan))
    con = pd.DataFrame(rows)
    con["wilcoxon_p_holm_within_group"] = con.groupby("group").wilcoxon_p.transform(lambda s: pd.Series(holm(s), index=s.index))
    con.to_csv(out / "E05_construct_contrasts.csv", index=False)

    # group comparison (CONF if pre-specified by the user; Holm over constructs within each pair)
    if group_col:
        gs = [g for g, _ in groups_of(d, group_col)[1:]]
        rows = []
        for i, ga in enumerate(gs):
            for gb in gs[i + 1:]:
                A_, B_ = d[d[group_col].astype(str) == ga], d[d[group_col].astype(str) == gb]
                for k in CONSTRUCTS:
                    x, y = A_[S[k]].dropna().to_numpy(), B_[S[k]].dropna().to_numpy()
                    gb_ = [hedges_g(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(NB)]
                    w = stats.ttest_ind(x, y, equal_var=False); bm = stats.brunnermunzel(x, y)
                    rows.append(dict(group_a=ga, group_b=gb, construct=k, n_a=len(x), n_b=len(y), mean_a=x.mean(), mean_b=y.mean(),
                                     diff=x.mean() - y.mean(), hedges_g=hedges_g(x, y), g_ci_low=np.percentile(gb_, 2.5),
                                     g_ci_high=np.percentile(gb_, 97.5), welch_p=w.pvalue, brunner_munzel_p=bm.pvalue))
        if rows:
            gc = pd.DataFrame(rows)
            gc["welch_p_holm"] = gc.groupby(["group_a", "group_b"]).welch_p.transform(lambda s: pd.Series(holm(s), index=s.index))
            gc.to_csv(out / "E06_group_comparison.csv", index=False)

    # context prevalence (DESC) with Wilson CIs and small-cell suppression
    acc = [c for c in cx if c.startswith("access_")]; ctl = [c for c in cx if c.startswith("control_")]
    bar = [c for c in cx if c.startswith("barriers_")]
    exp = [c for c in cx if c.startswith("exposure_") and c[9:].isdigit()]
    rule = {**{c: (lambda v: v <= BDM.ACCESS_CONSTRAINED, "constrained access (not available or difficult)") for c in acc},
            **{c: (lambda v: v <= BDM.CONTROL_CONSTRAINED, "low control (none or very little)") for c in ctl},
            **{c: (lambda v: v >= BDM.BARRIER_STRONG, "strong barrier (considerably or extremely)") for c in bar},
            **{c: (lambda v: v == 1, "source reported") for c in exp}}
    rows = []
    labels = exposure_labels(cfg)
    for g, sub in groups_of(d, group_col):
        for c, (f, lab) in rule.items():
            v = sub[c].dropna(); k_, n_ = int(f(v).sum()), len(v)
            lo, hi = wilson(k_, n_)
            small = 0 < k_ < MIN_CELL
            rows.append(dict(group=g, field=c, label=labels.get(c, c), indicator=lab, n=n_,
                             count=f"<{MIN_CELL}" if small else k_, pct=np.nan if (small or n_ == 0) else 100 * k_ / n_,
                             ci95_low=np.nan if small else 100 * lo, ci95_high=np.nan if small else 100 * hi))
    pd.DataFrame(rows).to_csv(out / "E07_context_prevalence.csv", index=False)

    # domain models (EXPL unless pre-registered): behaviour items of a domain on its context and the constructs
    import statsmodels.formula.api as smf
    for c in ["S_K", "S_A", "S_W", "S_SE"]:
        d[c + "_c"] = d[c] - d[c].mean()
    cov = "S_K_c + S_A_c + S_W_c + S_SE_c"
    rows, fits = [], {}
    for dom, m in DOMAINS.items():
        if not m["behaviour_items"]:
            continue
        y = f"beh_{dom}"; d[y] = X[m["behaviour_items"]].mean(axis=1)
        specs = {f"{dom}_constructs": f"{y} ~ {cov}", f"{dom}_context": f"{y} ~ {m['access']} + {m['control']} + {cov}"}
        for name, f_ in specs.items():
            sub = d.dropna(subset=[c.strip() for c in f_.replace("~", "+").split("+")])
            if len(sub) < 20:
                continue
            if cluster_col:
                mf = smf.ols(f_, sub).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(sub[cluster_col].fillna("unknown"))[0]})
            else:
                mf = smf.ols(f_, sub).fit(cov_type="HC3")
            fits[name] = dict(n=int(mf.nobs), r2=mf.rsquared, adj_r2=mf.rsquared_adj, se_type="cluster" if cluster_col else "HC3")
            for t in mf.params.index:
                if t == "Intercept":
                    continue
                ci = mf.conf_int().loc[t]
                rows.append(dict(model=name, term=t, b=mf.params[t], ci_low=ci[0], ci_high=ci[1], p=mf.pvalues[t], n=int(mf.nobs)))
    pd.DataFrame(rows).to_csv(out / "E08_domain_models.csv", index=False)
    json.dump(fits, open(out / "E08_domain_model_fit.json", "w"), indent=2, default=float)
    R["reliability_alpha"] = rel.set_index("construct")["alpha"].to_dict()
    d = d.drop(columns=[c for c in d if c.endswith("_c") and c.startswith("S_")])
    d.to_csv(out / "derived_respondent_level.csv", index=False)
    return d, R


# ------------------------------------------------------------------ framework layer
def context_cols(d):
    return [c for c in d.columns if c.startswith(("access_", "control_", "barriers_", "exposure_")) and c != "exposure_count"]


def run_modes(d, cal, ikb, order_by="spec"):
    out, cc = {}, context_cols(d)
    for _, row in d.iterrows():
        res = {}
        for mode, m in MODES.items():
            b = build_bdm(row, row[cc], cal, use_context=m["use_context"], context_triggers=m["context_triggers"])
            res[mode] = (b, match(b, ikb, screen=m["screen"], order_by=order_by))
        out[str(row["respondent_id"])] = res
    return out


def summarise(runs, ikb, d):
    ctxs = d.assign(respondent_id=d.respondent_id.astype(str)).set_index("respondent_id")[context_cols(d)]
    rows = []
    for rid, res in runs.items():
        rec = {"respondent_id": rid}
        for mode, (b, r) in res.items():
            sl = [x["id"] for x in r["shortlist"]]
            rec[f"{mode}_status"] = b["status"]; rec[f"{mode}_patterns"] = ";".join(b["pattern_codes"])
            rec[f"{mode}_shortlist"] = ";".join(sl); rec[f"{mode}_top1"] = sl[0] if sl else ""
            rec[f"{mode}_n_retained"] = len(r["shortlist"]) + len(r["also_retained"])
            rec[f"{mode}_empty"] = int(not sl)
            if mode == "A_score_only":
                rec["A_prereq_violations_in_shortlist"] = constraint_violations(r["shortlist"], ikb, ctxs.loc[rid].to_dict())
        rows.append(rec)
    return pd.DataFrame(rows)


def jacc(a, b):
    a, b = set(filter(None, str(a).split(";"))), set(filter(None, str(b).split(";")))
    return np.nan if not a and not b else len(a & b) / len(a | b)


def compare_modes(S):
    rows = [dict(mode=m, n=len(S), pct_empty_shortlist=100 * S[f"{m}_empty"].mean(),
                 pct_insufficient_information=100 * (S[f"{m}_status"] == "insufficient_information").mean(),
                 pct_no_pattern=100 * (S[f"{m}_status"] == "no_pattern_detected").mean(),
                 mean_retained=S[f"{m}_n_retained"].mean()) for m in MODES]
    pairs = []
    for a, b in [("A_score_only", "B_context_filtered"), ("B_context_filtered", "C_context_enriched"), ("A_score_only", "C_context_enriched")]:
        both = (S[f"{a}_empty"] == 0) & (S[f"{b}_empty"] == 0)
        pairs.append(dict(pair=f"{a} vs {b}", n_both_nonempty=int(both.sum()),
                          pct_same_top1_when_both_nonempty=100 * (S.loc[both, f"{a}_top1"] == S.loc[both, f"{b}_top1"]).mean() if both.any() else np.nan,
                          mean_jaccard_shortlists=S.apply(lambda r: jacc(r[f"{a}_shortlist"], r[f"{b}_shortlist"]), axis=1).mean(),
                          n_first_empty_second_not=int(((S[f"{a}_empty"] == 1) & (S[f"{b}_empty"] == 0)).sum()),
                          n_first_not_second_empty=int(((S[f"{a}_empty"] == 0) & (S[f"{b}_empty"] == 1)).sum())))
    viol = S["A_prereq_violations_in_shortlist"]
    extra = dict(A_respondents_with_shortlist=int((S.A_score_only_empty == 0).sum()),
                 A_respondents_with_at_least_one_prereq_violation=int((viol > 0).sum()),
                 A_total_prereq_violations=int(viol.sum()))
    return pd.DataFrame(rows), pd.DataFrame(pairs), extra


def frequencies(runs, ikb):
    names = {r["id"]: r["name"] for r in ikb}
    rows, rej = [], []
    n = len(runs)
    for mode in MODES:
        top, sl, ret, reasons = Counter(), Counter(), Counter(), Counter()
        for res in runs.values():
            _, r = res[mode]
            if r["shortlist"]:
                top[r["shortlist"][0]["id"]] += 1
            for x in r["shortlist"]:
                sl[x["id"]] += 1
            for x in r["also_retained"]:
                ret[x["id"]] += 1
            for x in r["rejected"]:
                for why in x["reasons"]:
                    key = ("addresses none of the detected patterns" if why.startswith("addresses none")
                           else "context requirement not met" if why.startswith("requirement") else why[:60])
                    reasons[(x["id"], key)] += 1
        for i in names:
            rows.append(dict(mode=mode, id=i, name=names[i], pct_top1=100 * top[i] / n, pct_in_shortlist=100 * sl[i] / n,
                             pct_also_retained=100 * ret[i] / n))
        for (i, k), c in reasons.items():
            rej.append(dict(mode=mode, id=i, reason=k, pct_of_respondents=100 * c / n))
    return pd.DataFrame(rows), pd.DataFrame(rej)


def pattern_prevalence(runs, d, group_col=None):
    rows = []
    for g, sub in groups_of(d.assign(respondent_id=d.respondent_id.astype(str)), group_col):
        b = [runs[i]["C_context_enriched"][0] for i in sub.respondent_id]
        for code in PATTERN_LABELS:
            k = sum(code in x["pattern_codes"] for x in b); lo, hi = wilson(k, len(b))
            rows.append(dict(group=g, n=len(b), pattern=code, label=PATTERN_LABELS[code],
                             kind="construct (indicative)" if code in CONSTRUCT_PATTERNS else "context",
                             pct=100 * k / len(b), ci95_low=100 * lo, ci95_high=100 * hi))
        for s, c in Counter(x["status"] for x in b).items():
            rows.append(dict(group=g, n=len(b), pattern=f"STATUS:{s}", label=s, kind="status", pct=100 * c / len(b)))
    return pd.DataFrame(rows)


def framework(d, cfg, out: Path, ikb_path=None, calibration=None, group_col=None, sensitivity=True,
              omega: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    ikb = load_ikb(ikb_path)
    if calibration:
        cal = Calibration.load(calibration); cal_source = f"loaded frozen calibration {calibration}"
    else:
        items = d[[c for k in CONSTRUCTS for c in cfg["constructs"][k]["items"]]]
        cal = Calibration.fit(items, d, cfg)
        cal.save(out / "calibration.json", "1.0-this-dataset", f"fitted on this dataset (n = {len(d)})")
        cal = Calibration.load(out / "calibration.json"); cal_source = "fitted on this dataset"
    runs = run_modes(d, cal, ikb)
    S = summarise(runs, ikb, d)
    if group_col:
        S = S.merge(d[["respondent_id", group_col]].astype({"respondent_id": str}), on="respondent_id", how="left")
    S.to_csv(out / "respondent_mode_summary.csv", index=False)
    with open(out / "individual_records.jsonl", "w") as fh:
        for rid, res in runs.items():
            fh.write(json.dumps({"respondent_id": rid, "calibration_version": cal.version,
                                 "modes": {m: {"bdm": b, "result": r} for m, (b, r) in res.items()}}, default=float) + "\n")
    pattern_prevalence(runs, d, group_col).to_csv(out / "pattern_prevalence.csv", index=False)
    t, pairs, extra = compare_modes(S)
    t.to_csv(out / "mode_comparison.csv", index=False); pairs.to_csv(out / "mode_pairs.csv", index=False)
    fr, rj = frequencies(runs, ikb)
    fr.to_csv(out / "intervention_frequency.csv", index=False); rj.to_csv(out / "rejection_reasons.csv", index=False)

    if sensitivity:  # each variant changes one rule and records what moves (SENS)
        sens, base = [], S.set_index("respondent_id")
        def record(label, S2):
            S2 = S2.set_index("respondent_id")
            for m in MODES:
                sens.append(dict(variant=label, mode=m, pct_empty=100 * S2[f"{m}_empty"].mean(),
                                 pct_top1_same_as_base=100 * (S2[f"{m}_top1"] == base[f"{m}_top1"]).mean(),
                                 mean_jaccard_vs_base=pd.Series([jacc(S2.loc[i, f"{m}_shortlist"], base.loc[i, f"{m}_shortlist"])
                                                                 for i in S2.index]).mean()))
        if omega:
            record("S1 reliability = omega instead of alpha", summarise(run_modes(d, cal.with_reliability(omega, "-omega"), ikb), ikb, d))
        record("S2 ordering by IKB evidence class", summarise(run_modes(d, cal, ikb, order_by="evidence_class"), ikb, d))
        old = (BDM.ACCESS_CONSTRAINED, BDM.BARRIER_STRONG, cal.z)
        try:
            BDM.ACCESS_CONSTRAINED = 0
            record("S3 access constraint only if 'Not available'", summarise(run_modes(d, cal, ikb), ikb, d))
            BDM.ACCESS_CONSTRAINED = old[0]; BDM.BARRIER_STRONG = 4
            record("S4 strong barrier only if 'Extremely'", summarise(run_modes(d, cal, ikb), ikb, d))
            BDM.BARRIER_STRONG = old[1]; cal.z = 1.645
            record("S5 flag criterion z = 1.645", summarise(run_modes(d, cal, ikb), ikb, d))
        finally:
            BDM.ACCESS_CONSTRAINED, BDM.BARRIER_STRONG, cal.z = old
        pd.DataFrame(sens).to_csv(out / "sensitivity.csv", index=False)
    summary = {"n": len(d), "calibration": cal_source, "calibration_version": cal.version,
               "mode_comparison": t.round(4).to_dict("records"), "mode_pairs": pairs.round(4).to_dict("records"), **extra}
    json.dump(summary, open(out / "framework_summary.json", "w"), indent=1, default=float)
    return summary


# ------------------------------------------------------------------ qualitative first pass
def qualitative(df, out: Path) -> dict | None:
    if "open_knowledge" not in df:
        return None
    out.mkdir(parents=True, exist_ok=True)
    fp = thematic.first_pass(df["open_knowledge"])
    thematic.codebook_table().to_csv(out / "codebook.csv", index=False)
    codes = [c for c in fp.columns if c != "n_themes"]
    prev = pd.DataFrame([dict(code=c, count=int(fp[c].sum()), n=len(fp), pct=100 * fp[c].mean()) for c in codes])
    prev.to_csv(out / "first_pass_prevalence_PRELIMINARY.csv", index=False)
    sheet = pd.DataFrame({"respondent_id": df["respondent_id"].astype(str), "text": df["open_knowledge"]})
    sheet["machine_suggested_codes"] = fp[codes].apply(lambda r: ";".join(c for c in codes if r[c]), axis=1)
    for c in ["coder1_codes", "coder2_codes", "agreed_codes", "notes"]:
        sheet[c] = ""
    sheet.to_csv(out / "human_coding_sheet.csv", index=False)
    return {"status": "preliminary keyword first pass; final codes need two independent human coders and per-category kappa"}


# ------------------------------------------------------------------ figures
def figures(emp: Path, fw: Path, out: Path, cfg) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    made = []
    lo_, hi_ = cfg["scale"]["min"], cfg["scale"]["max"]
    d = pd.read_csv(emp / "E03_construct_descriptives.csv")
    a = d[d.group == "All"].set_index("construct").loc[CONSTRUCTS]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    y = np.arange(len(CONSTRUCTS))
    ax.errorbar(a["mean"], y, xerr=[a["mean"] - a.ci_low, a.ci_high - a["mean"]], fmt="o", color="#2f5d8a", capsize=3)
    ax.set_yticks(y, [cfg["constructs"][k]["label"] for k in CONSTRUCTS]); ax.invert_yaxis()
    ax.set_xlim(lo_, hi_); ax.set_xlabel(f"Construct mean ({lo_} to {hi_}), 95% CI"); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "fig1_construct_means.png", dpi=200); plt.close(fig); made.append("fig1_construct_means.png")

    c = pd.read_csv(emp / "E07_context_prevalence.csv")
    c = c[(c.group == "All") & ~c.field.str.startswith("exposure_")].dropna(subset=["pct"])
    fig, ax = plt.subplots(figsize=(6.5, 0.25 * len(c) + 1))
    ax.barh(c.field, c.pct, xerr=[c.pct - c.ci95_low, c.ci95_high - c.pct], color="#7a9cc0", capsize=2)
    ax.invert_yaxis(); ax.set_xlabel("% of respondents (Wilson 95% CI)"); ax.set_xlim(0, 100); ax.grid(axis="x", alpha=.3)
    ax.set_title("Context constraints: low access, low control, strong barriers", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig2_context_constraints.png", dpi=200); plt.close(fig); made.append("fig2_context_constraints.png")

    p = pd.read_csv(fw / "pattern_prevalence.csv")
    p = p[(p.group == "All") & (p.kind != "status")]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.barh(p.pattern, p.pct, xerr=[p.pct - p.ci95_low, p.ci95_high - p.pct],
            color=["#2f5d8a" if k.startswith("construct") else "#c07a3a" for k in p.kind], capsize=2)
    ax.invert_yaxis(); ax.set_xlabel("% of respondents (mode C, 95% CI)"); ax.set_xlim(0, 100); ax.grid(axis="x", alpha=.3)
    ax.set_title("BDM patterns (blue: indicative construct patterns; orange: context)", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig3_bdm_patterns.png", dpi=200); plt.close(fig); made.append("fig3_bdm_patterns.png")

    m = pd.read_csv(fw / "mode_comparison.csv")
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    ax.barh(m["mode"], m.pct_empty_shortlist, color="#888888"); ax.invert_yaxis()
    ax.set_xlabel("% of respondents with no candidate returned"); ax.set_xlim(0, 100); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "fig4_mode_comparison.png", dpi=200); plt.close(fig); made.append("fig4_mode_comparison.png")
    return made


# ------------------------------------------------------------------ orchestration
def run(data, out, config=None, ikb_path=None, calibration=None, group_col=None, cluster_col=None,
        run_r=True, sensitivity=True, make_figures=True) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config)
    df = load_responses(data, cfg)
    rep = validate_responses(df, cfg)
    for c in (group_col, cluster_col):
        if c and c not in df:
            rep["errors"].append(f"column {c!r} given as group/cluster column is not in the data")
            rep["ok"] = False
    json.dump(rep, open(out / "00_validation_report.json", "w"), indent=2)
    if not rep["ok"]:
        raise ValueError("Input failed validation:\n  " + "\n  ".join(rep["errors"]))
    rng = np.random.default_rng(SEED)
    d, R = empirical(df, cfg, out / "empirical", group_col, cluster_col, run_r, rng)
    omega = None
    om_path = out / "empirical" / "cfa" / "cfa_wlsmv_omega_original5.csv"
    if om_path.exists():
        om = pd.read_csv(om_path).dropna()
        if len(om):
            omega = om.set_index("factor")["omega"].to_dict()
    fw = framework(d, cfg, out / "framework", ikb_path, calibration, group_col, sensitivity, omega)
    q = qualitative(df, out / "qualitative")
    figs = figures(out / "empirical", out / "framework", out / "figures", cfg) if make_figures else []
    import yaml as _y
    ikb_file = Path(ikb_path) if ikb_path else ROOT / "ikb" / "interventions.yaml"
    manifest = {
        "bsdsf_version": __version__, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_file": Path(data).name, "input_sha256": sha256(data),
        "config_file": str(Path(config).name if config else DEFAULT_CONFIG.name),
        "config_sha256": sha256(config or DEFAULT_CONFIG),
        "ikb_version": _y.safe_load(open(ikb_file)).get("ikb_version"), "ikb_sha256": sha256(ikb_file),
        "seed": SEED, "bootstrap_resamples": NB, "min_cell": MIN_CELL,
        "group_col": group_col, "cluster_col": cluster_col, "calibration": fw["calibration"],
        "python": platform.python_version(),
        "packages": {m: __import__(m).__version__ for m in ["numpy", "pandas", "scipy", "statsmodels", "sklearn", "matplotlib", "yaml"]},
    }
    json.dump(manifest, open(out / "00_run_manifest.json", "w"), indent=2)
    summary = {"validation": {k: rep[k] for k in ("n_rows", "warnings")}, "empirical": R, "framework": fw,
               "qualitative": q, "figures": figs}
    json.dump(summary, open(out / "summary.json", "w"), indent=2, default=float)
    return summary
