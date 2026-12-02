#!/usr/bin/env python
"""Write paper/numbers.tex: one \\newcommand per number the draft reports from an analysis.

Every value is read from the source CSVs of the stale-number list in PRISM_FIXES_REPORT_3.md section 6
(results/fixes3_*.csv, plus renal_before_after.csv) or from the saved model manifests
(models/prism_mgb_framec_full/*.json).  Nothing is typed in by hand, so rerunning this script after a
rerun of the analyses updates every number in paper/prism_jbhi_draft.tex.

Naming, deterministic: [analysis prefix] + [model] + organ + site + horizon + statistic, camel case,
horizons spelled out (LaTeX command names cannot hold digits).
  organs  Resp Coag Hep Cv Neuro Renal Mean     (lower-case first letter when the name starts with it)
  sites   Mgb Mimic Eicu                        horizons Six Twelve Eighteen TwentyFour Thirty SeventyTwo
  e.g.    \\cvEicuSixAuroc  = full-grid PRISM, cardiovascular, eICU-CRD, 6 h, AUROC
          \\pdEthosMgbMeanSix, ...Lo, ...Hi = paired AUROC difference PRISM minus ETHOS (benchmark rows)
Fixed rounding per statistic: AUROC, AUPRC and AUROC differences 3 dp; percentages 1 dp unless the name
ends in "Pct" with a whole-number source (stated per macro); fold ratios 1 dp, or 2 dp with suffix Fine;
counts with thousands separators.  Signed variants (suffix Sgn) carry an explicit + or -; reversed
differences (prefix fmp, lmp, ...) are the comparator minus PRISM, with the interval reversed accordingly.

Run: python scripts/make_numbers_tex.py [--out paper/numbers.tex]
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("PRISM_FIXES_RESULTS", REPO / "results"))   # env: reproduce_all.sh
MODELS = REPO / "models" / "prism_mgb_framec_full"
ORGANS = ["resp", "coag", "liver", "cardio", "cns", "renal"]
ON = dict(resp="Resp", coag="Coag", liver="Hep", cardio="Cv", cns="Neuro", renal="Renal", mean="Mean")
SN = dict(mgb="Mgb", mimic="Mimic", eicu="Eicu")
OWORD = dict(resp="respiratory", coag="coagulation", liver="hepatic", cardio="cardiovascular", cns="neurologic", renal="renal")
HN = {6: "Six", 12: "Twelve", 18: "Eighteen", 24: "TwentyFour", 30: "Thirty", 72: "SeventyTwo"}
FMS = ["ethos", "genhpf", "cehrbert", "cehrgpt", "delphi"]
MN = dict(prism="Prism", ethos="Ethos", ethos_hourleak="Ethoshl", prism_floorhr="Prismfh", prism249_lgbm_reg="Prismreg",
          medstab_official="Medstab", lab_baseline="Lab", cehrbert="Cehrbert", genhpf="Genhpf", prism249_lr="Prismlr",
          prism_full_bench="Prismfull", delphi="Delphi")

NUM: dict[str, tuple[str, str]] = {}
_LAST_SRC = [""]


def put(name: str, value: str, source: str) -> None:
    assert name.isalpha(), name
    # "same, <detail>" refers to the previous put(); numbers.tex is sorted by name, so resolve it here
    if source.startswith("same"):
        rest = source[4:].lstrip(", ")
        source = f"{_LAST_SRC[0]} [{rest}]" if rest else _LAST_SRC[0]
    else:
        _LAST_SRC[0] = source
    assert name not in NUM or NUM[name][0] == value, f"{name} defined twice with different values"
    NUM[name] = (value, source)


# ---------------------------------------------------------------- formatting (fixed rounding)
def num(x: float, d: int) -> str:
    s = f"{x:.{d}f}"
    if float(s) == 0:
        return f"{0:.{d}f}"
    return s if not s.startswith("-") else r"\ensuremath{-" + s[1:] + "}"


def sgn(x: float, d: int = 3) -> str:
    s = f"{x:+.{d}f}"
    return f"{0:.{d}f}" if float(s) == 0 else r"\ensuremath{" + s + "}"


def pct(x: float, d: int = 1) -> str:
    return num(100 * x, d)


def cnt(n: float, step: int = 1) -> str:
    return f"{int(round(n / step) * step):,}".replace(",", "{,}")


def cell(prefix: str, organ: str, site: str, h: int | str | None = None, stat: str = "") -> str:
    o = ON[organ]
    head = (prefix + o) if prefix else (o[0].lower() + o[1:])
    hz = "" if h is None else HN[int(str(h).rstrip("h"))]
    return head + SN[site] + hz + stat


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / name)


def one(df: pd.DataFrame, **kw) -> pd.Series:
    m = df
    for k, v in kw.items():
        m = m[m[k] == v]
    assert len(m) == 1, (kw, len(m))
    return m.iloc[0]


# ---------------------------------------------------------------- sources
FULL = rd("fixes3_full_metrics.csv")
BENCH = rd("fixes3_benchmark_metrics.csv")
PAIR = rd("fixes3_benchmark_paired.csv")
LAB = rd("fixes3_full_paired_lab.csv")
RULES, RULES_LAB, RULES_SI = rd("fixes3_enrichment_rules.csv"), rd("fixes3_enrichment_rules_lab.csv"), rd("fixes3_enrichment_rules_si.csv")
for d in (FULL, BENCH, LAB, PAIR):
    d["h"] = d.horizon.str.rstrip("h").astype(int)


def auroc(df: pd.DataFrame, model: str, site: str, organ: str, h: int, col: str = "auroc") -> float:
    d = df[(df.model == model) & (df.site == site) & (df.h == h)]
    if organ == "mean":
        assert set(d.organ) == set(ORGANS) and len(d) == 6, (model, site, h)
        return float(d[col].mean())
    return float(one(d, organ=organ)[col])


# ---------------------------------------------------------------- 1. features, cohort, benchmark rows
man = {p.stem: json.load(open(p)) for p in MODELS.glob("lgbm_*.json")}
nfeat = {k: len(v["feature_names"]) for k, v in man.items()}
SUFFIX = ("_last", "_hours_since", "_w24_min", "_w24_max", "_w24_mean", "_w24_n", "_delta_24h", "_delta_baseline", "_measured")
fn = man["lgbm_resp_6h"]["feature_names"]
put("nFeatures", str(max(nfeat.values())), "model manifests: feature count (non-cardiovascular)")
put("nFeaturesCv", str(min(v for k, v in nfeat.items() if "_cardio_" in k)), "model manifests: cardiovascular feature count")
put("nMeasureCols", str(sum(f.endswith(SUFFIX) for f in fn)), "model manifests: per-measure columns")
put("nOtherCols", str(max(nfeat.values()) - 4), "nFeatures minus the four single-measure columns")
assert len({v for k, v in nfeat.items() if "_cardio_" not in k}) == 1

coh = rd("fixes3_cohort.csv").set_index("site")
for s in SN:
    put(f"nPatients{SN[s]}", cnt(coh.at[s, "n_patients"]), "fixes3_cohort.csv n_patients")
    put(f"nStays{SN[s]}", cnt(coh.at[s, "n_stays"]), "fixes3_cohort.csv n_stays")
put("nTrainPatientsMgb", cnt(coh.at["mgb", "eval_subjects"]), "fixes3_cohort.csv eval_subjects (full-grid fit)")
put("ageMedianMin", f"{coh.age_median.min():.0f}", "fixes3_cohort.csv age_median, min over sites")
put("ageMedianMax", f"{coh.age_median.max():.0f}", "fixes3_cohort.csv age_median, max over sites")
put("malePctMin", pct(coh.male_frac.min(), 0), "fixes3_cohort.csv male_frac, min over sites")
put("malePctMax", pct(coh.male_frac.max(), 0), "fixes3_cohort.csv male_frac, max over sites")
br = rd("fixes3_benchmark_rows.csv").set_index("site")
for s in SN:
    put(f"nBenchRows{SN[s]}", cnt(br.at[s, "n_rows"]), "fixes3_benchmark_rows.csv n_rows")
    put(f"nBenchPatients{SN[s]}", cnt(br.at[s, "n_subjects"]), "fixes3_benchmark_rows.csv n_subjects")

ren = rd("renal_before_after.csv")
put("renalRateCreatSixPct", f"{one(ren, site='mgb', rule='creatinine_only', scope='all grid rows', horizon_h=6).positive_rate_pct:.2f}",
    "renal_before_after.csv creatinine_only, all grid rows, 6 h, % positive")
put("renalRateUrineSixPct", f"{one(ren, site='mgb', rule='prefix_archived', scope='all grid rows', horizon_h=6).positive_rate_pct:.1f}",
    "renal_before_after.csv prefix_archived (with urine output), all grid rows, 6 h, % positive")

cov = rd("fixes3_measure_coverage.csv")
for m, nm in (("gcs_total", "Gcs"), ("lactate", "Lactate"), ("pao2", "Paotwo"), ("temp_c", "Temp")):
    for s in SN:
        put(f"cov{nm}{SN[s]}", pct(one(cov, site=s, measure=m).coverage, 1), "fixes3_measure_coverage.csv coverage")

# ---------------------------------------------------------------- 2. full-grid PRISM performance
for s in SN:
    for o in ORGANS + ["mean"]:
        for h in (6, 18, 24, 72):
            put(cell("", o, s, h, "Auroc"), num(auroc(FULL, "prism", s, o, h), 3), "fixes3_full_metrics.csv prism auroc")
for s in SN:
    put(f"meanAuroc{SN[s]}SixFour", f"{auroc(FULL, 'prism', s, 'mean', 6):.4f}", "fixes3_full_metrics.csv prism mean auroc, 4 dp")
    put(f"meanAuroc{SN[s]}SeventyTwoFour", f"{auroc(FULL, 'prism', s, 'mean', 72):.4f}", "fixes3_full_metrics.csv prism mean auroc, 4 dp")
put("meanDecayMgb", num(auroc(FULL, "prism", "mgb", "mean", 6) - auroc(FULL, "prism", "mgb", "mean", 72), 3),
    "fixes3_full_metrics.csv mean auroc 6 h minus 72 h, MGB")
for o in ("cardio", "liver", "coag"):
    put(cell("rise", o, "eicu", None, "SixEighteen"), sgn(auroc(FULL, "prism", "eicu", o, 18) - auroc(FULL, "prism", "eicu", o, 6)),
        "fixes3_full_metrics.csv auroc 18 h minus 6 h")
P24 = FULL[(FULL.model == "prism") & (FULL.h == 24)]
for s in SN:
    d = P24[P24.site == s]
    put(f"auprcLift{SN[s]}", num(float(np.median(d.auprc / d.prevalence)), 1), "fixes3_full_metrics.csv median auprc/prevalence, 24 h")
    for col, nm in (("sens", "Sens"), ("spec", "Spec")):
        put(f"{nm.lower()}{SN[s]}Min", num(d[col].min(), 2), f"fixes3_full_metrics.csv {col}, 24 h, min over organs")
        put(f"{nm.lower()}{SN[s]}Max", num(d[col].max(), 2), f"fixes3_full_metrics.csv {col}, 24 h, max over organs")
# transfer gaps over the 6 organs x 12 horizons
pf = FULL[FULL.model == "prism"].pivot_table(index=["organ", "h"], columns="site", values="auroc")
for s in ("mimic", "eicu"):
    gap = pf["mgb"] - pf[s]
    put(f"gapMax{SN[s]}", num(gap.max(), 3), "fixes3_full_metrics.csv max over cells of MGB minus external auroc")
    put(f"gapRenalMax{SN[s]}", num(gap.loc["renal"].max(), 3), "same, renal only")
    put(f"aurocMin{SN[s]}", num(pf[s].min(), 3), "fixes3_full_metrics.csv lowest external auroc")
    # which cell: organ as a word, horizon in hours
    for nm, (o_, h_) in (("aurocMin", pf[s].idxmin()), ("gapMax", gap.idxmax())):
        put(f"{nm}{SN[s]}Organ", OWORD[o_], f"fixes3_full_metrics.csv organ of the {nm} cell")
        put(f"{nm}{SN[s]}Hours", str(int(h_)), f"fixes3_full_metrics.csv horizon of the {nm} cell")
    for h in (6, 72):
        put(f"gapMean{SN[s]}{HN[h]}", num(auroc(FULL, "prism", "mgb", "mean", h) - auroc(FULL, "prism", s, "mean", h), 3),
            "fixes3_full_metrics.csv mean auroc MGB minus external")
    put(cell("gap", "cardio", s, 6), num(gap.loc[("cardio", 6)], 3), "fixes3_full_metrics.csv cardiovascular 6 h MGB minus external")

# calibration
cal = rd("fixes3_calibration_summary.csv")
put("eceMgbMax", num(cal[(cal.site == "mgb") & (cal.arm == "oof")].ece.max(), 3), "fixes3_calibration_summary.csv oof ece, max")
lab_tr = cal[(cal.site != "mgb") & (cal.arm == "transported") & cal.organ.isin(["coag", "liver", "renal"])]
put("eceLabTransMin", num(lab_tr.ece.min(), 3), "fixes3_calibration_summary.csv transported ece, lab organs, min")
put("eceLabTransMax", num(lab_tr.ece.max(), 3), "fixes3_calibration_summary.csv transported ece, lab organs, max")
put("eceRefitMax", num(cal[cal.arm == "refit"].ece.max(), 4), "fixes3_calibration_summary.csv refit ece, max (4 dp)")
for o in ("cardio", "cns", "resp"):
    for s in ("mimic", "eicu"):
        r = one(cal, site=s, organ=o, arm="transported")
        put(cell("cal", o, s, None, "Pred"), pct(r.mean_pred), "fixes3_calibration_summary.csv transported mean_pred, %")
        put(cell("cal", o, s, None, "Obs"), pct(r.obs_rate), "fixes3_calibration_summary.csv obs_rate, %")

# early window, censoring, case mix
ew = rd("fixes3_early_window.csv")
for s in SN:
    put(f"earlyMeasured{SN[s]}", pct(one(ew, site=s, phase="first_24h", organ="cardio").frac_measured, 0), "fixes3_early_window.csv frac_measured, first 24 h")
    for ph, nm in (("first_24h", "First"), ("later", "Later")):
        put(cell("early", "cardio", s, 6, nm), num(one(ew, site=s, phase=ph, organ="cardio").auroc_6h, 3), "fixes3_early_window.csv auroc_6h")
cen = rd("fixes3_censoring.csv")
r = one(cen, site="mgb", organ="resp", horizon_h=72)
put("censRespMgbPrevObs", num(r.prev_observed_part, 3), "fixes3_censoring.csv prev_observed_part")
put("censRespMgbPrevFull", num(r.prev_fully_observed, 3), "fixes3_censoring.csv prev_fully_observed")
cm = cen.groupby(["site", "horizon_h"])[["auroc_observed_part", "auroc_fully_observed"]].mean()
for s in SN:
    for h in (24, 72):
        put(f"censMean{SN[s]}{HN[h]}", num(cm.loc[(s, h)].auroc_observed_part - cm.loc[(s, h)].auroc_fully_observed, 3),
            "fixes3_censoring.csv mean auroc, observed part minus fully observed")
put("censMeanMgbSeventyTwoObs", num(cm.loc[("mgb", 72)].auroc_observed_part, 3), "fixes3_censoring.csv mean auroc observed part")
put("censMeanMgbSeventyTwoFull", num(cm.loc[("mgb", 72)].auroc_fully_observed, 3), "fixes3_censoring.csv mean auroc fully observed")
for o in ("resp", "cardio", "cns"):
    put(cell("cens", o, "mgb", 72), num(-one(cen, site="mgb", organ=o, horizon_h=72).delta, 3), "fixes3_censoring.csv -delta")
c72 = [cm.loc[(s, 72)].auroc_observed_part - cm.loc[(s, 72)].auroc_fully_observed for s in SN]
put("censSeventyTwoMin", num(min(c72), 2), "fixes3_censoring.csv mean loss at 72 h, min over sites (2 dp)")
put("censSeventyTwoMax", num(max(c72), 2), "fixes3_censoring.csv mean loss at 72 h, max over sites (2 dp)")
mix = rd("fixes3_casemix.csv")
put("casemixNativePct", pct(mix.native_share.iloc[0], 0), "fixes3_casemix.csv native_share")
mm = mix.groupby(["sick_share", "organ"]).auroc.mean()
for o in ("cns", "liver"):
    for sh, nm in ((0.9, "Sick"), (0.2, "Healthy")):
        put(f"casemix{ON[o]}{nm}", num(mm.loc[(sh, o)], 3), "fixes3_casemix.csv mean auroc over resamples")
ev = (mix.n * mix.prevalence)[mix.organ == "liver"]
put("casemixHepEventsMin", cnt(ev.min()), "fixes3_casemix.csv hepatic events per resample, min")
put("casemixHepEventsMax", cnt(ev.max()), "fixes3_casemix.csv hepatic events per resample, max")

# ---------------------------------------------------------------- 3. ablations, single measure
sa = rd("fixes3_sofa_ablation.csv")
put("sofaAblMedian", num(sa.delta.abs().median(), 3), "fixes3_sofa_ablation.csv median |delta|")
put("sofaAblMax", num(sa.delta.abs().max(), 3), "fixes3_sofa_ablation.csv max |delta|")
put("sofaAblHelpNeuroEicuSix", num(-one(sa, site="eicu", organ="cns", horizon="6h").delta, 3), "fixes3_sofa_ablation.csv no-SOFA minus full")
put("sofaAblHurtCvEicuTwentyFour", num(one(sa, site="eicu", organ="cardio", horizon="24h").delta, 3), "fixes3_sofa_ablation.csv full minus no-SOFA")
for s in SN:
    for o in ORGANS + ["mean"]:
        for h in (6, 24):
            r = one(LAB, site=s, organ=o, h=h)
            put(cell("lab", o, s, h, "Auroc"), num(r.auroc_b, 3), "fixes3_full_paired_lab.csv auroc_b (single-measure LR)")
            put(cell("dl", o, s, h, "Sgn"), sgn(r.delta), "fixes3_full_paired_lab.csv PRISM minus single-measure")
            put(cell("dl", o, s, h, "LoSgn"), sgn(r.delta_lo), "same, lower bound")
            put(cell("dl", o, s, h, "HiSgn"), sgn(r.delta_hi), "same, upper bound")
            put(cell("lmp", o, s, h), num(-r.delta, 3), "fixes3_full_paired_lab.csv single-measure minus PRISM")
            put(cell("lmp", o, s, h, "Lo"), num(-r.delta_hi, 3), "same, lower bound")
            put(cell("lmp", o, s, h, "Hi"), num(-r.delta_lo, 3), "same, upper bound")
ln = LAB[LAB.organ.isin(["cardio", "cns", "resp"])]
put("labGainMgbMin", num(ln[ln.site == "mgb"].delta.min(), 2), "fixes3_full_paired_lab.csv PRISM minus single-measure, cv/neuro/resp, MGB, min")
put("labGainMgbMax", num(ln[ln.site == "mgb"].delta.max(), 2), "same, max")
put("labGainExtMin", num(ln[ln.site != "mgb"].delta.min(), 2), "same, external sites, min")
put("labGainExtMax", num(ln[ln.site != "mgb"].delta.max(), 2), "same, external sites, max")
put("labOrgansGainMgbMax", num(LAB[(LAB.site == "mgb") & LAB.organ.isin(["renal", "liver", "coag"])].delta.max(), 3),
    "fixes3_full_paired_lab.csv PRISM minus single-measure, renal/hepatic/coagulation, MGB, max")

pos = rd("fixes3_position_ablation.csv")
pos["h"] = pos.horizon.str.rstrip("h").astype(int)
for o, h in (("cardio", 6), ("mean", 6), ("cardio", 24)):
    r = one(pos, site="eicu", organ=o, h=h)
    put(cell("posImp", o, "eicu", h), num(-r.delta, 3), "fixes3_position_ablation.csv no-position minus full")
    put(cell("posImp", o, "eicu", h, "Sgn"), sgn(-r.delta), "same, signed")
    put(cell("posImp", o, "eicu", h, "Lo"), num(-r.delta_hi, 3), "same, lower bound")
    put(cell("posImp", o, "eicu", h, "Hi"), num(-r.delta_lo, 3), "same, upper bound")
    put(cell("pos", o, "eicu", h, "Full"), num(r.auroc_a, 3), "fixes3_position_ablation.csv auroc with the features")
    put(cell("pos", o, "eicu", h, "Without"), num(r.auroc_b, 3), "fixes3_position_ablation.csv auroc without them")
shap = rd("fixes3_shap_mgb.csv")
tot = shap.groupby("task").mean_abs_shap.sum()
posv = shap[shap.feature.isin(["hours_since_icu_admission", "n_obs_so_far"])].groupby("task").mean_abs_shap.sum()
put("shapPosShareMin", pct((posv / tot).min()), "fixes3_shap_mgb.csv position share of total |SHAP|, min over tasks")
put("shapPosShareMax", pct((posv / tot).max()), "same, max")
rk = shap[shap.feature == "hours_since_icu_admission"]["rank"]
put("shapHoursRankMin", str(int(rk.min())), "fixes3_shap_mgb.csv rank of hours since admission, best")
put("shapHoursRankMax", str(int(rk.max())), "same, worst")

# ---------------------------------------------------------------- 4. benchmark (retained rows, size-matched PRISM)
for m in ("prism", "ethos", "ethos_hourleak", "prism_floorhr", "medstab_official", "lab_baseline", "cehrbert", "prism_full_bench"):
    for s in SN:
        for h in (6, 24):
            put(cell("bench" + MN[m], "mean", s, h, "Auroc"), num(auroc(BENCH, m, s, "mean", h), 3), f"fixes3_benchmark_metrics.csv {m} mean auroc")
for m in ("prism", "ethos", "ethos_hourleak", "prism_floorhr"):
    for o in ("cardio", "cns"):
        for s in ("mgb", "eicu"):
            put(cell("bench" + MN[m], o, s, 6, "Auroc"), num(auroc(BENCH, m, s, o, 6), 3), f"fixes3_benchmark_metrics.csv {m} auroc")
for m in ("prism", "prism249_lgbm_reg", "prism_full_bench"):
    put(cell("bench" + MN[m], "mean", "mgb", 6, "Auprc"), num(auroc(BENCH, m, "mgb", "mean", 6, "auprc"), 3), f"fixes3_benchmark_metrics.csv {m} mean auprc")
put("cehrbertMeanMimicTwo", num(auroc(BENCH, "cehrbert", "mimic", "mean", 6), 2), "fixes3_benchmark_metrics.csv cehrbert mean auroc 6 h (2 dp)")
put("cehrbertMeanMgbTwo", num(auroc(BENCH, "cehrbert", "mgb", "mean", 6), 2), "same, MGB")
put("hourleakEthosMgbMeanSixDrop", num(auroc(BENCH, "ethos_hourleak", "mgb", "mean", 6) - auroc(BENCH, "ethos", "mgb", "mean", 6), 3),
    "fixes3_benchmark_metrics.csv ETHOS uncorrected minus corrected, mean 6 h, MGB")
asym = [auroc(BENCH, "prism", s, "mean", h) - auroc(BENCH, "prism_floorhr", s, "mean", h) for s in ("mgb", "mimic") for h in (6, 24)]
put("floorhrAsymMin", num(min(asym), 3), "fixes3_benchmark_metrics.csv PRISM minus floor-hour PRISM, mean, MGB and MIMIC-IV, min")
put("floorhrAsymMax", num(max(asym), 3), "same, max")
for s in SN:
    nb = 0
    for o in ORGANS:
        for h in (6, 24):
            p = auroc(BENCH, "prism", s, o, h)
            nb += p >= max(auroc(BENCH, f, s, o, h) for f in FMS)
    put(f"nBestPrism{SN[s]}", str(nb), "fixes3_benchmark_metrics.csv tasks where PRISM >= every foundation model")
for m, nm in (("prism249_lr", "Prismlr"), ("prism", "Prism"), ("lab_baseline", "Lab")):
    loss = [auroc(BENCH, m, "mgb", "mean", h) - auroc(BENCH, m, s, "mean", h) for s in ("mimic", "eicu") for h in (6, 24)]
    put(f"transfer{nm}Min", num(min(loss), 2), f"fixes3_benchmark_metrics.csv {m} mean auroc MGB minus external, min")
    put(f"transfer{nm}Max", num(max(loss), 2), "same, max")


def paired(prefix: str, fam: str, a: str, b: str, organ: str, site: str, h: int, reverse: bool = False) -> None:
    r = one(PAIR, family=fam, model_a=a, model_b=b, site=site, organ=organ, h=h)
    src = f"fixes3_benchmark_paired.csv {fam}: {a} minus {b}" + (" (reversed)" if reverse else "")
    d, lo, hi = (-r.delta, -r.delta_hi, -r.delta_lo) if reverse else (r.delta, r.delta_lo, r.delta_hi)
    base = cell(prefix, organ, site, h)
    put(base, num(d, 3), src)
    put(base + "Lo", num(lo, 3), src + ", lower bound")
    put(base + "Hi", num(hi, 3), src + ", upper bound")
    put(base + "Sgn", sgn(d), src + ", signed")
    put(base + "LoSgn", sgn(lo), src + ", lower bound, signed")
    put(base + "HiSgn", sgn(hi), src + ", upper bound, signed")


for s in SN:
    for h in (6, 24):
        paired("pdEthos", "benchmark", "prism", "ethos", "mean", s, h)
        paired("pdMedstab", "benchmark", "prism", "medstab_official", "mean", s, h)
        paired("pdLab", "lab", "prism", "lab_baseline", "mean", s, h)
        paired("pdRep", "representation", "prism249_lr", "ethos", "mean", s, h)
        paired("pdHead", "head", "prism", "prism249_lr", "mean", s, h)
        for o in ("cardio", "cns"):
            paired("pdEthos", "benchmark", "prism", "ethos", o, s, h)
            paired("fmpEthos", "benchmark", "prism", "ethos", o, s, h, reverse=True)
            paired("fmpGenhpf", "benchmark", "prism", "genhpf", o, s, h, reverse=True)
            paired("repEthosOver", "representation", "prism249_lr", "ethos", o, s, h, reverse=True)
            paired("pdHead", "head", "prism", "prism249_lr", o, s, h)
        paired("fmpGenhpf", "benchmark", "prism", "genhpf", "resp", s, h, reverse=True)   # SimCLR GenHPF: MGB resp 24 h

# ---------------------------------------------------------------- 5. enrichment
CMP = {"band": "subscore=1", "kdigo": "KDIGO creatinine", "sofa": "SOFA>=2"}


def enrich(df: pd.DataFrame, prefix: str, site: str, organ: str, cmp: str, arm: str, src: str, threshold: bool = False) -> None:
    c = one(df, site=site, organ=organ, arm="comparator", rule=CMP[cmp])
    m = one(df, site=site, organ=organ, arm=arm, rule="PRISM (MGB threshold)" if threshold else "PRISM (matched sensitivity)", comparator=CMP[cmp])
    tag = prefix + cmp.capitalize() + ON[organ] + SN[site]
    put(tag + "Fold", num(m.fold, 1), f"{src} fold, 1 dp")
    put(tag + "FoldFine", num(m.fold, 2), f"{src} fold, 2 dp")
    put(tag + "FoldLo", num(m.fold_lo, 1), f"{src} fold lower bound, 1 dp")
    put(tag + "FoldHi", num(m.fold_hi, 1), f"{src} fold upper bound, 1 dp")
    put(tag + "FoldLoFine", num(m.fold_lo, 2), f"{src} fold lower bound, 2 dp")
    put(tag + "FoldHiFine", num(m.fold_hi, 2), f"{src} fold upper bound, 2 dp")
    put(tag + "Prec", pct(m.precision), f"{src} PRISM precision, %")
    put(tag + "Rec", pct(m.recall), f"{src} PRISM recall, %")
    put(tag + "RecPct", pct(m.recall, 0), f"{src} PRISM recall, whole %")
    put(tag + "Flagged", cnt(m.n_flagged), f"{src} PRISM stays flagged")
    put(tag + "Nns", num(m.nns, 1), f"{src} PRISM patients screened per enrollee")
    put(tag + "NnsInt", num(m.nns, 0), f"{src} PRISM patients screened per enrollee, whole")
    put(tag + "NnsK", cnt(1000 * m.nns, 10), f"{src} PRISM screened per 1,000 events, nearest 10")
    put(tag + "NnsKH", cnt(1000 * m.nns, 100), f"{src} PRISM screened per 1,000 events, nearest 100")
    if not threshold:
        ctag = prefix + "Cmp" + cmp.capitalize() + ON[organ] + SN[site]
        put(ctag + "Prec", pct(c.precision), f"{src} comparator precision, %")
        put(ctag + "Rec", pct(c.recall), f"{src} comparator recall, %")
        put(ctag + "Flagged", cnt(c.n_flagged), f"{src} comparator stays flagged")
        put(ctag + "Stays", cnt(c.n_stays), f"{src} at-risk stays")
        put(ctag + "Nns", num(c.nns, 1), f"{src} comparator patients screened per enrollee")
        put(ctag + "NnsInt", num(c.nns, 0), f"{src} comparator patients screened per enrollee, whole")
        put(ctag + "NnsK", cnt(1000 * c.nns, 10), f"{src} comparator screened per 1,000 events, nearest 10")
        put(ctag + "NnsKH", cnt(1000 * c.nns, 100), f"{src} comparator screened per 1,000 events, nearest 100")


for o in ORGANS:
    enrich(RULES, "enr", "mgb", o, "sofa", "oof", "fixes3_enrichment_rules.csv")
    enrich(RULES, "enr", "mgb", o, "band", "oof", "fixes3_enrichment_rules.csv")
    enrich(RULES_LAB, "enrLab", "mgb", o, "band", "oof", "fixes3_enrichment_rules_lab.csv")
    for s in ("mimic", "eicu"):
        # also where the target is not attained: the text then reports PPV and sensitivity, not only the fold
        enrich(RULES, "enr", s, o, "band", "transported", "fixes3_enrichment_rules.csv")
        enrich(RULES_LAB, "enrLab", s, o, "band", "transported", "fixes3_enrichment_rules_lab.csv")
for s in SN:
    arm = "oof" if s == "mgb" else "transported"
    enrich(RULES, "enr", s, "renal", "kdigo", arm, "fixes3_enrichment_rules.csv")
    enrich(RULES_LAB, "enrLab", s, "renal", "kdigo", arm, "fixes3_enrichment_rules_lab.csv")
for s in ("mimic", "eicu"):
    for o in ("renal", "coag", "liver"):
        enrich(RULES, "enrMgbThr", s, o, "band", "transported", "fixes3_enrichment_rules.csv (MGB threshold)", threshold=True)
    put(f"enrCmpBandRenal{SN[s]}RecPlain", pct(one(RULES, site=s, organ="renal", arm="comparator", rule="subscore=1").recall),
        "fixes3_enrichment_rules.csv band recall at the external site, %")
for s, arm in (("mgb", "oof"), ("mimic", "transported")):
    for o in ("renal", "liver"):
        enrich(RULES_SI, "enrSi", s, o, "band", arm, "fixes3_enrichment_rules_si.csv")
    enrich(RULES_SI, "enrSi", s, "renal", "kdigo", arm, "fixes3_enrichment_rules_si.csv")
ref = RULES[(RULES.site == "mgb") & (RULES.arm == "reference")]
r = one(ref, organ="renal")
put("piFirstRenalMgb", pct(r.pi_first), "fixes3_enrichment_rules.csv pi_first, %")
put("piRandomRenalMgb", pct(r.pi_random), "fixes3_enrichment_rules.csv pi_random, %")
put("piRandomMinPct", pct(ref.pi_random.min(), 0), "fixes3_enrichment_rules.csv pi_random, min over organs, whole %")
put("piRandomMaxPct", pct(ref.pi_random.max(), 0), "fixes3_enrichment_rules.csv pi_random, max over organs, whole %")
for t, nm in (("0.3", "Pthree"), ("0.5", "Pfive"), ("0.7", "Pseven")):
    r = one(RULES, site="mgb", organ="renal", arm="oof", rule=f"PRISM P>{t}")
    put(f"thr{nm}RenalMgbFlagged", cnt(r.n_flagged), f"fixes3_enrichment_rules.csv PRISM P>{t} stays flagged")
    put(f"thr{nm}RenalMgbPrec", pct(r.precision), "same, precision %")
    put(f"thr{nm}RenalMgbRec", pct(r.recall), "same, recall %")
    put(f"thr{nm}RenalMgbNnsK", cnt(1000 * r.nns, 10), "same, screened per 1,000 events, nearest 10")

# suspected infection
rc = rd("fixes3_full_sepsis_row_counts.csv")
for s in ("mgb", "mimic"):
    a = one(rc, site=s, subset="all", organ="renal", horizon_h=24)
    b = one(rc, site=s, subset="sepsis", organ="renal", horizon_h=24)
    put(f"siRowShare{SN[s]}", pct(b.grid_rows / a.grid_rows, 0), "fixes3_full_sepsis_row_counts.csv si/all grid rows, whole %")
    put(f"siStayShare{SN[s]}", pct(b.grid_stays / a.grid_stays, 0), "fixes3_full_sepsis_row_counts.csv si/all grid stays, whole %")
si = rd("fixes3_si_auroc.csv")
si["h"] = si.horizon.str.rstrip("h").astype(int)
for s_ in ("mgb", "mimic"):
    for o in ORGANS:
        for h in (6, 24):
            r_si, r_all = one(si, site=s_, subset="si", organ=o, h=h), one(si, site=s_, subset="all", organ=o, h=h)
            put(cell("si", o, s_, h, "Auroc"), num(r_si.auroc, 3), "fixes3_si_auroc.csv si auroc")
            put(cell("siAll", o, s_, h, "Auroc"), num(r_all.auroc, 3), "fixes3_si_auroc.csv all-rows auroc (same file, same model)")
            put(cell("siDrop", o, s_, h), num(r_all.auroc - r_si.auroc, 3), "fixes3_si_auroc.csv all minus si auroc")

# lead time, context
lt = rd("fixes3_leadtime.csv")
for h in (24, 72):
    r = one(lt, site="mgb", horizon_h=h, organ="pooled")
    put(f"leadBeyond{HN[h]}Pct", pct(r.frac_ge12, 0), "fixes3_leadtime.csv pooled frac_ge12, whole %")
    put(f"leadWithin{HN[h]}Pct", pct(1 - r.frac_ge12, 0), "fixes3_leadtime.csv pooled 1 - frac_ge12, whole %")
    put(f"leadDay{HN[h]}Pct", pct(r.frac_ge24, 0), "fixes3_leadtime.csv pooled frac_ge24, whole %")
    for o in ORGANS:
        put(cell("lead", o, "mgb", h, "Pct"), pct(one(lt, site="mgb", horizon_h=h, organ=o).frac_ge12, 0), "fixes3_leadtime.csv frac_ge12, whole %")
ctx = rd("fixes3_token_density_summary.csv")
put("ctxEthosMgbMedTokens", cnt(one(ctx, model="ethos", site="mgb", stratum="all").n24_med), "fixes3_token_density_summary.csv n24_med")
put("ctxGenhpfMgbMedEvents", cnt(one(ctx, model="genhpf", site="mgb", stratum="all").n24_med), "fixes3_token_density_summary.csv n24_med")
for s in SN:
    put(f"ctxGenhpfShort{SN[s]}Pct", pct(one(ctx, model="genhpf", site=s, stratum="all").short24, 0), "fixes3_token_density_summary.csv short24, whole %")
td = rd("fixes3_token_density_delta.csv")
for h in (6, 24):
    for st, nm in (("short-full", "Excess"), ("full", "Full")):
        r = one(td, model="genhpf", site="mgb", family="window", organ="mean", horizon=f"{h}h", stratum=st)
        put(f"ctxGenhpf{nm}{HN[h]}", num(r.delta, 3), f"fixes3_token_density_delta.csv window {st}")
        put(f"ctxGenhpf{nm}{HN[h]}Lo", num(r.delta_lo, 3), "same, lower bound")
        put(f"ctxGenhpf{nm}{HN[h]}Hi", num(r.delta_hi, 3), "same, upper bound")
# Share of GenHPF's deficit at MGB due to the shorter window (the draft's "roughly a third").
#   ShareShort: on the short-window rows, excess margin / PRISM's margin there (mean over organs);
#               the frozen root gives 35% / 30%, the figure the sentence was written from.
#   ShareRows:  over all embedded MGB rows, per organ weighted by the short share of its rows,
#               sum(w * excess) / sum(w * short margin + (1 - w) * full margin), means over organs.
for h in (6, 24):
    g = lambda o, st: one(td, model="genhpf", site="mgb", family="window", organ=o, horizon=f"{h}h", stratum=st)
    put(f"ctxGenhpfShareShort{HN[h]}Pct", pct(g("mean", "short-full").delta / g("mean", "short").delta, 0),
        "fixes3_token_density_delta.csv window mean: (short-full) / short delta, whole %")
    nm_, dn_ = 0.0, 0.0
    for o in ORGANS:
        w = g(o, "short").n / (g(o, "short").n + g(o, "full").n)
        nm_ += w * g(o, "short-full").delta
        dn_ += w * g(o, "short").delta + (1 - w) * g(o, "full").delta
    put(f"ctxGenhpfShareRows{HN[h]}Pct", pct(nm_ / dn_, 0),
        "fixes3_token_density_delta.csv window per organ: row-weighted excess / row-weighted margin, whole %")

# hour-bin leak audit (hour_leak_audit.py): share of 6 h rows whose uncorrected cut saw a later event of the
# same clock hour, among positives and negatives.  EV names the event, the organ code the task.
hl = rd("fixes3_hour_leak_audit.csv")
EV = dict(vasopressor="Vaso", mbp="Mbp", gcs_total="Gcs")
for r in hl.itertuples():
    organ = r.task.split("_")[0]
    for col, st in (("share_pos", "PosPct"), ("share_neg", "NegPct")):
        put(cell("leak" + EV[r.event], organ, r.site, 6, st), pct(getattr(r, col), 1), f"fixes3_hour_leak_audit.csv {r.event} {col}, %")
    for col, st in (("k_pos", "PosK"), ("n_pos", "PosN"), ("k_neg", "NegK"), ("n_neg", "NegN")):
        put(cell("leak" + EV[r.event], organ, r.site, 6, st), cnt(getattr(r, col)), f"fixes3_hour_leak_audit.csv {r.event} {col}")


# ---------------------------------------------------------------- 7. rewrites (rewrites/*.tex), 2026-10-15
# IV-B: transfer gaps of the full-grid model, MGB minus external, over the 12 horizons
for s in ("mimic", "eicu"):
    gap = pf["mgb"] - pf[s]
    put(f"gapMedian{SN[s]}", num(gap.median(), 3), "fixes3_full_metrics.csv median over the 72 cells of MGB minus external auroc")
    put(f"gapNOverFive{SN[s]}", str(int((gap > 0.05).sum())), "fixes3_full_metrics.csv cells with MGB minus external auroc > 0.05")
    put(f"gapMin{SN[s]}", num(gap.min(), 3), "fixes3_full_metrics.csv min over cells of MGB minus external auroc")
    o_, h_ = gap.idxmin()
    put(f"gapMin{SN[s]}Organ", OWORD[o_], "fixes3_full_metrics.csv organ of the gapMin cell")
    put(f"gapMin{SN[s]}Hours", str(int(h_)), "fixes3_full_metrics.csv horizon of the gapMin cell")
    for o in ORGANS:
        put(cell("gapAvg", o, s), num(gap.loc[o].mean(), 3), "fixes3_full_metrics.csv mean over 12 horizons of MGB minus external auroc")
        put(cell("gapTop", o, s), num(gap.loc[o].max(), 3), "fixes3_full_metrics.csv max over 12 horizons of MGB minus external auroc")
put("nCellsPerSite", str(len(ORGANS) * 12), "design: 6 organs x 12 horizons")
put("nTasksPerSite", str(len(ORGANS) * 2), "design: 6 organs x 6 h, 24 h (benchmark)")
put("nMeasures", str(len({f[:-len(x)] for f in fn for x in SUFFIX if f.endswith(x)})), "model manifests: distinct clinical measures")
put("nExternalCells", str(2 * len(ORGANS) * 12), "design: 2 external sites x 6 organs x 12 horizons")
put("gapThresholdFive", "0.05", "design: threshold used for gapNOverFive")
# IV-C: SOFA ablation and single-measure counts
put("nSofaAblCells", str(len(sa)), "fixes3_sofa_ablation.csv cells")
put("nSofaAblSig", str(int((sa.q_bh < 0.05).sum())), "fixes3_sofa_ablation.csv cells with q < 0.05")
put("nSofaAblHurt", str(int(((sa.q_bh < 0.05) & (sa.delta > 0)).sum())), "fixes3_sofa_ablation.csv significant cells where removal lowers auroc")
put("nSofaAblHelp", str(int(((sa.q_bh < 0.05) & (sa.delta < 0)).sum())), "fixes3_sofa_ablation.csv significant cells where removal raises auroc")
put("sofaAblHelpRenalEicuTwentyFour", num(-one(sa, site="eicu", organ="renal", horizon="24h").delta, 3), "fixes3_sofa_ablation.csv no-SOFA minus full")
put("nSofaCols", str(sum(f.startswith("sofa_") or f == "n_organs_dysf_today" for f in fn)), "model manifests: SOFA-derived columns")
labo = LAB[LAB.organ.isin(["renal", "liver", "coag"])]
put("labOrgansGainMgbMin", num(labo[labo.site == "mgb"].delta.min(), 3), "fixes3_full_paired_lab.csv PRISM minus single-measure, renal/hepatic/coag, MGB, min")
put("labOrgansGainExtMin", num(labo[labo.site != "mgb"].delta.min(), 3), "same, external sites, min")
put("labOrgansGainExtMax", num(labo[labo.site != "mgb"].delta.max(), 3), "same, external sites, max")
LABO = LAB[LAB.organ != "mean"]
put("nLabCells", str(len(LABO)), "fixes3_full_paired_lab.csv organ cells (3 sites x 6 organs x 6 h, 24 h)")
put("nLabSig", str(int(((LABO.q_bh < 0.05) & (LABO.delta > 0)).sum())), "fixes3_full_paired_lab.csv organ cells where PRISM is significantly better")
put("nLabCols", "4", "design: last value, 24 h change, hours since, measured flag")
# V-A finding 3: the full-grid model on the benchmark rows against the five FMs (point estimates)
FMS5 = ["ethos", "genhpf", "cehrbert", "cehrgpt", "delphi"]
MNAME_TEX = dict(ethos="ETHOS", genhpf="GenHPF", cehrbert="CEHR-BERT", cehrgpt="CEHR-GPT", delphi="Delphi-2M")
bm = BENCH[BENCH.h.isin([6, 24]) & (BENCH.organ != "mean")].pivot_table(index=["site", "organ", "h"], columns="model", values="auroc")
margin = bm["prism_full_bench"] - bm[FMS5].max(axis=1)
put("nBenchCellsAll", str(len(margin)), "fixes3_benchmark_metrics.csv site x organ x horizon cells")
put("nFullBeatsBestFm", str(int((margin > 0).sum())), "fixes3_benchmark_metrics.csv cells where prism_full_bench > every FM (point estimate)")
put("fullMinusBestFmMin", num(margin.min(), 3), "fixes3_benchmark_metrics.csv prism_full_bench minus best FM, min over cells")
for s in SN:
    for h in (6, 24):
        bf = BENCH[(BENCH.site == s) & (BENCH.h == h) & BENCH.model.isin(FMS5) & (BENCH.organ != "mean")].groupby("model").auroc.mean()
        put(f"bestFmMean{SN[s]}{HN[h]}Auroc", num(bf.max(), 3), "fixes3_benchmark_metrics.csv best FM mean auroc")
        put(f"bestFmMean{SN[s]}{HN[h]}Name", MNAME_TEX[bf.idxmax()], "fixes3_benchmark_metrics.csv best FM by mean auroc")
for o in ("cardio", "cns"):
    for h in (6, 24):
        put(cell("benchPrismfull", o, "eicu", h, "Auroc"), num(auroc(BENCH, "prism_full_bench", "eicu", o, h), 3), "fixes3_benchmark_metrics.csv prism_full_bench auroc")
        put(cell("bestFm", o, "eicu", h, "Auroc"), num(bm.loc[("eicu", o, h), FMS5].max(), 3), "fixes3_benchmark_metrics.csv best FM auroc")
# IV-D (size-matched, benchmark rows): transfer loss of the size-matched model
for s in ("mimic", "eicu"):
    put(cell("benchGap", "cardio", s, 6), num(auroc(BENCH, "prism", "mgb", "cardio", 6) - auroc(BENCH, "prism", s, "cardio", 6), 3),
        "fixes3_benchmark_metrics.csv size-matched prism, MGB minus external auroc")
# case mix (full-grid model)
mm_all = mix.groupby(["organ", "sick_share"]).auroc.mean().unstack()
rng_ = mm_all.max(axis=1) - mm_all.min(axis=1)
for o in ORGANS:
    put(f"casemix{ON[o]}Range", num(rng_[o], 3), "fixes3_casemix.csv max minus min of the per-share mean auroc")
put("casemixRangeMax", num(rng_.max(), 3), "fixes3_casemix.csv largest per-organ range")
put("casemixRangeMaxOrgan", OWORD[rng_.idxmax()], "fixes3_casemix.csv organ with the largest range")
hep = mix[mix.organ == "liver"].auroc
put("casemixHepRepMin", num(hep.min(), 3), "fixes3_casemix.csv hepatic auroc, min over the 15 resamples")
put("casemixHepRepMax", num(hep.max(), 3), "fixes3_casemix.csv hepatic auroc, max over the 15 resamples")
for v, nm in ((0.9, "High"), (0.5, "Mid"), (0.2, "Low")):
    put(f"casemixShare{nm}", pct(v, 0), "design: share of stays with total SOFA >= 2 at the first grid point, %")
put("casemixStays", cnt(1000), "design: stays per resampled cohort")
put("casemixReps", "five", "design: resamples per share")
# design constants used in the rewrites
put("bandPlateletsLo", "100", "design: platelet band lower bound, 10^3/uL"); put("bandPlateletsHi", "149", "design: platelet band upper bound")
put("bandBiliLo", "1.2", "design: bilirubin band lower bound, mg/dL"); put("bandBiliHi", "1.9", "design: bilirubin band upper bound")
put("bandCreatLo", "1.2", "design: creatinine band lower bound, mg/dL"); put("bandCreatHi", "1.9", "design: creatinine band upper bound")
put("nnsEvents", cnt(1000), "design: number of events for NNS per 1,000")

# 231-feature store refitted on the v2 benchmark rows (run_prism_features_lgbm{,_unshifted}.py, BENCH_ROOT=V)
st = rd("fixes3_store231_metrics.csv")
st = st[st.site == "mgb"]
for h in (6, 24):
    a_ = st[(st.model == "prism_features_lgbm") & (st.horizon == f"{h}h")]
    u_ = st[(st.model == "prism_features_lgbm_unshifted") & (st.horizon == f"{h}h")]
    put(f"storeAlignMeanMgb{HN[h]}Auroc", num(a_.auroc.mean(), 3), "fixes3_store231_metrics.csv aligned join, mean auroc")
    put(f"storeMisMeanMgb{HN[h]}Auroc", num(u_.auroc.mean(), 3), "fixes3_store231_metrics.csv misaligned join, mean auroc")
    put(f"storeInflMgb{HN[h]}", num(u_.auroc.mean() - a_.auroc.mean(), 3), "fixes3_store231_metrics.csv misaligned minus aligned mean auroc")
    put(f"storeMisMinMgb{HN[h]}Auroc", num(u_.auroc.min(), 3), "fixes3_store231_metrics.csv misaligned join, lowest organ auroc")
    put(f"storeAlignMeanMgb{HN[h]}Auprc", num(a_.auprc.mean(), 3), "fixes3_store231_metrics.csv aligned join, mean auprc")

# last-value audit of the 231-feature store against PRISM's features on the v2 benchmark rows (store231_lastvalue_audit.py)
la = rd("fixes3_store231_lastvalue_audit.csv")
for s_ in SN:
    r = one(la, site=s_, measure="pooled")
    put(f"storeLastAgree{SN[s_]}Pct", pct(r.agree_share, 1), "fixes3_store231_lastvalue_audit.csv pooled agree_share, %")
    put(f"storeLastPairs{SN[s_]}", cnt(r.n_both), "fixes3_store231_lastvalue_audit.csv row x measure pairs with both values")
    put(f"storeLookaheadOnly{SN[s_]}", cnt(r.n_lookahead_only), "fixes3_store231_lastvalue_audit.csv disagreements equal to a value in the next 6 h and none in the prior 24 h")
put("nStoreCols", "231", "run_prism_features_lgbm.py eicu_features.get_feature_columns; refit num_feature() = 231 (224 cardiovascular)")
put("nFmWord", "five", "design: foundation models benchmarked (ETHOS, GenHPF, CEHR-BERT, CEHR-GPT, Delphi-2M)")
put("nStoreLastMeasures", str(la[(la.site == "mgb") & (la.measure != "pooled")].measure.nunique()), "fixes3_store231_lastvalue_audit.csv measures compared")
put("nStaticCols", str(len([f for f in fn if f in ("age", "sex_male", "hours_since_icu_admission", "n_obs_so_far")])),
    "model manifests: age, sex_male, hours_since_icu_admission, n_obs_so_far")
put("nVasoCols", str(len([f for f in fn if f.startswith("vaso_")])), "model manifests: vasopressor columns")
put("nVentCols", str(len([f for f in fn if f == "mech_vent"])), "model manifests: ventilation columns")
put("nStatsPerMeasure", str(len(SUFFIX)), "model manifests: statistics per measure")
# the PRISM row of the model-inputs table must sum to the feature count
assert (int(NUM["nMeasureCols"][0]) + int(NUM["nStaticCols"][0]) + int(NUM["nSofaCols"][0]) + int(NUM["nVentCols"][0])
        + int(NUM["nVasoCols"][0])) == int(NUM["nFeatures"][0]) == int(NUM["nFeaturesCv"][0]) + int(NUM["nVasoCols"][0])

# full-grid PRISM vs each FM on the benchmark rows, paired bootstrap + BH within family x site
# (paired_delta_auroc_framec.py --families fullgrid)
fg = rd("fixes3_benchmark_paired_fullgrid.csv")
fgc = fg[fg.organ != "mean"]
put("nFullgridPairs", str(len(fgc)), "fixes3_benchmark_paired_fullgrid.csv cells x FMs")
put("nFullgridSig", str(int(((fgc.q_bh < 0.05) & (fgc.delta > 0)).sum())), "fixes3_benchmark_paired_fullgrid.csv full-grid PRISM significantly better (q < 0.05)")
put("nFullgridFmSig", str(int(((fgc.q_bh < 0.05) & (fgc.delta < 0)).sum())), "fixes3_benchmark_paired_fullgrid.csv an FM significantly better")
put("fullgridMaxQ", num(fgc.q_bh.max(), 3), "fixes3_benchmark_paired_fullgrid.csv largest BH q")
r = fgc.loc[fgc.delta.idxmin()]
put("fullgridMinDelta", num(r.delta, 3), "fixes3_benchmark_paired_fullgrid.csv smallest full-grid PRISM minus FM")
put("fullgridMinDeltaLo", num(r.delta_lo, 3), "same, lower bound"); put("fullgridMinDeltaHi", num(r.delta_hi, 3), "same, upper bound")
for s_ in SN:
    for h in (6, 24):
        r = one(fg, site=s_, model_b="ethos", organ="mean", horizon=f"{h}h")
        put(f"pfgEthosMean{SN[s_]}{HN[h]}", num(r.delta, 3), "fixes3_benchmark_paired_fullgrid.csv full-grid PRISM minus ETHOS, mean")
        put(f"pfgEthosMean{SN[s_]}{HN[h]}Lo", num(r.delta_lo, 3), "same, lower bound")
        put(f"pfgEthosMean{SN[s_]}{HN[h]}Hi", num(r.delta_hi, 3), "same, upper bound")

# Data Sources paragraph (cohort_data_sources.py on the full-grid view)
cds = rd("fixes3_cohort_data_sources.csv").set_index("site")
for s_ in SN:
    put(f"nGridPatients{SN[s_]}", cnt(cds.at[s_, "grid_patients"]), "fixes3_cohort_data_sources.csv grid_patients")
    put(f"nGridStays{SN[s_]}", cnt(cds.at[s_, "grid_stays"]), "fixes3_cohort_data_sources.csv grid_stays")
    put(f"nGridRows{SN[s_]}", cnt(coh.at[s_, "grid_points"]), "fixes3_cohort.csv grid_points")
    for col, nm in (("adm_sofa_median", "Median"), ("adm_sofa_q1", "QOne"), ("adm_sofa_q3", "QThree")):
        put(f"admSofa{nm}{SN[s_]}", f"{cds.at[s_, col]:.0f}", f"fixes3_cohort_data_sources.csv {col}")
    for o in ORGANS:
        put(cell("onset", o, s_, None, "Pct"), pct(cds.at[s_, f"onset_{o}"] / cds.at[s_, "grid_stays"], 1),
            "fixes3_cohort_data_sources.csv new-onset stays / grid stays, %")
        put(cell("dysAny", o, s_, None, "Pct"), pct(cds.at[s_, f"dysfunction_any_{o}"] / cds.at[s_, "grid_stays"], 1),
            "fixes3_cohort_data_sources.csv stays with sub-score >= 2 at any grid point / grid stays, %")
    put(f"paoEstPct{SN[s_]}", pct(cds.at[s_, "pao2_estimated_frac"], 1), "fixes3_cohort_data_sources.csv pao2_estimated_frac, %")
    put(f"fioDefaultPct{SN[s_]}", pct(cds.at[s_, "fio2_default_frac"], 1), "fixes3_cohort_data_sources.csv fio2_default_frac, %")
cv = (cds["onset_cardio"] / cds["grid_stays"])
put("onsetCvMinPct", pct(cv.min(), 1), "fixes3_cohort_data_sources.csv cardiovascular new-onset share, min over sites")
put("onsetCvMaxPct", pct(cv.max(), 1), "fixes3_cohort_data_sources.csv cardiovascular new-onset share, max over sites")
put("onsetCvMinSite", {"mgb": r"\MGB{}", "mimic": r"\MIMIC{}", "eicu": r"\EICU{}"}[cv.idxmin()], "site of onsetCvMinPct")
put("onsetCvMaxSite", {"mgb": r"\MGB{}", "mimic": r"\MIMIC{}", "eicu": r"\EICU{}"}[cv.idxmax()], "site of onsetCvMaxPct")

# position-feature ablation, full-grid model (v2): full minus no-position, all sites
pa = rd("fixes3_position_ablation.csv"); pa["h"] = pa.horizon.str.rstrip("h").astype(int)
for s_ in SN:
    for h in (6, 24):
        r = one(pa, site=s_, organ="mean", h=h)
        put(f"posGain{SN[s_]}{HN[h]}", num(r.delta, 3), "fixes3_position_ablation.csv mean auroc, with minus without the two features")
cells = pa[pa.organ != "mean"]
r = cells.loc[cells.delta.abs().idxmax()]
put("posMaxCellDelta", num(r.delta, 3), "fixes3_position_ablation.csv largest |with minus without| over cells")
put("posMaxCellOrgan", OWORD[r.organ], "organ of posMaxCellDelta"); put("posMaxCellSite", {"mgb": r"\MGB{}", "mimic": r"\MIMIC{}", "eicu": r"\EICU{}"}[r.site], "site of posMaxCellDelta")
put("posMaxCellHours", str(int(r.h)), "horizon of posMaxCellDelta")
put("posMeanAbsMax", num(pa[pa.organ == "mean"].delta.abs().max(), 3), "fixes3_position_ablation.csv largest |change| in mean auroc over sites x horizons")
put("nPosCells", str(len(cells)), "fixes3_position_ablation.csv cells")
put("nPosSigHelp", str(int(((cells.q_bh < 0.05) & (cells.delta > 0)).sum())), "cells where the features help significantly")
put("nPosSigHurt", str(int(((cells.q_bh < 0.05) & (cells.delta < 0)).sum())), "cells where the features hurt significantly")

# uncorrected-cut ETHOS vs the size-matched PRISM (paired_delta_auroc_framec.py --families hourleak), ETHOS minus PRISM
hl = rd("fixes3_benchmark_paired_hourleak.csv"); hl["h"] = hl.horizon.str.rstrip("h").astype(int)
for o in ("cardio", "cns"):
    for h in (6, 24):
        r = one(hl, site="mgb", organ=o, h=h)
        b_ = cell("hlEthos", o, "mgb", h)
        put(b_, num(-r.delta, 3), "fixes3_benchmark_paired_hourleak.csv uncorrected ETHOS minus size-matched PRISM")
        put(b_ + "Lo", num(-r.delta_hi, 3), "same, lower bound"); put(b_ + "Hi", num(-r.delta_lo, 3), "same, upper bound")
put("hlMaxQ", num(hl[(hl.site == "mgb") & hl.organ.isin(["cardio", "cns"])].q_bh.max(), 3), "fixes3_benchmark_paired_hourleak.csv largest q, MGB cardio/neuro")


def main(out: Path) -> None:
    lines = ["% Generated by scripts/make_numbers_tex.py from results/*.csv and the model manifests.",
             "% Do not edit by hand; rerun the script.  One macro per reported value; the comment gives its source.", ""]
    for k in sorted(NUM):
        v, src = NUM[k]
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}% {src}")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(NUM)} macros)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=REPO / "paper" / "numbers.tex")
    main(ap.parse_args().out)
