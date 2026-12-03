#!/usr/bin/env python
"""Markdown tables for PRISM_FIXES_REPORT_3.md.

Copies the result CSVs of the benchmark root (V, retained benchmark rows, v2 labels), of the
benchmark root with SimCLR GenHPF (FM, source of the benchmark metrics and paired differences the
manuscript reports) and of the full-grid view (F, full-grid models on full grids) to results/ with
a fixes3_ prefix, and writes results/report3_fragments.md.
Run: python scripts/prism_fixes3_report_tables.py [V] [F] [FM]
"""
from __future__ import annotations
import os
import shutil
import sys
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
V = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/nguyenha/bfm/mgb_bench_v2")
F = Path(sys.argv[2] if len(sys.argv) > 2 else "/data/nguyenha/bfm/mgb_bench_v2_full")
FM = Path(sys.argv[3] if len(sys.argv) > 3 else "/data/nguyenha/bfm/mgb_bench_v2_simclr")
RES = Path(os.environ.get("PRISM_FIXES_RESULTS", REPO / "results")); RES.mkdir(exist_ok=True)   # env: reproduce_all.sh
ORGANS = ["resp", "coag", "liver", "cardio", "cns", "renal"]
ONAME = dict(resp="Respiratory", coag="Coagulation", liver="Hepatic", cardio="Cardiovascular", cns="Neurologic", renal="Renal", mean="Mean")
SNAME = dict(mgb="MGB (OOF)", mimic="MIMIC-IV", eicu="eICU-CRD")
MNAME = dict(prism="PRISM (size-matched)", prism_full_bench="PRISM (full grid, reference)", prism249_lr="PRISM-features-LR",
             medstab_official="MEDS-Tab", ethos="ETHOS", genhpf="GenHPF", cehrbert="CEHR-BERT", cehrgpt="CEHR-GPT",
             delphi="Delphi-2M", bag_of_codes="Bag-of-codes", lab_baseline="Single-measure LR")
VNAME = {"baseline": "C1", "death_censored": "C2", "death_censored_excl_inconsistent": "C2x", "death_as_event": "C3",
         "observed_window": "C4", "onset_only": "C5", "resp_measured": "C6", "sepsis": "C7"}
f3 = lambda x: "n/a" if pd.isna(x) else f"{x:.3f}"
ci = lambda d, lo, hi: f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"

COPY = {FM: {"fm_benchmark_mgb_trained_full_metrics.csv": "fixes3_benchmark_metrics.csv",
             "paired_delta_auroc_framec_v2.csv": "fixes3_benchmark_paired.csv"},
        V: {"sepsis_primary/metrics.csv": "fixes3_benchmark_sepsis_metrics.csv",
            "sepsis_primary/paired_delta_auroc.csv": "fixes3_benchmark_sepsis_paired.csv",
            "token_density_delta_auroc.csv": "fixes3_token_density_delta.csv",
            "token_density_summary.csv": "fixes3_token_density_summary.csv",
            "hour_leak_audit.csv": "fixes3_hour_leak_audit.csv"},
        F: {"all_icu_secondary/metrics.csv": "fixes3_full_metrics.csv",
            "paired_delta_auroc_framec.csv": "fixes3_full_paired_lab.csv",
            "label_sensitivity/sensitivity_metrics.csv": "fixes3_sensitivity_metrics.csv",
            "label_sensitivity/stay_counts.csv": "fixes3_sensitivity_stay_counts.csv",
            "sepsis_primary/metrics.csv": "fixes3_full_sepsis_metrics.csv",
            "calibration_framec_summary.csv": "fixes3_calibration_summary.csv",
            "enrichment_framec_matched.csv": "fixes3_enrichment_sofa_matched.csv",
            "enrichment_framec_v2.csv": "fixes3_enrichment_rules.csv",
            "enrichment_framec_v2_lab_baseline.csv": "fixes3_enrichment_rules_lab.csv",
            "enrichment_framec_v2_si.csv": "fixes3_enrichment_rules_si.csv",
            "leadtime_framec.csv": "fixes3_leadtime.csv",
            "sofa_ablation_deltas.csv": "fixes3_sofa_ablation.csv",
            "paired_delta_auroc_position.csv": "fixes3_position_ablation.csv",
            "shap_framec_mgb.csv": "fixes3_shap_mgb.csv",
            "casemix_framec.csv": "fixes3_casemix.csv",
            "early_window_framec.csv": "fixes3_early_window.csv",
            "censoring_sensitivity_framec.csv": "fixes3_censoring.csv",
            "subgroup_si_metrics.csv": "fixes3_si_auroc.csv",
            "measure_coverage_framec.csv": "fixes3_measure_coverage.csv",
            "cohort_framec.csv": "fixes3_cohort.csv",
            "sepsis_primary/row_counts.csv": "fixes3_full_sepsis_row_counts.csv"}}
for root, files in COPY.items():
    for src, dst in files.items():
        if (root / "results" / src).exists():
            shutil.copy(root / "results" / src, RES / dst)
# benchmark rows (retained rows; the probes, MEDS-Tab and the size-matched PRISM are fitted on these)
pd.DataFrame([dict(site=site, n_rows=len(g), n_subjects=g.subject_id.nunique())
              for site in ("mgb", "mimic", "eicu")
              for g in [pd.read_parquet(V / "labels" / site / "labels_wide.parquet", columns=["subject_id", "sampled"]).query("sampled")]]
             ).to_csv(RES / "fixes3_benchmark_rows.csv", index=False)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


out = []
# ------------------------------------------------------------------ section 3: benchmark
B = pd.read_csv(RES / "fixes3_benchmark_metrics.csv")
P = pd.read_csv(RES / "fixes3_benchmark_paired.csv")
rows = []
for x in MNAME:
    r = [MNAME[x]]
    for s in SNAME:
        for h in ("6h", "24h"):
            d = B[(B.model == x) & (B.site == s) & (B.horizon == h)]
            r.append(f3(d.auroc.mean()) if len(d) == 6 else "n/a")
    for s in SNAME:
        for h in ("6h", "24h"):
            if x == "prism":
                r.append("ref")
                continue
            a, b = ("prism_full_bench", "prism") if x == "prism_full_bench" else ("prism", x)
            d = P[(P.model_a == a) & (P.model_b == b) & (P.site == s) & (P.horizon == h) & (P.organ == "mean")]
            r.append(ci(d.delta.iloc[0], d.delta_lo.iloc[0], d.delta_hi.iloc[0]) if len(d) else "n/a")
    rows.append(r)
cols = ["Model"] + [f"{SNAME[s]} {h}" for s in SNAME for h in ("6h", "24h")] + [f"Δ {SNAME[s]} {h}" for s in SNAME for h in ("6h", "24h")]
out.append("### Benchmark: mean AUROC over six organs, and paired mean ΔAUROC (PRISM size-matched minus model; for the reference row, full grid minus size-matched)\n\n"
           + md(pd.DataFrame(rows, columns=cols)) + "\n")
rows = []
for s in SNAME:
    for h in ("6h", "24h"):
        for o in ORGANS:
            r = [SNAME[s], h, ONAME[o]]
            for x in MNAME:
                d = B[(B.model == x) & (B.site == s) & (B.task == f"{o}_{h}")]
                r.append(f3(d.auroc.iloc[0]) if len(d) else "n/a")
            rows.append(r)
out.append("### Benchmark: per-task AUROC\n\n" + md(pd.DataFrame(rows, columns=["Site", "Horizon", "Organ"] + list(MNAME.values()))) + "\n")
d = P[(P.organ != "mean") & (P.q_bh < 0.05) & (P.delta < 0)]
rows = [[r.family, SNAME[r.site], MNAME.get(r.model_a, r.model_a), MNAME.get(r.model_b, r.model_b), ONAME[r.organ], r.horizon,
         f3(r.auroc_a), f3(r.auroc_b), ci(r.delta, r.delta_lo, r.delta_hi), f"{r.q_bh:.3f}"] for r in d.itertuples()]
out.append("### Benchmark: cells where the second model is significantly better (BH q < 0.05 within family)\n\n"
           + md(pd.DataFrame(rows, columns=["Family", "Site", "A", "B", "Organ", "Horizon", "AUROC A", "AUROC B", "Δ A−B [95% CI]", "q"])) + "\n")

# ------------------------------------------------------------------ section 4: C1-C7
S = pd.read_csv(RES / "fixes3_sensitivity_metrics.csv")
base = S[S.variant == "baseline"].set_index(["site", "organ", "horizon_h"])
rows = []
for v in VNAME:
    for site in SNAME:
        d = S[(S.variant == v) & (S.site == site)]
        if d.empty:
            continue
        r = [VNAME[v], SNAME[site]]
        for h in (6, 24, 48, 72):
            dd = d[d.horizon_h == h]
            b = base.loc[[(site, o, h) for o in dd.organ]]
            r += [f"{dd.auroc.mean():.3f} ({dd.auroc.mean() - b.auroc.mean():+.3f})"]
        dd = d[d.horizon_h == 24]
        r += [f"{dd.auprc.mean():.3f}", f"{int(d.n.sum()):,}", f"{int(d.n_pos.sum()):,}"]
        rows.append(r)
out.append("### C1 to C7: mean AUROC over organs (difference from C1 on the same organs), mean AUPRC at 24 h, totals over the 72 tasks (C6: 12 respiratory tasks)\n\n"
           + md(pd.DataFrame(rows, columns=["Variant", "Site", "AUROC 6 h", "AUROC 24 h", "AUROC 48 h", "AUROC 72 h", "AUPRC 24 h", "Σ at-risk n", "Σ positives"])) + "\n")
d = S[S.variant == "sepsis"]
rows = []
for site in SNAME:
    for o in ORGANS:
        dd = d[(d.site == site) & (d.organ == o)].set_index("horizon_h")
        r = [SNAME[site] + (" (treatment-table proxy)" if site == "eicu" else ""), ONAME[o]]
        for h in (6, 24, 72):
            x = dd.loc[h]
            r += [f"{f3(x.auroc)} [{f3(x.auroc_lo)}, {f3(x.auroc_hi)}]", f3(x.auprc), f"{int(x.n):,}", f"{int(x.n_pos):,}"]
        rows.append(r)
cols = ["Site", "Organ"] + [c for h in (6, 24, 72) for c in (f"AUROC {h} h [95% CI]", f"AUPRC {h} h", f"n {h} h", f"pos {h} h")]
out.append("### C7 sepsis subgroup, full-grid models on full grids\n\n" + md(pd.DataFrame(rows, columns=cols)) + "\n")

# ------------------------------------------------------------------ section 5: full-grid performance
M = pd.read_csv(RES / "fixes3_full_metrics.csv"); M = M[M.model == "prism"]; M["h"] = M.horizon.str[:-1].astype(int)
t = M.groupby(["h", "site"]).auroc.mean().unstack()[list(SNAME)].round(3)
t.columns = [SNAME[c] for c in t.columns]
out.append("### Full-grid PRISM: mean AUROC over organs by horizon\n\n" + md(t.reset_index().rename(columns={"h": "Horizon (h)"})) + "\n")
for s in SNAME:
    t = M[M.site == s].pivot(index="h", columns="organ", values="auroc")[ORGANS].round(3)
    t.columns = [ONAME[c] for c in t.columns]
    out.append(f"### Full-grid PRISM, {SNAME[s]}: AUROC by organ and horizon\n\n" + md(t.reset_index().rename(columns={"h": "Horizon (h)"})) + "\n")
L = pd.read_csv(RES / "fixes3_full_paired_lab.csv")
rows = [[SNAME[r.site], ONAME[r.organ], r.horizon, f3(r.auroc_a), f3(r.auroc_b), ci(r.delta, r.delta_lo, r.delta_hi),
         "" if pd.isna(r.q_bh) else f"{r.q_bh:.3f}"] for r in L.itertuples()]
out.append("### Full grid: PRISM minus single-measure LR\n\n"
           + md(pd.DataFrame(rows, columns=["Site", "Organ", "Horizon", "PRISM", "Single-measure", "Δ [95% CI]", "q"])) + "\n")
A = pd.read_csv(RES / "fixes3_sofa_ablation.csv")
rows = [[SNAME[r.site], ONAME[r.organ], r.horizon, f3(r.auroc_full), f3(r.auroc_no_sofa), ci(r.delta, r.delta_lo, r.delta_hi), f"{r.q_bh:.3f}"]
        for r in A.itertuples()]
out.append("### Full grid: SOFA-feature ablation (all features minus no-SOFA refit)\n\n"
           + md(pd.DataFrame(rows, columns=["Site", "Organ", "Horizon", "All features", "No SOFA features", "Δ [95% CI]", "q"])) + "\n")
Q = pd.read_csv(RES / "fixes3_position_ablation.csv")
rows = [[SNAME[r.site], ONAME[r.organ], r.horizon, f3(r.auroc_a), f3(r.auroc_b), ci(r.delta, r.delta_lo, r.delta_hi),
         "" if pd.isna(r.q_bh) else f"{r.q_bh:.3f}"] for r in Q.itertuples()]
out.append("### Full grid: position-feature ablation (with minus without)\n\n"
           + md(pd.DataFrame(rows, columns=["Site", "Organ", "Horizon", "With", "Without", "Δ [95% CI]", "q"])) + "\n")
E = pd.read_csv(RES / "fixes3_enrichment_rules.csv"); E = E[E.horizon_h == 24]
keep = E.rule.str.contains("matched sensitivity|MGB threshold") & E.comparator.isin(["SOFA>=2", "subscore=1", "KDIGO creatinine"]) | (E.arm == "comparator")
rows = [[SNAME[r.site], ONAME[r.organ], r.arm, r.rule, r.comparator if isinstance(r.comparator, str) else "", f"{int(r.n_flagged):,}",
         f"{100 * r.precision:.1f}%", f"{100 * r.recall:.1f}%", f"{r.nns:.1f}",
         "" if pd.isna(r.fold) else f"{r.fold:.2f} ({r.fold_lo:.2f}–{r.fold_hi:.2f})", "" if pd.isna(r.attained) else str(r.attained)]
        for r in E[keep & (E.arm != "refit")].itertuples()]
out.append("### Full grid: enrichment at 24 h against generic and organ-specific rules (stays)\n\n"
           + md(pd.DataFrame(rows, columns=["Site", "Organ", "Arm", "Rule", "Comparator", "Flagged", "PPV", "Sensitivity", "NNS", "Fold (95% CI)", "Sens. attained"])) + "\n")
(RES / "report3_fragments.md").write_text("\n".join(out))
print("wrote", RES / "report3_fragments.md")
