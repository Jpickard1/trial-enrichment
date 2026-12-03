# Reproducing the manuscript

This file explains how the results were produced, maps every figure, table and number in the
manuscript (`paper/main.tex`, `paper/supplement.tex`) to the code that generates it, and lists
every location outside the repository that the code names.

## 1. Environment

The pipeline, analyses and paper generators ran in one conda environment, `bench`:

| Package | Version |
|---|---|
| Python | 3.12.14 |
| numpy | 2.5.2 |
| pandas | 3.0.5 |
| polars | 1.43.2 |
| lightgbm | 4.7.0 |
| scikit-learn | 1.9.0 |
| scipy | 1.18.0 |
| matplotlib | 3.11.1 |
| pyarrow | 25.0.0 |

The foundation models run in their own environments (`ethos` 3.12, `cehr` 3.10, `delphi` 3.11,
`genhpf` 3.10, `medstab` 3.12); versions are in `requirements.txt`. `scripts/reproduce_all.sh`
also needs `unshare` (util-linux) and `strace` ≥ 5.3. The manuscript builds with TeX Live
(`latexmk`, `pdflatex`, `bibtex`).

## 2. Data roots

All intermediate data live outside the repository, in three roots built by the pipeline:

| Root | Original path | Contents |
|---|---|---|
| **V**, benchmark root | `/data/nguyenha/bfm/mgb_bench_v2` | harmonized tables, SOFA, labels, the shared benchmark rows, foundation-model embeddings and every benchmark model's predictions |
| **F**, full-grid view | `/data/nguyenha/bfm/mgb_bench_v2_full` | every grid point at every site and the full-grid model's predictions; all analyses except the foundation-model comparison |
| **FM** | `/data/nguyenha/bfm/mgb_bench_v2_simclr` | V, with `embeddings/genhpf` pointing at the SimCLR GenHPF embeddings used in the paper |

A fourth, frozen root (`/data/nguyenha/bfm/mgb_bench`, `OLD_BENCH_ROOT`) holds the harmonized MGB
and MIMIC-IV tables and the MEDS event streams that V links to.

## 3. Pipeline

Run from `pipeline/` unless stated. Each step reads and writes under `BENCH_ROOT`.

| Step | Code | Output |
|---|---|---|
| 1. Harmonize each site to one schema | `convert_mgb.py`, `convert_mimic.py`, `convert_eicu.py`, `filter_min_age.py`; schema in `schema.py` | `harmonized/<site>/` |
| 2. SOFA sub-scores on the 6-hour grid (worst value in the preceding 24 h) | `sofa6h.py <site>` | `sofa/<site>/` |
| 3. Labels for 6 organs × 12 horizons, risk sets, subject-grouped folds, benchmark rows | `make_labels.py <site>` (steps 1–3 for V: `jobs/regen_grid_v2.sh`) | `labels/<site>/`, `grid/<site>/` |
| 4. Features (228; 220 for cardiovascular) | `features_prism.py` | `features/prism*/<site>.parquet` |
| 5. Full-grid view F, comparator flags, suspected-infection rows, label-sensitivity analyses | `jobs/fixes3_fullview.sh` | root F |
| 6. Full-grid models: 72 boosters fitted on every MGB row, out-of-fold at MGB, applied unchanged externally | `run_prism.py --full` | `preds/prism_full*/`, `models/prism_mgb_framec_full/` |
| 7. MEDS event streams and foundation-model inputs | `tables_to_meds.py`, `tables_to_delphi.py`, `make_ethos_ext_view.py`, `tensorize_ext.py` | `meds/<site>/`, model-specific token stores |
| 8. Foundation-model embeddings, cut at the last completed clock hour | `embed_ethos.py`, `embed_cehr.py`, `embed_delphi.py`, `../pipeline_genhpf/embed_harmonized.py`; `jobs/floorhour_fm.sh`, `jobs/genhpf_simclr_embed_probe.sh` | `embeddings/<model>/<site>.npz` |
| 9. Benchmark: size-matched model, linear probes, MEDS-Tab, bag-of-codes, paired bootstrap | `jobs/fixes3_benchmark.sh`, `jobs/fixes3_benchmark_extras.sh`, `jobs/fixes4_delphi.sh`; MEDS-Tab in `../pipeline_medstab/official/` | `preds/<model>/`, `results/` in V |
| 10. Downstream analyses: metrics, calibration, enrichment, lead time, ablations, subgroups | `jobs/fixes3_downstream.sh`, `jobs/fixes3_finish.sh` | `results/` in F and V |

Foundation-model pretraining used each model's upstream recipe on the MGB MEDS stream (one GPU,
12 hours); checkpoint paths and SHA256 hashes are in `cfm_checkpoints.tsv`.

Models are deterministic: `python run_prism.py --selftest TASK` fits a task twice and requires
identical predictions, and `verify_boosters.py` checks saved boosters against stored predictions.

## 4. From results to the manuscript

```bash
# Every analysis after model fitting, the aggregate CSVs, numbers.tex and the generated tables.
# OUT must not exist. F, V and the checkout are mounted read-only during the run.
bash scripts/reproduce_all.sh F V OUT          # resume with: --from STEP F V OUT

# Figures 1-4 and S1-S4 (reads aggregate CSVs under F/results, FM/results and results/)
F=<F> FM=<FM> bash scripts/make_paper_figures.sh [--lead-time]

# Manuscript
cd paper && latexmk -pdf main.tex && latexmk -pdf supplement.tex
```

`reproduce_all.sh` writes `OUT/paper/{numbers.tex,tables,figs}` and `OUT/PRISM_FIXES_RESULTS/`,
traces every file the generators read, and fails unless each input inside OUT was written by the
same run (`scripts/check_paper_inputs.py`). It reads the GenHPF embeddings in V; for the paper's
SimCLR GenHPF numbers, point `V/embeddings/genhpf` at `genhpf_simclr` (as in FM).

`results/` in this repository is the reviewed copy of the aggregate CSVs that
`scripts/make_numbers_tex.py` reads. Five inputs of `make_numbers_tex.py` contain cell counts
between 1 and 10 and are not committed (`fixes3_enrichment_rules{,_lab,_si}.csv`,
`fixes3_store231_lastvalue_audit.csv`, `fixes3_token_density_delta.csv`); `reproduce_all.sh`
regenerates them.

**GenHPF rows in `results/`.** `fixes3_benchmark_metrics.csv` and `fixes3_benchmark_paired.csv`
come from root FM, whose `embeddings/genhpf` is the SimCLR GenHPF the manuscript reports (for
example respiratory, MGB, 6 h: 0.709). Root V holds an earlier supervised GenHPF; the other models'
rows are identical in V and FM. `prism_fixes3_report_tables.py` therefore copies these two files
from FM (third argument, default `/data/nguyenha/bfm/mgb_bench_v2_simclr`). The other
`fixes3_benchmark_*.csv` files (sepsis cohort, full-grid and hour-leak families) still come from V.
One manuscript value rests on them: the GenHPF entries of the full-grid columns of Table S8
(`fixes3_benchmark_paired_fullgrid.csv`, 12/0 at every site) compare against the supervised
GenHPF. Against SimCLR GenHPF the full-grid model's smallest point margin is 0.030 AUROC (smallest
point margin against supervised GenHPF: 0.027), so the counts are not expected to change, but
that paired bootstrap has not been rerun.

## 5. Manuscript map

"F", "V" and "FM" are the data roots. The style shared by every figure is in `pipeline/figstyle.py`. Status **generated** means the committed script writes the
file the manuscript includes; **manual** means the file was assembled by hand from the named
source; **no generator** means the script that produced it was not recovered.

### Main text

| Item | File in `paper/` | Generator | Status |
|---|---|---|---|
| Fig. 1, overview | `figs/fig1_overview.pdf` | `pipeline/fig_overview.py` (schematic; no data) | generated |
| Fig. 2, discrimination and calibration | `figs/discrimination_calibration.pdf` | `pipeline/fig_discrimination_calibration_framec.py` (F: `fm_benchmark_mgb_trained_full_metrics.csv`, `calibration_framec_bins.csv`) | generated |
| Fig. 3, lead time | `figs/lead_time.pdf` | `pipeline/lead_time_framec.py`, then `pipeline/fig_lead_time_framec.py` (F) | generated |
| Fig. 4, foundation-model comparison | `figs/cfm_benchmark.pdf` | `pipeline/fig_cfm_paired_framec.py` (FM: `paired_delta_auroc_framec_v2.csv`) | generated |
| Numbers in the text | `numbers.tex` | `scripts/make_numbers_tex.py` (each macro's comment names its source CSV) | generated |

### Supplement

| Item | File in `paper/` | Source | Status |
|---|---|---|---|
| Fig. S1, censoring convention | `figs/suppfig_censoring.pdf` | `pipeline/fig_supplement.py censoring` (`results/fixes3_censoring.csv`) | generated |
| Fig. S2, enrichment at fixed thresholds | `figs/suppfig_thresholds.pdf` | `pipeline/fig_supplement.py thresholds` (F: `enrichment_framec_v2.csv`) | generated |
| Fig. S3, enrollment at matched sensitivity | `figs/suppfig_matched.pdf` | `pipeline/fig_supplement.py matched` (F: `enrichment_framec_v2.csv`) | generated |
| Fig. S4, benchmark heat map | `figs/suppfig_fm_benchmark.pdf` | `pipeline/fig_supplement.py fm_benchmark` (`results/fixes3_benchmark_metrics.csv`) | generated |
| Respiratory and cardiovascular sensitivity | `tables/supp_resp_cv.tex` | `pipeline/resp_measurement_dependence.py`, `pipeline/cardio_phenylephrine_sensitivity.py` (F) | manual |
| External enrollment | `tables/supp_matched_external.tex` | `pipeline/enrichment_framec_v2.py` outputs (F) | no generator |
| Suspected infection: enrollment, discrimination | `tables/supp_si_enrich_mgb.tex`, `tables/supp_si_auroc.tex` | split from `scripts/make_tables_framec.py` output | manual |
| Paired foundation-model comparisons | `tables/supp_cfm_paired.tex` | `results/fixes3_benchmark_paired*.csv` | manual |
| Single-measure baseline | `tables/supp_lab_baseline.tex` | split from `scripts/make_tables_framec.py` output | manual |
| SOFA-feature ablation | `tables/supp_sofa_ablation.tex` | `results/fixes3_sofa_ablation.csv` (`analysis/ablation/scripts/sofa_ablation.py`) | manual |
| Cohort flow | `tables/supp_cohort_flow.tex` | conversion, SOFA and label logs in V | manual |
| Cohort characteristics | `tables/supp_demographics.tex` | `scripts/make_table_demographics.py` (F, raw MIMIC-IV and eICU-CRD) | generated |
| Deviations from SOFA scoring | `tables/supp_sofa_dev.tex` | prose | manual |
| Past-only risk set | `tables/supp_riskset.tex` | risk-set re-scoring of the full-grid models | no generator |
| Laboratory result timing | `tables/supp_resulttime.tex` | result-time delays and re-scoring at MIMIC-IV and eICU-CRD | no generator |
| Early warning with carried-over thresholds | `tables/supp_leadtime_mgbthr.tex` | `pipeline/lead_time_framec.py` outputs (F) | no generator |

## 6. External locations named by the code

Defaults are the paths on the original machine. Override them where a variable exists; otherwise
edit the file.

| Location | What | Override |
|---|---|---|
| `/data/nguyenha/bfm/mgb_bench_v2` | root V | `BENCH_ROOT` (`pipeline/common.py`), `V=` in the job chains, arguments of `reproduce_all.sh` and the `scripts/` generators; hard-coded in `jobs/fixes3_benchmark.sh`, `fixes3_benchmark_extras.sh`, `fixes3_fullview.sh` |
| `/data/nguyenha/bfm/mgb_bench_v2_full` | root F | `F=`; `--bench-root`; hard-coded in `jobs/fixes3_fullview.sh` and as defaults in several analysis scripts |
| `/data/nguyenha/bfm/mgb_bench_v2_simclr` | root FM | `FM=` in `scripts/make_paper_figures.sh` |
| `/data/nguyenha/bfm/mgb_bench` | frozen root (harmonized MGB/MIMIC-IV, MEDS streams) | `OLD_BENCH_ROOT`, `--old-root`, `MEDS_ROOT`; hard-coded in `jobs/fixes3_benchmark_extras.sh`, `jobs/floorhour_fm.sh` |
| `/data/nguyenha/bfm/mgb_data/.../tables` | raw MGB extraction | `MGB_TABLES` |
| `/home/nguyenha/prism/data/mimic-iv/.../3.1` | raw MIMIC-IV | `MIMIC_RAW`; `--mimic-raw` |
| `/home/nguyenha/prism/data/eicu/.../2.0` | raw eICU-CRD | `EICU_RAW`; `--eicu-raw` |
| `/data/nguyenha/bfm/prism_mgb` | 231-feature reference store | hard-coded in `run_prism_features_lgbm{,_unshifted}.py` |
| `/data/nguyenha/bfm/{genhpf,cehr,delphi}_data`, `clones/{ethos-ares,Delphi,MEDS_Tabular_AutoML}` | foundation-model data, checkpoints and upstream sources | `GENHPF_DATA`, `CK`, `MEDSTAB_SRC` and command-line flags; hard-coded in `token_density.py`, `tensorize_ext.py`, `embed_delphi.py`, `jobs/floorhour_fm.sh` |
| `/data/nguyenha/bfm/medstab_official{,_v2}` | MEDS-Tab working data and the patched install | `ROOT`, `PATCHED` (`pipeline_medstab/official/_env.sh`), `--root`; hard-coded in `jobs/fixes3_benchmark.sh` |
| `/data/nguyenha/miniforge3/envs/<env>/bin/python` | conda interpreters | `PY` in `reproduce_all.sh`, `make_paper_figures.sh` and most job chains; hard-coded in `jobs/fixes3_benchmark*.sh`, `fixes3_fullview.sh`, `floorhour_fm.sh`, `genhpf_simclr_embed_probe.sh` |

`scripts/check_paper_inputs.py` and `scripts/reproduce_all.sh` name `~/MGB-main` on purpose: a run
that reads from that development checkout instead of this one fails.

## 7. Bytecode-only modules

The Python sources of these modules were lost; only their compiled bytecode survives, and each
file runs only on the CPython minor version it was compiled with:

| Bytecode | Requires |
|---|---|
| `eval/adapters/__pycache__/cehrbert.cpython-310.pyc` | Python 3.10 |
| `eval/adapters/__pycache__/cehrgpt.cpython-310.pyc` | Python 3.10 |
| `eval/adapters/__pycache__/cehr_common.cpython-310.pyc` (importable copy `eval/adapters/cehr_common.pyc`) | Python 3.10 |
| `pipeline_genhpf/__pycache__/harmonized_ehr.cpython-310.pyc` | Python 3.10 |
| `eval/adapters/__pycache__/delphi.cpython-311.pyc` | Python 3.11 |
| `eval/adapters/__pycache__/ethos.cpython-312.pyc` | Python 3.12 |

`pipeline/_pyc_fallback.py` loads them when the `.py` file is missing. Re-embedding with ETHOS,
CEHR-BERT, CEHR-GPT or GenHPF therefore depends on these exact Python versions. Do not delete
`__pycache__/`, run `pyclean`, or create an empty `X.py` next to these files: Python would
recompile and overwrite the bytecode.
