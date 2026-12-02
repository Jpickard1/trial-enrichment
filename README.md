# Forecasting Organ Dysfunction Onset Horizons for Prognostic Enrichment in Sepsis Trials

Code, aggregate results and manuscript source for

> M. H. Nguyen and J. Pickard, "Forecasting Organ Dysfunction Onset Horizons for Prognostic
> Enrichment in Sepsis Trials," submitted to *IEEE Journal of Biomedical and Health Informatics*.

The model (called PRISM in the code) is a bank of 72 LightGBM classifiers: six organ systems
(respiratory, cardiovascular, renal, hepatic, coagulation, neurologic) × twelve forecast horizons
(6 to 72 h in 6-hour steps). Each classifier predicts whether that organ's SOFA sub-score reaches 2
or more within the horizon, from 228 features (220 for cardiovascular, which excludes vasopressor
features) computed every six hours from routine vital signs, laboratory values and organ support.

- **Development:** all adult ICU stays at Mass General Brigham (MGB), 2016–2026.
- **External validation:** MIMIC-IV 3.1 and eICU-CRD 2.0, with the MGB models and calibrator
  applied unchanged.
- **Enrollment evaluation:** the calibrated risk used as a trial enrollment rule, compared on the
  same stays with total SOFA ≥ 2, qSOFA ≥ 2, and each organ's laboratory or bedside screening rule.
- **Foundation-model benchmark:** ETHOS, GenHPF (SimCLR), CEHR-BERT, CEHR-GPT and Delphi-2M, all
  pretrained on the same MGB cohort under one compute budget and probed on identical rows, with
  MEDS-Tab and a bag-of-codes model as non-deep-learning references.

## Repository layout

```
paper/                 manuscript: main.tex, supplement.tex, numbers.tex, tables/, figs/, bibliographies
pipeline/              the pipeline: data harmonization, SOFA scoring, labels, features, models,
                       evaluation, enrichment and the figure scripts (flat modules; run from pipeline/)
  jobs/                the job chains that produced the reported results (see docs/REPRODUCE.md)
pipeline_genhpf/       GenHPF embedder
pipeline_medstab/      MEDS-Tab baseline on the official package, with the two patches applied to it
eval/adapters/         foundation-model adapters (partly bytecode only; see "Known gaps")
shared_core/           eICU feature and SOFA configuration imported by convert_eicu.py and the
                       231-feature reference store
analysis/              SOFA-feature ablation and clock-feature shortcut check
scripts/               paper generators: numbers.tex, tables, figures, and the end-to-end driver
results/               reviewed aggregate result tables read by scripts/make_numbers_tex.py
docs/REPRODUCE.md      step-by-step reproduction, the map from every manuscript item to its
                       generator, and every external path the code names
cfm_checkpoints.tsv    foundation-model checkpoint paths, sizes and SHA256 hashes
```

## Data

No patient-level data are in this repository.

- **MGB** data are covered by the Mass General Brigham data use agreement and cannot be shared.
- **MIMIC-IV 3.1** and **eICU-CRD 2.0** are available through PhysioNet under credentialed access.

`results/` holds aggregate tables only. Tables with any cell count between 1 and 10 are left out
(see `.gitignore`), so a few numbers in `paper/numbers.tex` cannot be rebuilt from `results/` alone;
`scripts/reproduce_all.sh` regenerates them from the data roots.

## Setup

```bash
conda create -n bench python=3.12 && conda activate bench
pip install -r requirements.txt
```

The foundation-model embedders run in separate conda environments (`ethos`, `cehr`, `delphi`,
`genhpf`, `medstab`); `requirements.txt` lists the versions that produced the stored embeddings.

Paths to data are set through environment variables (`BENCH_ROOT`, `MGB_TABLES`, `MIMIC_RAW`,
`EICU_RAW`, `F`, `V`, `FM`, `PY`). Defaults are the paths on the original machine; a few job scripts
still hard-code them. `docs/REPRODUCE.md` lists every one.

## Reproducing the paper

The full sequence, from raw data to PDF, is in [`docs/REPRODUCE.md`](docs/REPRODUCE.md). In short:

```bash
# 1. Harmonize, score, label and featurize each site; fit the 72 full-grid models
#    (pipeline/jobs/fixes3_fullview.sh, python pipeline/run_prism.py --full)
# 2. Foundation-model benchmark on the shared rows
#    (pipeline/jobs/fixes3_benchmark.sh, fixes3_benchmark_extras.sh, genhpf_simclr_embed_probe.sh)
# 3. Every downstream analysis, numbers.tex and the tables
bash scripts/reproduce_all.sh F V OUT
# 4. Figures 2-4
F=<full-grid root> FM=<benchmark root, SimCLR GenHPF> bash scripts/make_paper_figures.sh paper/figs
# 5. Manuscript
cd paper && latexmk -pdf main.tex supplement.tex
```

`F`, `V` and `FM` are the data roots described in `docs/REPRODUCE.md`.

## Known gaps

- **Lost adapter sources.** The Python sources of the ETHOS, Delphi-2M, CEHR-BERT, CEHR-GPT and
  GenHPF data adapters were lost; only their compiled bytecode survives, in
  `eval/adapters/__pycache__/` and `pipeline_genhpf/__pycache__/`. Each file loads only on the
  CPython minor version it was compiled with (3.10, 3.11 or 3.12; see the README in each folder).
  `pipeline/_pyc_fallback.py` loads them. Do not delete `__pycache__/` or run `pyclean`.
- **Supplementary items without a committed generator.** Several supplementary items were built
  outside this repository and their scripts were not recovered. They are listed, with their inputs,
  in `docs/REPRODUCE.md` ("Manuscript map").
- **Model weights** are not in this repository.

## Citation

```bibtex
@article{nguyen2027organ,
  author  = {Nguyen, Minh Hieu and Pickard, Joshua},
  title   = {Forecasting Organ Dysfunction Onset Horizons for Prognostic Enrichment in Sepsis Trials},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  note    = {Submitted}
}
```
