#!/usr/bin/env python
"""Fit and score the benchmark's MEDS-Tab row with the official `meds-tab-xgboost` CLI, on PRISM's folds.

Configuration: the package's default XGBoost model, fixed and identical for every task, no hyper-parameter
search (this matches PRISM's untuned-default protocol).  From meds-tab 0.2.0
`configs/model_launcher/xgboost.yaml` and `configs/tabularization/default.yaml`:

    booster=gbtree  tree_method=hist  objective=binary:logistic  device=cpu
    num_boost_round=1000  early_stopping_rounds=5 (on the tuning split's last evaluation metric)
    tabularization.min_code_inclusion_count=10
    every other XGBoost parameter at the library default (xgboost 3.3.0: eta=0.3, max_depth=6, subsample=1,
    lambda=1, alpha=0, min_child_weight=1), no class weighting, no imputation or scaling
    nthread: package default 1; raised to NTHREAD here for wall-clock time only

The CLI trains on `train`, early-stops on `tuning`, and scores `held_out`.  It has no cross-validation or
cross-site mode, so each run gets a directory of symlinks assigning those roles to the shards of prepare.py,
where every MGB fold j is stored as f<j>a (90% of its subjects) and f<j>s (a fixed random 10%):

    MGB, fold k (out-of-fold):  held_out = f<k>a + f<k>s,  tuning = f<j>s for j != k,  train = f<j>a for j != k
    MIMIC-IV / eICU-CRD:        held_out = the site's five shards,  tuning = all f<j>s,  train = all f<j>a

So the early-stopping set is 10% of the outer-training subjects, drawn at subject level with a fixed seed, and
the model trains on the other 90% of them: 72% of MGB subjects per fold, against 80% for PRISM's heads (which
need no stopping set).  Every MGB row is predicted by a model that saw neither it nor its subject; external
rows by a model fitted at MGB only.  `check_roles` asserts, from the subject ids in the label files, that
train, tuning and held_out are pairwise disjoint.

One CLI call per (site, task, fold), single run (no --multirun).  The CLI stores held-out predictions only
from its multirun callback, so after the run the same thing that callback does is done here with the
package's own classes: load the saved config and model, `predict("held_out")`.
With --n-trials N > 0 the CLI is run as the package's Optuna sweep instead (tuning-sensitivity analysis only;
output under models_tuned<N>/).

Out: <root>/<cut>/models/<site>/<task>/fold<k>/held_out_predictions.parquet
Run (medstab env, patched package on PYTHONPATH): python fit.py --cut floorhr --sites mgb mimic eicu [--tasks ...] [--jobs 2]
"""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ORGANS = ("resp", "cardio", "renal", "liver", "coag", "cns")
TASKS = [f"{o}_{h}h" for h in (6, 24) for o in ORGANS]
N_FOLDS = 5
NTHREAD = int(os.environ.get("NTHREAD", "4"))
AGGS = "tabularization.aggs=[static/present,code/count,value/count,value/sum,value/sum_sqd,value/min,value/max]"
WINDOWS = "tabularization.window_sizes=[2h,12h,1d,7d,30d,365d,full]"
PREDICT = """
import sys, hydra
from pathlib import Path
from omegaconf import OmegaConf
trial, out = Path(sys.argv[1]), Path(sys.argv[2])
cfg = OmegaConf.load(trial / "config.log")
m = hydra.utils.instantiate(cfg.model_launcher)        # as evaluation_callback.EvaluationCallback.store_predictions
m.load_model(trial / "xgboost.json"); m._build()
m.predict("held_out").write_parquet(out)
"""


def roles(site: str, fold: int) -> dict[str, list[tuple[str, str, str]]]:
    """split -> [(source site, source split, shard)]."""
    outer = [k for k in range(N_FOLDS) if site != "mgb" or k != fold]
    held = [("mgb", "train", f"f{fold}{p}") for p in "as"] if site == "mgb" else [(site, "held_out", f"f{k}") for k in range(N_FOLDS)]
    return {"held_out": held, "tuning": [("mgb", "train", f"f{k}s") for k in outer], "train": [("mgb", "train", f"f{k}a") for k in outer]}


def check_roles(cut_dir: Path, site: str, task: str, fold: int) -> None:
    """The stopping set must never touch the outer test fold (nor the training set)."""
    import polars as pl
    subj = {split: {(s, x) for s, sp_, sh in shards
                    for x in pl.read_parquet(cut_dir / s / "tasks" / task / "labels" / sp_ / f"{sh}.parquet", columns=["subject_id"])["subject_id"].unique().to_list()}
            for split, shards in roles(site, fold).items()}
    assert not subj["tuning"] & subj["held_out"], f"stopping set intersects the test fold: {site}/{task}/fold{fold}"
    assert not subj["train"] & subj["held_out"] and not subj["train"] & subj["tuning"], f"overlapping roles: {site}/{task}/fold{fold}"


def link(dst: Path, src: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    assert src.exists(), src
    dst.symlink_to(src)


def one(cut_dir: Path, site: str, task: str, fold: int, n_trials: int, mt: Path) -> str:
    run = cut_dir / ("models" if not n_trials else f"models_tuned{n_trials}") / site / task / f"fold{fold}"
    final = run / "held_out_predictions.parquet"
    if final.exists():
        return f"[skip] {site}/{task}/fold{fold}"
    if run.exists():
        shutil.rmtree(run)                                       # an interrupted run: start clean
    check_roles(cut_dir, site, task, fold)
    for split, shards in roles(site, fold).items():
        for s_site, s_split, shard in shards:
            t = cut_dir / s_site / "tasks" / task
            link(run / "view" / "task_cache" / split / shard, t / "task_cache" / s_split / shard)
            link(run / "view" / "labels" / split / f"{shard}.parquet", t / "labels" / s_split / f"{shard}.parquet")
            link(run / "view" / "data" / split / f"{shard}.parquet", cut_dir / s_site / "data" / s_split / f"{shard}.parquet")
    link(run / "view" / "metadata", cut_dir / "mgb" / "metadata")
    cmd = [str(mt / "meds-tab-xgboost")] + (["--multirun", f"hydra.sweeper.n_trials={n_trials}", "hydra.sweeper.n_jobs=1",
                                               "hydra.sweeper.sampler.seed=42"] if n_trials else [])
    cmd += [f"input_dir={run}/view/data", f"output_dir={run}/view", f"output_model_dir={run}", f"task_name={task}", "do_overwrite=False",
            f"input_tabularized_cache_dir={run}/view/task_cache", f"input_label_cache_dir={run}/view/labels",
            f"model_launcher.model.nthread={NTHREAD}", "tabularization.min_code_inclusion_count=10" if not n_trials else "seed=1", AGGS, WINDOWS]
    env = {**os.environ, "OMP_NUM_THREADS": str(NTHREAD)}
    with open(run / "fit.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        if n_trials:
            got = sorted(run.glob("*/best_trial/held_out_predictions.parquet"))
            if got:
                shutil.copy(got[-1], final)
        else:
            trials = [p.parent for p in run.glob("*/sweep_results/*/xgboost.json")]
            if rc == 0 and len(trials) == 1:
                rc = subprocess.run([str(mt / "python"), "-c", PREDICT, str(trials[0]), str(final)], stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    return f"[{'done' if final.exists() else 'FAILED rc=' + str(rc)}] {site}/{task}/fold{fold}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", required=True, choices=["hourbin", "floorhr"]); ap.add_argument("--sites", nargs="+", default=["mgb"])
    ap.add_argument("--tasks", nargs="+", default=TASKS); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--n-trials", type=int, default=0, help="0 = the fixed default configuration (every reported number)")
    ap.add_argument("--root", type=Path, default=Path("/data/nguyenha/bfm/medstab_official"))
    ap.add_argument("--mt", type=Path, default=Path("/data/nguyenha/miniforge3/envs/medstab/bin"))
    a = ap.parse_args()
    import MEDS_tabular_automl
    assert "meds_tab_0.2.0_patched" in MEDS_tabular_automl.__file__, f"not the patched package: {MEDS_tabular_automl.__file__}"
    jobs = [(a.root / a.cut, s, t, k, a.n_trials, a.mt) for s in a.sites for t in a.tasks for k in (range(N_FOLDS) if s == "mgb" else [0])]
    with ThreadPoolExecutor(a.jobs) as ex:
        for msg in ex.map(lambda j: one(*j), jobs):
            print(msg, flush=True)
    print("FIT DONE")


if __name__ == "__main__":
    main()
