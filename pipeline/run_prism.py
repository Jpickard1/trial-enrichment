"""PRISM (Frame C): one LightGBM per organ x horizon on the PRISM-style features of features_prism.py.

For each of the 72 tasks:
  * MGB internal  : out-of-fold predictions on the stored GroupKFold(5)-by-subject folds
                    (fit on the at-risk rows of 4 folds, predict the 5th);
  * external      : ONE booster fitted on every at-risk MGB row of the sampled grid, saved to
                    MODEL_DIR (models/prism_mgb_framec_subset) and applied unchanged to MIMIC-IV
                    and eICU-CRD.  The sampled grid is the benchmark subset, and its folds are the
                    ones every foundation-model probe is fitted on (probe_eval.load_grid).
Hyper-parameters follow z01_harrydata eicu_train_baseline.train: scale_pos_weight = n_neg/n_pos,
n_estimators=500, lr=0.05, num_leaves=31, feature_fraction=0.8, bagging_fraction=0.8, NaN handled
natively.  The cardiovascular tasks exclude the vasopressor context features (label leakage).

Determinism (2026-10-13): deterministic=True, force_row_wise=True and fixed seeds, so two fits of
the same task at the same n_jobs give identical boosters and predictions (`--selftest` checks
this).  Before that the fits were thread-nondeterministic (~0.003 AUROC between refits).

Outputs
  BENCH_ROOT/preds/prism/<site>.parquet           p_<task>, null where the row is not in the task
                                                  (the format every downstream script reads)
  BENCH_ROOT/preds/prism_allrows/<site>.parquet   p_<task> on EVERY sampled grid row (MGB: from the
                                                  booster of the fold that held the row out); used
                                                  by the label-sensitivity analyses, which re-score
                                                  the same models on other row sets
  MODEL_DIR/lgbm_<organ>_<h>h.txt                 the full-MGB booster of each task
  MODEL_DIR/lgbm_<organ>_<h>h.json                manifest: ordered features, label definition,
                                                  training rows, data hashes, git commit, params

Full-grid mode (--full, 2026-10-13): the same recipe fitted on EVERY label row of the MGB grid
(features/prism_full, the stored subject-grouped folds) instead of the sampled benchmark subset,
and applied to every label row of the external sites.  It writes
  MODEL_DIR_FULL/lgbm_<task>.{txt,json}                the full-grid boosters and manifests
  preds/prism_full/<site>.parquet, preds/prism_full_allrows/<site>.parquet     every label row
  preds/prism_full_bench/<site>.parquet                the sampled benchmark rows of those same
                                                       predictions, in the format the FM harness reads
A full-grid fit takes minutes, so the tasks can be split over processes with --shard i/n; each
task's predictions are cached under preds/<name>/_tasks and --merge assembles the tables.

Run: python run_prism.py            (all 72 tasks; BENCH_HORIZONS=6,24 restricts the horizons)
     python run_prism.py --selftest cardio_24h
     python run_prism.py --full --shard 0/3   (and 1/3, 2/3), then  python run_prism.py --full --merge
"""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import polars as pl
import lightgbm as lgb
from common import BENCH_ROOT, GRID_STEP_H, DYSFUNCTION_THRESHOLD, N_FOLDS, SEED
from probe_eval import load_grid, TASKS

REPO = Path(__file__).resolve().parents[1]
# The size-matched models: fitted on the benchmark subset only (the retained rows of
# restrict_benchmark_to_retained.py), the rows every foundation-model probe is fitted on.
# models/prism_mgb_framec holds the superseded boosters of the first Phase B draw.
MODEL_DIR = REPO / "models" / "prism_mgb_framec_subset"
MODEL_DIR_FULL = REPO / "models" / "prism_mgb_framec_full"
ID_COLS = {"row", "subject_id", "stay_id", "prediction_time", "k"}
CARDIO_LEAK = ["vaso_active"] + [f"vaso_{d}_flag" for d in ["norepinephrine", "epinephrine", "dopamine", "dobutamine", "vasopressin", "phenylephrine", "milrinone"]]
N_JOBS = 16
LGBM_PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, n_jobs=N_JOBS, verbose=-1,
                   random_state=SEED, deterministic=True, force_row_wise=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.rstrip("\n")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_tracked_files": [ln[3:] for ln in run("status", "--porcelain", "--untracked-files=no").splitlines()]}


def fit(X: np.ndarray, y: np.ndarray) -> tuple[lgb.LGBMClassifier, float]:
    spw = float((y == 0).sum() / max(1, (y == 1).sum()))
    clf = lgb.LGBMClassifier(**LGBM_PARAMS, scale_pos_weight=spw)
    clf.fit(X, y)
    return clf, spw


def make_fit_predict(cols: list[str], task: str):
    """probe_eval.run_model head (per_task=True): this module's recipe on the columns `cols`."""
    drop = set(CARDIO_LEAK) if task.startswith("cardio") else set()
    idx = [i for i, c in enumerate(cols) if c not in drop]

    def fp(Xtr, ytr, Xte):
        clf, _ = fit(np.ascontiguousarray(Xtr[:, idx]), np.asarray(ytr).astype(int))
        return clf.predict_proba(np.ascontiguousarray(Xte[:, idx]))[:, 1]
    return fp


def load_site(site: str, cols: list[str] | None, full: bool = False):
    df = pl.read_parquet(BENCH_ROOT / "features" / ("prism_full" if full else "prism") / f"{site}.parquet")
    g = load_grid(site, sampled_only=not full)
    assert df.height == g.height and df["stay_id"].equals(g["stay_id"]) and df["k"].equals(g["k"]), f"{site}: features not aligned to the grid"
    cols = cols or [c for c in df.columns if c not in ID_COLS]
    return g, df.select(cols).to_numpy().astype(np.float32), cols


def label_definition(organ: str, h: int) -> dict:
    d = {
        "organ": organ, "horizon_h": h, "grid_step_h": GRID_STEP_H, "threshold": DYSFUNCTION_THRESHOLD,
        "prediction_time": "t_k = ICU intime + 6h*k",
        "sub_score": "SOFA sub-score from the worst value in (t_k - 24h, t_k] (sofa6h.py); null when unmeasured; P/F rounded to 1 decimal",
        "at_risk": "sub-score at t_k observed and < 2, and grid point k+1 exists in the ICU stay",
        "label": f"1 if the sub-score is >= 2 at any of grid points k+1..k+{h // GRID_STEP_H} that lie in the stay and are observed, else 0; "
                 "null (row not in the task) if every one of them is unobserved",
        "censoring": "LABEL_CENSOR=negative: a window running past ICU discharge is scored on its observed part",
        "source": "baseline_fms/mgb_bench/make_labels.py",
    }
    if organ == "resp":
        d["at_risk"] += "; and resp_carry_max < 2, i.e. data at or before t_k alone do not already give a respiratory score >= 2 in the windows of the next three grid points"
    return d


def selftest(task: str) -> None:
    """Fit one task twice on all at-risk MGB rows and require byte-identical boosters and predictions."""
    g, X, cols = load_site("mgb", None)
    y = g[f"y_{task}"].to_numpy().astype(float); m = ~np.isnan(y)
    idx = [i for i, c in enumerate(cols) if not (task.startswith("cardio") and c in CARDIO_LEAK)]
    out = []
    for run in range(2):
        t0 = time.time()
        clf, _ = fit(X[m][:, idx], y[m].astype(int))
        out.append((clf.predict_proba(X[:, idx])[:, 1], clf.booster_.model_to_string()))
        print(f"  run {run + 1}: {time.time() - t0:.0f}s  n={int(m.sum())} features={len(idx)} n_jobs={N_JOBS}", flush=True)
    same_p = np.array_equal(out[0][0], out[1][0]); same_m = out[0][1] == out[1][1]
    print(f"[selftest {task}] predictions identical: {same_p} (max |diff| = {np.abs(out[0][0] - out[1][0]).max():.3g}); model text identical: {same_m}")
    assert same_p and same_m, "LightGBM fit is not deterministic"


def _names(full: bool):
    return (MODEL_DIR_FULL, "prism_full", "prism_full_allrows", "prism_full") if full else (MODEL_DIR, "prism", "prism_allrows", "prism")


def run_tasks(full: bool, shard: tuple[int, int]) -> None:
    t_start = time.time()
    model_dir, name, _, feat = _names(full)
    model_dir.mkdir(parents=True, exist_ok=True)
    cache = BENCH_ROOT / "preds" / name / "_tasks"; cache.mkdir(parents=True, exist_ok=True)
    tasks = [t for i, t in enumerate(TASKS) if i % shard[1] == shard[0] and not (cache / f"{t}.done").exists()]
    if not tasks:
        return
    g_mgb, X_mgb, cols = load_site("mgb", None, full)
    ext = {s: load_site(s, cols, full) for s in ("mimic", "eicu") if (BENCH_ROOT / "features" / feat / f"{s}.parquet").exists()}
    folds = g_mgb["fold"].to_numpy()
    git = git_state()
    files = {f"features/{feat}/{s}.parquet": sha256_file(BENCH_ROOT / "features" / feat / f"{s}.parquet") for s in ["mgb"]}
    files.update({f"labels/{s}/labels_wide.parquet": sha256_file(BENCH_ROOT / "labels" / s / "labels_wide.parquet") for s in ["mgb"]})
    from sklearn.metrics import roc_auc_score
    for task in tasks:
        organ, hs = task.rsplit("_", 1); h = int(hs[:-1])
        keep = [i for i, c in enumerate(cols) if not (organ == "cardio" and c in CARDIO_LEAK)]
        names = [cols[i] for i in keep]
        y = g_mgb[f"y_{task}"].to_numpy().astype(float); m = ~np.isnan(y); yi = np.where(m, y, 0).astype(int)
        Xk = np.ascontiguousarray(X_mgb[:, keep])
        # ---- MGB out-of-fold: the held-out fold is predicted on ALL its rows
        p = np.full(len(y), np.nan)
        for f in range(N_FOLDS):
            tr = m & (folds != f); te = folds == f
            if tr.sum() == 0 or len(np.unique(yi[tr])) < 2:
                continue
            clf, _ = fit(Xk[tr], yi[tr])
            p[te] = clf.predict_proba(Xk[te])[:, 1]
        np.save(cache / f"{task}__mgb.npy", p)
        # ---- full-MGB booster: saved, then applied to the external sites
        clf, spw = fit(Xk[m], yi[m])
        bpath = model_dir / f"lgbm_{task}.txt"
        clf.booster_.save_model(str(bpath))
        hx = hashlib.sha256(); hx.update(np.ascontiguousarray(Xk[m]).tobytes()); hx.update(yi[m].astype(np.int8).tobytes())
        gm = g_mgb.filter(pl.Series(m))
        manifest = {
            "task": task, "model_file": bpath.name, "model_sha256": sha256_file(bpath),
            "feature_names": names, "n_features": len(names),
            "excluded_features": CARDIO_LEAK if organ == "cardio" else [],
            "label_definition": label_definition(organ, h),
            "training": {"site": "mgb",
                         "rows": ("every label row of the MGB grid" if full else "all sampled grid rows") + " with a non-null label for this task",
                         "n_rows": int(m.sum()), "n_positive": int(yi[m].sum()), "n_subjects": int(gm["subject_id"].n_unique()),
                         "n_stays": int(gm["stay_id"].n_unique()), "scale_pos_weight": spw},
            "data_hash": {"train_matrix_sha256": hx.hexdigest(),
                          "train_matrix_note": "sha256 over the float32 feature matrix (training rows x feature_names, C order) followed by the int8 label vector",
                          "files_sha256": files},
            "bench_root": str(BENCH_ROOT), "git": git,
            "lightgbm_version": lgb.__version__, "lightgbm_params": {**LGBM_PARAMS, "scale_pos_weight": spw, "objective": "binary"},
            "input_dtype": "float32, NaN = missing",
        }
        (model_dir / f"lgbm_{task}.json").write_text(json.dumps(manifest, indent=1))
        msg = f"[{name}] {task:11s} n={int(m.sum()):7d} pos={yi[m].mean():.3f} AUROC mgb-oof={roc_auc_score(yi[m], p[m]):.3f}"
        for s, (g, X, _) in ext.items():
            ps = clf.predict_proba(np.ascontiguousarray(X[:, keep]))[:, 1]
            np.save(cache / f"{task}__{s}.npy", ps)
            ys = g[f"y_{task}"].to_numpy().astype(float); ms = ~np.isnan(ys)
            msg += f" {s}={roc_auc_score(ys[ms], ps[ms]):.3f}"
        (cache / f"{task}.done").write_text("ok")
        print(msg + f"  [{(time.time() - t_start) / 60:.1f} min]", flush=True)


def merge(full: bool) -> None:
    model_dir, name, name_all, feat = _names(full)
    cache = BENCH_ROOT / "preds" / name / "_tasks"
    missing = [t for t in TASKS if not (cache / f"{t}.done").exists()]
    assert not missing, f"tasks not finished: {missing}"
    for s in ("mgb", "mimic", "eicu"):
        if not (cache / f"{TASKS[0]}__{s}.npy").exists():
            continue
        g = load_grid(s, sampled_only=not full)
        allp = {f"p_{t}": np.load(cache / f"{t}__{s}.npy") for t in TASKS}
        taskp = {k: np.where(~np.isnan(g[f"y_{k[2:]}"].to_numpy().astype(float)), v, np.nan) for k, v in allp.items()}
        base = g.select("subject_id", "stay_id", "prediction_time", "fold")
        for nm, store in ((name, taskp), (name_all, allp)):
            op = BENCH_ROOT / "preds" / nm / f"{s}.parquet"; op.parent.mkdir(parents=True, exist_ok=True)
            base.with_columns([pl.Series(k, v) for k, v in store.items()]).write_parquet(op)
        if full:      # the benchmark subset of the same predictions, in the row order load_grid(site) gives the FM harness
            sm = g["sampled"].to_numpy()
            op = BENCH_ROOT / "preds" / "prism_full_bench" / f"{s}.parquet"; op.parent.mkdir(parents=True, exist_ok=True)
            base.filter(pl.Series(sm)).with_columns([pl.Series(k, v[sm]) for k, v in taskp.items()]).write_parquet(op)
            gb = load_grid(s)
            assert pl.read_parquet(op)["stay_id"].equals(gb["stay_id"]) and pl.read_parquet(op)["prediction_time"].equals(gb["prediction_time"])
    print(f"[{name}] merged {len(TASKS)} tasks; boosters + manifests in {model_dir}", flush=True)


def main(full: bool = False, shard: tuple[int, int] = (0, 1), merge_only: bool = False) -> None:
    if not merge_only:
        run_tasks(full, shard)
    if merge_only or shard == (0, 1):
        merge(full)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", metavar="TASK", help="fit TASK twice and require identical predictions")
    ap.add_argument("--full", action="store_true", help="fit on every MGB label row and score every external label row")
    ap.add_argument("--shard", default="0/1", help="i/n: run tasks i, i+n, ... (predictions are cached per task)")
    ap.add_argument("--merge", action="store_true", help="assemble the per-task caches into the prediction tables")
    a = ap.parse_args()
    if a.selftest:
        selftest(a.selftest)
    else:
        i, n = (int(x) for x in a.shard.split("/"))
        main(a.full, (i, n), a.merge)
