# Bytecode-only modules: these .pyc files are the ONLY surviving copies

The Python sources of the seven modules below were lost and were never committed. The compiled
bytecode in the `__pycache__` directories is all that remains, so it is force-added to git
(`git add -f`; `*.pyc` and `__pycache__/` are otherwise ignored). Do not delete these files, do not
run `find -name __pycache__ -delete` / `pyclean` here, and do not create an empty `X.py` beside them
(Python would recompile and overwrite the bytecode).

`mgb_bench/_pyc_fallback.py` loads them when the `.py` is missing. Each file runs only under the
CPython minor version it was compiled with (the magic number must match).

| Bytecode file (under `baseline_fms/`) | Lost source | CPython | Magic (int / first 4 bytes) | Source mtime, size in header | sha256 (first 16) |
|---|---|---|---|---|---|
| `eval/adapters/__pycache__/ethos.cpython-312.pyc` | `eval/adapters/ethos.py` | 3.12 | 3531 / `cb0d0d0a` | 2026-07-02 11:03, 20,357 B | `bd45f2994f6aa8fa` |
| `eval/adapters/__pycache__/cehrbert.cpython-310.pyc` | `eval/adapters/cehrbert.py` | 3.10 | 3439 / `6f0d0d0a` | 2026-07-01 23:57, 6,240 B | `f8adeb0a8db770df` |
| `eval/adapters/__pycache__/cehrgpt.cpython-310.pyc` | `eval/adapters/cehrgpt.py` | 3.10 | 3439 / `6f0d0d0a` | 2026-07-02 01:26, 8,222 B | `6684345a7f06aa91` |
| `eval/adapters/__pycache__/cehr_common.cpython-310.pyc` | `eval/adapters/cehr_common.py` | 3.10 | 3439 / `6f0d0d0a` | 2026-07-01 23:55, 11,587 B | `3d331d3fd7f7dd41` |
| `eval/adapters/__pycache__/delphi.cpython-311.pyc` | `eval/adapters/delphi.py` | 3.11 | 3495 / `a70d0d0a` | 2026-07-02 05:53, 12,145 B | `d4fcc8c5bbcf24c4` |
| `pipeline_genhpf/__pycache__/harmonized_ehr.cpython-310.pyc` | `pipeline_genhpf/harmonized_ehr.py` | 3.10 | 3439 / `6f0d0d0a` | 2026-08-22 00:48, 30,674 B | `f6d59a7c41972485` |
| `pipeline_medstab/__pycache__/06_organ_failure_xgb.cpython-312.pyc` | `pipeline_medstab/06_organ_failure_xgb.py` | 3.12 | 3531 / `cb0d0d0a` | 2026-08-22 02:52, 9,583 B | `5c5dd79d1cf1cc28` |

All seven are timestamp-validated pycs (header flags = 0). The same README is placed in each of the
three `__pycache__` directories. `eval/adapters/__pycache__/base.cpython-312.pyc` is NOT one of them:
`eval/adapters/base.py` exists and is tracked.

Also lost with no bytecode: `pipeline_medstab/05_tabularize_harmonized.sh` (reconstructed from hydra
logs as `mgb_bench/jobs/floorhour_medstab.sh`; not yet validated).

`pipeline_medstab/06_organ_failure_xgb` (the bytecode refit behind the August MEDS-Tab row) is SUPERSEDED as of
2026-10-07: no reported number may come from it. Its replacement is `pipeline_medstab_official/`.
