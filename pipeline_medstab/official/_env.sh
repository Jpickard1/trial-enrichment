# Shared settings of pipeline_medstab_official.  Source, do not run.
MT=${MT:-/data/nguyenha/miniforge3/envs/medstab/bin}                        # conda env `medstab` (Python 3.12, requirements.txt)
ROOT=${ROOT:-/data/nguyenha/bfm/medstab_official}                          # all derived data
MEDSTAB_SRC=${MEDSTAB_SRC:-/data/nguyenha/bfm/clones/MEDS_Tabular_AutoML}  # upstream git checkout holding tag 0.2.0
PATCHED=${PATCHED:-$ROOT/meds_tab_0.2.0_patched}                           # written by apply_patch.sh
MGB_MEDS=${MGB_MEDS:-/data/nguyenha/bfm/mgb_bench/meds/mgb/data}  # MEDS events: only the frozen root has them (v2 changed labels only)
AGGS="tabularization.aggs=[static/present,code/count,value/count,value/sum,value/sum_sqd,value/min,value/max]"
WINDOWS="tabularization.window_sizes=[2h,12h,1d,7d,30d,365d,full]"
MINC="tabularization.min_code_inclusion_count=10"
use_patched () {   # put the patched package first and refuse to run on anything else
  export PYTHONPATH="$PATCHED/src${PYTHONPATH:+:$PYTHONPATH}"
  local f; f=$("$MT/python" -c "import MEDS_tabular_automl as m; print(m.__file__)")
  [[ "$f" == "$PATCHED/src/"* ]] || { echo "MEDS_tabular_automl resolves to $f, not the patched copy; run apply_patch.sh"; exit 1; }
  # the patches were written and tested against these versions (requirements.txt); refuse anything else
  "$MT/python" -c "import scipy, xgboost; assert scipy.__version__ == '1.18.0' and xgboost.__version__ == '3.3.0', (scipy.__version__, xgboost.__version__)" \
    || { echo "scipy must be 1.18.0 and xgboost 3.3.0 (requirements.txt)"; exit 1; }
}
