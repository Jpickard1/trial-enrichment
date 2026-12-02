#!/usr/bin/env bash
# GenHPF SimCLR (02d, 12 h, GPU 2) -> frozen embeddings for mgb/mimic/eicu -> LR probes, on V.
#
# Same embedder and probe head as the supervised GenHPF row (embed_harmonized.py: masked mean over
# the aggregator outputs, which is also GenHPFSimCLR.forward's pooled output; run_embeddings.py).
# GenHPF reads the harmonized event store, not MEDS hour bins, so no BENCH_FLOOR_HOUR.
# harmonized_ehr survives only as bytecode; a sourceless copy goes on PYTHONPATH.
# Outputs go to model name genhpf_simclr; refuses to overwrite.
#
#   nohup setsid bash genhpf_simclr_embed_probe.sh > /dev/null 2>&1 < /dev/null &
set -uo pipefail
export CUDA_VISIBLE_DEVICES=2
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BFM="$HERE/../.."
V=${BENCH_ROOT:-/data/nguyenha/bfm/mgb_bench_v2}
export BENCH_ROOT=$V
CK=${CK:-/data/nguyenha/bfm/genhpf_data/mgb_bench/models/genhpf_mgb_simclr_1gpu_12h/checkpoint_best.pt}
M=genhpf_simclr
GENHPF_PY=/data/nguyenha/miniforge3/envs/genhpf/bin/python
BENCH_PY=/data/nguyenha/miniforge3/envs/bench/bin/python
LOG=$V/embed_probe_$M.log
exec >> "$LOG" 2>&1

[[ -e $V/embeddings/$M || -e $V/preds/$M ]] && { echo "ABORT: $V/embeddings/$M or preds/$M exists"; exit 1; }
echo "[$M] $(date -Is) host=$(hostname) commit=$(git -C "$HERE" rev-parse --short HEAD) ck=$CK sha=$(sha256sum "$CK" | cut -c1-16)"

PYC=$(mktemp -d); trap 'rm -rf "$PYC"' EXIT
cp "$BFM/pipeline_genhpf/__pycache__/harmonized_ehr.cpython-310.pyc" "$PYC/harmonized_ehr.pyc"

cd "$BFM/pipeline_genhpf"
for s in mgb mimic eicu; do
  echo "[$M] $(date -Is) embed $s"
  PYTHONPATH=$PYC $GENHPF_PY embed_harmonized.py $s "$CK" --out "$V/embeddings/$M/$s.npz" \
    || { echo "EMBED FAILED $s"; exit 1; }
done
echo "[$M] $(date -Is) EMBEDDINGS DONE"

cd "$BFM/pipeline"
BENCH_HORIZONS=6,24 $BENCH_PY run_embeddings.py $M > "$V/probe_$M.log" 2>&1 || { echo "PROBE FAILED"; exit 1; }
echo "[$M] $(date -Is) PROBES DONE -> $V/preds/$M, $V/probe_$M.log"
