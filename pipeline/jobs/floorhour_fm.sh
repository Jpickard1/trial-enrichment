#!/usr/bin/env bash
# Leak-free re-embedding of the MEDS-fed models (cut at the last completed clock hour), then probes.
cd "$(dirname "$0")/.."
L=/data/nguyenha/bfm/mgb_bench; C=/data/nguyenha/bfm/cehr_data
gpt () { BENCH_FLOOR_HOUR=1 CUDA_VISIBLE_DEVICES=$1 /data/nguyenha/miniforge3/envs/cehr/bin/python embed_cehr.py gpt $2 --n_workers 12 --model_dir $C/models/cehrgpt_mgb_1gpu_12h --db $C/$2-meds_reader >> $L/floorhour_cehrgpt_$2.log 2>&1; }
( gpt 2 mgb ) &
( gpt 3 mimic; gpt 3 eicu ) &
for s in mgb mimic eicu; do
  BENCH_FLOOR_HOUR=1 CUDA_VISIBLE_DEVICES=0 /data/nguyenha/miniforge3/envs/ethos/bin/python embed_ethos.py $s --checkpoint /data/nguyenha/bfm/clones/ethos-ares/data/models/mgb_1gpu_12h/best_model.pt     --tokenized /data/nguyenha/bfm/clones/ethos-ares/data/tokenized/${s}_all/all >> $L/floorhour_ethos.log 2>&1
done
BENCH_HORIZONS=6,24 /data/nguyenha/miniforge3/envs/bench/bin/python run_embeddings.py ethos > $L/floorhour_probe_ethos.log 2>&1; echo "ETHOS DONE $(date)"
for s in mgb mimic eicu; do
  BENCH_FLOOR_HOUR=1 CUDA_VISIBLE_DEVICES=0 /data/nguyenha/miniforge3/envs/cehr/bin/python embed_cehr.py bert $s --n_workers 12 --model_dir $C/models/cehrbert_mgb_1gpu_12h --db $C/$s-meds_reader >> $L/floorhour_cehrbert.log 2>&1
done
BENCH_HORIZONS=6,24 /data/nguyenha/miniforge3/envs/bench/bin/python run_embeddings.py cehrbert > $L/floorhour_probe_cehrbert.log 2>&1; echo "CEHRBERT DONE $(date)"
wait
BENCH_HORIZONS=6,24 /data/nguyenha/miniforge3/envs/bench/bin/python run_embeddings.py cehrgpt > $L/floorhour_probe_cehrgpt.log 2>&1; echo "CEHRGPT DONE $(date)"
