#!/usr/bin/env bash
set -euo pipefail

# config you can tweak:
GPU_ID=0              # change to 1 only if you really want GPU 1
SEEDS="0 1 2 3 4"             # run a single seed first to verify
TEXT_BACKBONE="bert-base-uncased"
DATASET="MIntRec"
DATA_PATH="Datasets"  # use "datasets" if your folder is lowercase

mkdir -p logs cache "outputs/${DATASET}"

for seed in ${SEEDS}; do
  python run.py \
    --dataset "${DATASET}" \
    --data_path "${DATA_PATH}" \
    --logger_name umc \
    --multimodal_method umc \
    --method umc \
    --train \
    --save_model \
    --save_results \
    --seed "${seed}" \
    --gpu_id "${GPU_ID}" \
    --video_feats_path 'swin_feats.pkl' \
    --audio_feats_path 'wavlm_feats.pkl' \
    --text_backbone "${TEXT_BACKBONE}" \
    --config_file_name "umc_${DATASET}" \
    --results_file_name "results_umc.csv" \
    --cache_path "cache" \
    --output_path "outputs/${DATASET}"
done
