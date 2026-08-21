#!/usr/bin/env bash
set -euo pipefail

# Primary MIMIC-CXR configuration reported in the manuscript. The base
# annotation remains in its original order; RADAR Findings define the filtered
# 162,955 / 1,286 / 2,461-sample protocol and target reports.
DATA_DIR="${MIMIC_CXR_DIR:-data/mimic_cxr}"
BASE_ANNOTATION_PATH="${MIMIC_CXR_BASE_ANNOTATION_PATH:?Set MIMIC_CXR_BASE_ANNOTATION_PATH to the base MIMIC-CXR annotation JSON.}"
RADAR_ANNOTATION_PATH="${RADAR_ANNOTATION_PATH:?Set RADAR_ANNOTATION_PATH to radar_annotation.json.}"
OUTPUT_DIR="${OUTPUT_DIR:-results/primary_mimic_cxr_full}"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python -m torch.distributed.run --nproc_per_node=1 --master_port=12360 main_train.py \
    --image_dir "$DATA_DIR" \
    --ann_path "$BASE_ANNOTATION_PATH" \
    --radar_annotation_path "$RADAR_ANNOTATION_PATH" \
    --retrieval_data_dir "$DATA_DIR" \
    --clinical_features_dir "$DATA_DIR/clinical_features" \
    --dataset_name mimic_cxr \
    --image_size 224 \
    --gen_max_len 150 \
    --gen_min_len 100 \
    --batch_size 16 \
    --epochs 6 \
    --save_dir "$OUTPUT_DIR" \
    --monitor_metric BLEU_4 \
    --seed 456789 \
    --init_lr 5e-5 \
    --min_lr 5e-6 \
    --warmup_lr 5e-7 \
    --weight_decay 0.05 \
    --warmup_steps 2000 \
    --cls_weight 4 \
    --clip_k 21 \
    --ce_aggregation disease_macro \
    --beam_size 3 \
    --prototypes_dim 512 \
    --prototypes_train_c \
    --process_name primary_mimic_cxr_full
