#!/usr/bin/env bash
set -euo pipefail

# Evaluate the Full CSMH-RRG checkpoint under the primary MIMIC-CXR protocol.
# Filtering preserves the base annotation/retrieval-index alignment.
DATA_DIR="${MIMIC_CXR_DIR:-data/mimic_cxr}"
BASE_ANNOTATION_PATH="${MIMIC_CXR_BASE_ANNOTATION_PATH:?Set MIMIC_CXR_BASE_ANNOTATION_PATH to the base MIMIC-CXR annotation JSON.}"
RADAR_ANNOTATION_PATH="${RADAR_ANNOTATION_PATH:?Set RADAR_ANNOTATION_PATH to radar_annotation.json.}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to the Full CSMH-RRG checkpoint.}"
OUTPUT_DIR="${OUTPUT_DIR:-results/primary_mimic_cxr_full_eval}"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python main_test.py \
    --n_gpu 1 \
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
    --save_dir "$OUTPUT_DIR" \
    --seed 456789 \
    --clip_k 21 \
    --ce_aggregation disease_macro \
    --beam_size 3 \
    --prototypes_dim 512 \
    --prototypes_train_c \
    --load_pretrained "$CHECKPOINT_PATH"
