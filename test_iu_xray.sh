#!/usr/bin/env bash
set -euo pipefail

# Cross-dataset transfer: evaluate the primary MIMIC-CXR-trained Full model
# on IU X-Ray without fine-tuning.
IU_DATA_DIR="${IU_XRAY_DIR:-data/iu_xray}"
RETRIEVAL_DIR="${MIMIC_CXR_DIR:-data/mimic_cxr}"
IU_ANNOTATION_PATH="${IU_XRAY_ANNOTATION_PATH:?Set IU_XRAY_ANNOTATION_PATH to the IU X-Ray annotation JSON.}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to the Full MIMIC-CXR-trained checkpoint.}"
OUTPUT_DIR="${OUTPUT_DIR:-results/iu_xray_transfer_eval}"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python main_test.py \
    --n_gpu 1 \
    --image_dir "$IU_DATA_DIR/images" \
    --ann_path "$IU_ANNOTATION_PATH" \
    --retrieval_data_dir "$RETRIEVAL_DIR" \
    --clinical_features_dir "$RETRIEVAL_DIR/clinical_features" \
    --dataset_name iu_xray \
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
