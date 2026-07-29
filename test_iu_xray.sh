IU_DATA_DIR="${IU_XRAY_DIR:-data/iu_xray}"
RETRIEVAL_DIR="${MIMIC_CXR_DIR:-data/mimic_cxr}"

CUDA_VISIBLE_DEVICES=0 python main_test.py \
--n_gpu 1 \
--image_dir "$IU_DATA_DIR/images" \
--ann_path "$IU_DATA_DIR/iu_annotation_promptmrg.json" \
--retrieval_data_dir "$RETRIEVAL_DIR" \
--dataset_name iu_xray \
--gen_max_len 110 \
--gen_min_len 60 \
--batch_size 16 \
--save_dir results/test_medpromptmrg \
--seed 456789 \
--clip_k 21 \
--beam_size 3 \
--load_pretrained results/dual_random_prototypes_dim256_no_train_for_c/model_best.pth
