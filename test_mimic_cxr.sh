DATA_DIR="${MIMIC_CXR_DIR:-data/mimic_cxr}"

CUDA_VISIBLE_DEVICES=0 python main_test.py \
--n_gpu 1 \
--image_dir "$DATA_DIR" \
--ann_path "$DATA_DIR/mimic_annotation_promptmrg.json" \
--retrieval_data_dir "$DATA_DIR" \
--dataset_name mimic_cxr \
--gen_max_len 150 \
--gen_min_len 100 \
--batch_size 16 \
--save_dir results/promptmrg \
--seed 456789 \
--clip_k 21 \
--beam_size 3 \
--prototypes_dim 512 \
--prototypes_train_c \
--load_pretrained results/dual_no_prototypes/model_best.pth
