DATA_DIR="${MIMIC_CXR_DIR:-data/mimic_cxr}"

CUDA_VISIBLE_DEVICES=1 nohup python -m torch.distributed.run --nproc_per_node=1 --master_port=12360 main_train.py \
    --image_dir "$DATA_DIR" \
    --ann_path "$DATA_DIR/mimic_annotation_promptmrg.json" \
    --retrieval_data_dir "$DATA_DIR" \
    --dataset_name mimic_cxr \
    --gen_max_len 150 \
    --gen_min_len 100 \
    --batch_size 18 \
    --epochs 6 \
    --save_dir results/cls_csm \
    --seed 456789 \
    --init_lr 5e-5 \
    --min_lr 5e-6 \
    --warmup_lr 5e-7 \
    --weight_decay 0.05 \
    --warmup_steps 2000 \
    --cls_weight 4 \
    --clip_k 21 \
    --beam_size 3 > 8medklip.log 2>&1 &
