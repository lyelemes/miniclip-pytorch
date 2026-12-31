#!/bin/bash

IMG_DIR="datasets/data_coco/val2014"
CAPTIONS="datasets/data_coco/coco_test.token.txt"
SPLIT="datasets/data_coco/coco_test.txt"

CHECKPOINTS=(
    "checkpoints/baseline_model.vision.max_drop_path_0.1_model.text.max_drop_path_0.1/20261206_094539_17816787/best.pt"
    "checkpoints/baseline_seed_101/20261207_062522_17831062/best.pt"
    "checkpoints/baseline_seed_102/20261207_062553_17831063/best.pt"
    "checkpoints/lit_train.lr_5e-4_train.epochs_30_model.text.dim_emb_384_model.text.num_heads_6_seed_100/20261221_060821_18269725/best.pt"
    "checkpoints/lit_train.lr_5e-4_train.epochs_30_model.text.dim_emb_384_model.text.num_heads_6_seed_101/20261223_090051_18322512/best.pt"
    "checkpoints/lit_train.lr_5e-4_train.epochs_30_model.text.dim_emb_384_model.text.num_heads_6_seed_102/20261223_090121_18322514/best.pt"
    "checkpoints/lit_train.lr_5e-4_train.epochs_30_model.text.num_layers_4_model.text.dim_emb_384_model.text.num_heads_6_seed_100/20261223_090200_18322515/best.pt"
    "checkpoints/lit_train.lr_5e-4_train.epochs_30_model.text.num_layers_4_model.text.dim_emb_384_model.text.num_heads_6_seed_101/20261223_091611_18322516/best.pt"
    "checkpoints/lit_train.lr_5e-4_train.epochs_30_model.text.num_layers_4_model.text.dim_emb_384_model.text.num_heads_6_seed_102/20261223_091719_18322517/best.pt"
    )

for CKPT in "${CHECKPOINTS[@]}"; do

    if [ ! -f "$CKPT" ]; then
        echo "Skipping missing checkpoint: $CKPT"
        continue
    fi

    echo "Submitting evaluation: $CKPT"

    sbatch --job-name="eval_$(basename "$(dirname "$CKPT")")" \
        scripts/slurm/eval_retrieval.sh \
        "$CKPT" \
        "$IMG_DIR" \
        "$CAPTIONS" \
        "$SPLIT" \
        256 \
        8

done