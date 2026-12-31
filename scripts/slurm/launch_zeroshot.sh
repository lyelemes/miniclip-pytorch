#!/bin/bash
# Run from the repo root:  bash launch_zeroshot.sh
# Preview without submitting:  DRY_RUN=1 bash submit_zeroshot.sh

DATA_ROOT="datasets/zeroshot"
DATASETS=(cifar10)
DEFAULT_TEMPLATE='This image contains a {}.'

specific_template() {
    case "$1" in
        cifar10) echo 'A photo of a {}.' ;;
        pets)    echo 'A photo of a {}, a type of pet.' ;;
        food101) echo 'A photo of {}, a type of food.' ;;
    esac
}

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

submit() {  # checkpoint, dataset, template tag, template
    local run_id
    run_id=$(basename "$(dirname "$1")")
    local cmd=(sbatch --job-name="zs_${2}_${3}_${run_id}" scripts/slurm/eval_zeroshot.sh
               "$1" "$DATA_ROOT/$2" "${2}_${3}" "$4" 256 8)
    if [ -n "$DRY_RUN" ]; then
        printf '%q ' "${cmd[@]}"; echo
    else
        "${cmd[@]}"
    fi
}

for CKPT in "${CHECKPOINTS[@]}"; do
    if [ ! -f "$CKPT" ]; then
        echo "Skipping missing checkpoint: $CKPT"
        continue
    fi
    for DATA in "${DATASETS[@]}"; do
        if [ ! -d "$DATA_ROOT/$DATA" ]; then
            echo "Skipping missing dataset: $DATA_ROOT/$DATA"
            continue
        fi
        submit "$CKPT" "$DATA" specific "$(specific_template "$DATA")"
    done
done