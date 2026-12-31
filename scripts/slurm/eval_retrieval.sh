#!/bin/bash
#SBATCH --job-name=miniclip_eval
#SBATCH -t 02:00:00
#SBATCH -p scc-gpu
#SBATCH --gres=gpu:A100:1
#SBATCH -c 8

# Usage:
# sbatch eval_retrieval.sh checkpoints/best.pt /path/to/images /path/to/captions.json /path/to/test_split.txt

CKPT=$1
IMG_DIR=$2
CAPTIONS_PATH=$3
SPLIT_PATH=$4

BATCH_SIZE=${5:-64}
NUM_WORKERS=${6:-8}

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1

module load miniforge3
source "$CONDASH"
conda activate project

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export CUDA_VISIBLE_DEVICES=0

export HF_HOME=$HOME/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Check GPU
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Create evaluation directory
NAME=$(basename "$CKPT" .pt)
RUN_DIR="evaluation/${NAME}_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID}"

mkdir -p "$RUN_DIR"

echo "Checkpoint: $CKPT"
echo "Images: $IMG_DIR"
echo "Captions: $CAPTIONS_PATH"
echo "Split: $SPLIT_PATH"
echo "Batch size: $BATCH_SIZE"
echo "Num workers: $NUM_WORKERS"
echo "Run directory: $RUN_DIR"

# Run retrieval evaluation
python scripts/eval_retrieval.py \
    --ckpt "$CKPT" \
    --img_dir "$IMG_DIR" \
    --captions_path "$CAPTIONS_PATH" \
    --split_path "$SPLIT_PATH" \
    --batch_size "$BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    > "$RUN_DIR/eval.log" 2>&1

echo "Evaluation finished."
