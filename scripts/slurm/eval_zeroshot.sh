#!/bin/bash
#SBATCH --job-name=miniclip_zeroshot
#SBATCH -t 02:00:00
#SBATCH -p scc-gpu
#SBATCH --gres=gpu:A100:1
#SBATCH -c 8

# Usage:
# sbatch eval_zeroshot.sh checkpoints/best.pt /path/to/dataset_folder [dataset_name] [template] [batch_size] [num_workers]
# dataset_folder must contain one subfolder per class.

CKPT=${1:?missing checkpoint path}
DATA_DIR=${2:?missing dataset folder}
DATASET=${3:-$(basename "$DATA_DIR")}
DEFAULT_TEMPLATE='This image contains a {}.'
TEMPLATE=${4:-$DEFAULT_TEMPLATE}
BATCH_SIZE=${5:-64}
NUM_WORKERS=${6:-8}

cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1

module load miniforge3
source "$CONDASH"
conda activate project

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

export HF_HOME=$HOME/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Check GPU
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Absolute paths, because the job runs inside RUN_DIR so that
# predictions.png is saved there and jobs don't overwrite each other.
REPO=$PWD
SCRIPT="$REPO/scripts/eval_zeroshot.py"   
CKPT=$(realpath "$CKPT")
DATA_DIR=$(realpath "$DATA_DIR")
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

NAME=$(basename "$(dirname "$CKPT")")
RUN_DIR="$REPO/evaluation/zeroshot/${DATASET}_${NAME}_${SLURM_JOB_ID}"
LOG="$RUN_DIR/${DATASET}.log"
mkdir -p "$RUN_DIR"

{
    echo "Checkpoint: $CKPT"
    echo "Dataset: $DATASET ($DATA_DIR)"
    echo "Template: $TEMPLATE"
    echo "Batch size: $BATCH_SIZE, num workers: $NUM_WORKERS"
} | tee "$LOG"

cd "$RUN_DIR"
if python "$SCRIPT" \
    --ckpt "$CKPT" \
    --data_dir "$DATA_DIR" \
    --template "$TEMPLATE" \
    --batch_size "$BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    >> "$LOG" 2>&1
then
    echo "Evaluation finished. Log: $LOG"
else
    echo "Evaluation FAILED. See $LOG"
    exit 1
fi