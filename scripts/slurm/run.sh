#!/bin/bash
#SBATCH --job-name=miniclip
#SBATCH -t 02:00:00
#SBATCH -p scc-gpu
#SBATCH --gres=gpu:A100:1
#SBATCH -c 8

# usage: sbatch run.sh configs/lr.yaml train.lr=5e-4
CONFIG=$1
shift
OVERRIDES="$@"          # e.g. train.lr=5e-4

cd $SLURM_SUBMIT_DIR
export PYTHONUNBUFFERED=1
module load miniforge3
source $CONDASH
conda activate project
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

NAME=$(basename $CONFIG .yaml)
TAG=$(echo $OVERRIDES | tr ' =/' '___')
RUN_DIR=checkpoints/${NAME}_${TAG}/$(date +%Y%m%d_%H%M%S)_$SLURM_JOB_ID
mkdir -p $RUN_DIR
echo "Config: $CONFIG | overrides: $OVERRIDES | run dir: $RUN_DIR"

export HF_HOME=$HOME/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python - <<'PY'
from transformers import ViTForImageClassification

model = ViTForImageClassification.from_pretrained(
    "facebook/deit-tiny-patch16-224",
    local_files_only=True
)

print("Model loaded successfully")
print("Parameters:", sum(p.numel() for p in model.parameters()))
PY

python scripts/train.py --config $CONFIG --run_dir $RUN_DIR --override $OVERRIDES >> $RUN_DIR/train.log 2>&1