#!/bin/bash
#SBATCH --job-name=miniclip
#SBATCH -t 02:00:00
#SBATCH -p scc-gpu
#SBATCH --gres=gpu:A100:1
#SBATCH -c 8

# Check build_cache.py and predict.py on the test split, with recall.
# Submit from the repo root:  sbatch scripts/check_cache.sh path/to/best.pt
module load miniforge3
source $CONDASH
conda activate project

set -euo pipefail

CKPT=${1:?usage: sbatch scripts/check_cache.sh path/to/best.pt}
BUILD=scripts/build_cache.py   # adjust if your files live elsewhere
PREDICT=deployment/predict.py

# Dataset paths, relative to the repo root.
IMG_DIR=datasets/data_flickr30k/Flicker30k_Dataset
CAPTIONS=datasets/data_flickr30k/Flickr30k.token.txt
TEST_SPLIT=datasets/data_flickr30k/Flickr_30k.testImages.txt   # check this name

cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

OUT=results/cache_check/${SLURM_JOB_ID:-local}
mkdir -p "$OUT/images"

# Collect the test images and their captions.
python - "$IMG_DIR" "$CAPTIONS" "$TEST_SPLIT" "$OUT" <<'PY'
import os, sys
from miniclip.data import load_caps, read_split

img_dir, captions_path, split_path, out = sys.argv[1:]
ids = read_split(split_path)
caps = load_caps(captions_path)

for name in ids:
    os.symlink(os.path.abspath(os.path.join(img_dir, name)),
               os.path.join(out, "images", name))
with open(os.path.join(out, "captions.txt"), "w", encoding="utf-8") as f:
    for name in ids:
        f.write("\n".join(caps.loc[name]) + "\n")
with open(os.path.join(out, "query.txt"), "w", encoding="utf-8") as f:
    f.write(ids[0] + "\n" + caps.loc[ids[0]][0] + "\n")
PY

QUERY_IMG="$OUT/images/$(sed -n 1p "$OUT/query.txt")"
QUERY_TEXT="$(sed -n 2p "$OUT/query.txt")"

echo "=== Build image cache ==="
python "$BUILD" --ckpt "$CKPT" --images "$OUT/images" --out "$OUT/images.pt"
echo "=== Build caption cache ==="
python "$BUILD" --ckpt "$CKPT" --captions "$OUT/captions.txt" --out "$OUT/captions.pt"

echo "=== text2image: $QUERY_TEXT ==="
python "$PREDICT" --ckpt "$CKPT" --task text2image --text "$QUERY_TEXT" --cache "$OUT/images.pt"
echo "=== image2text: $QUERY_IMG ==="
python "$PREDICT" --ckpt "$CKPT" --task image2text --image "$QUERY_IMG" --cache "$OUT/captions.pt"
echo "=== Recall from the caches (compare with eval_retrieval.py on test) ==="
python - "$CAPTIONS" "$OUT" <<'PY'
import os, sys, torch
from miniclip.data import load_caps

captions_path, out = sys.argv[1:]
img = torch.load(f"{out}/images.pt", map_location="cpu")
txt = torch.load(f"{out}/captions.pt", map_location="cpu")
caps = load_caps(captions_path)

names = [os.path.basename(p) for p in img["items"]]
match = torch.tensor([[t in set(caps.loc[n]) for t in txt["items"]] for n in names])
sim = img["embeddings"] @ txt["embeddings"].T

print(f"{len(names)} images, {len(txt['items'])} captions")
for label, s, m in (("i2t", sim, match), ("t2i", sim.T, match.T)):
    for k in (1, 5, 10):
        top = s.topk(min(k, s.shape[1]), dim=1).indices
        r = m.gather(1, top).any(1).float().mean().item() * 100
        print(f"{label} R@{k}: {r:.2f}   (random is about {min(100, 100 * k / len(names)):.2f})")
PY
echo "DONE"