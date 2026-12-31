<<<<<<< HEAD
# MiniCLIP

A small CLIP-style image–text model in PyTorch, with training, ablations,
retrieval and zero-shot evaluation, and a local web demo.

Two model variants are compared:

- **Baseline** (`configs/baseline.yaml`): Both the vision and text encoders
  are trained from scratch using contrastive image–text learning.
- **LiT** (`configs/lit.yaml`): The vision encoder is initialized with
  pretrained DeiT-Tiny weights and frozen, and the text encoder
  is trained.

## Setup

```bash
pip install -r requirements.txt -r deployment/requirements.txt
pip install -e .
```

## Data

Training and image–text retrieval evaluation use the Flickr30k dataset. If you want to train MiniCLIP on a custom dataset, it should follow the directory structure shown below.

The split files contain image filenames that define the training, validation, and test sets. Captions are stored in `Flickr30k.token.txt`, with each caption associated with an image using the `image.jpg#n<TAB>caption` format. Flickr30k provides five captions per image, but custom datasets can contain a different number of captions per image.

```text
datasets/data_flickr30k/
├── Flicker30k_Dataset/          # images
├── Flickr30k.token.txt          # image.jpg#n<TAB>caption
├── Flickr_30k.trainImages.txt   # training image IDs, one per line       
├── Flickr_30k.valImages.txt     # validation image IDs, one per line  
└── Flickr_30k.testImages.txt    # test image IDs, one per line
```

Zero-shot classification expects one folder per class, for example
`datasets/zeroshot/cifar10/airplane/...`.

## Training

Run all commands from the repository root.

```bash
python scripts/train.py --config configs/lit.yaml
```

You can override individual configuration parameters from the command line:

```bash
python scripts/train.py --config configs/lit.yaml --override train.lr=5e-4 seed=101
```

**Optional: Slurm cluster execution**

If you are using a Slurm-based cluster, you can submit a training job using the provided script:

```bash
sbatch scripts/slurm/run.sh configs/lit.yaml train.lr=5e-4 seed=101
```

The Slurm script contains specific cluster requests and environment setup. Adapt the partition, GPU resources, Conda environment, and module configuration to your cluster.

`scripts/slurm/sweeps.sh` records the sweeps behind the ablation tables.
Checkpoints go to `checkpoints/<run>/<id>/` as `best.pt` and `last.pt`. Replace `<run>` and `<id>` with the corresponding run directory and ID generated during training.

## Evaluation

### Image–text retrieval

Evaluate a checkpoint on an image–text retrieval dataset. Replace the checkpoint and dataset paths with the locations of your own files.

```bash
python scripts/eval_retrieval.py \
    --ckpt checkpoints/path/to/best.pt \
    --img_dir datasets/data_flickr30k/Flicker30k_Dataset \
    --captions_path datasets/data_flickr30k/Flickr30k.token.txt \
    --split_path datasets/data_flickr30k/Flickr_30k.testImages.txt
```

### Zero-shot image classification

Replace the checkpoint and dataset paths with your own. Evaluate a checkpoint on an image classification dataset organized in `ImageFolder` format, with one subdirectory per class:

```bash
python scripts/eval_zeroshot.py \
    --ckpt checkpoints/path/to/best.pt \
    --data_dir datasets/zeroshot/cifar10 \
    --template "A photo of a {}."
```

Both evaluation scripts support the following optional arguments:

| Argument | Default | Description |
|---|---:|---|
| `--batch_size` | 16 (zero-shot) | Evaluation batch size |
| `--num_workers` | 0 (zero-shot) | Number of data-loading workers |

The retrieval script uses the same optional arguments. Check the script's argument parser for its exact defaults.

### Batch evaluation (optional)

For evaluating multiple checkpoints on a Slurm cluster, the following scripts are provided:

- `scripts/slurm/launch_retrieval.sh`: submits retrieval evaluation jobs for the checkpoints listed in the script.
- `scripts/slurm/launch_zeroshot.sh`: submits zero-shot classification jobs for the datasets and checkpoints.

These launch scripts call the corresponding Slurm evaluation scripts:

- `scripts/slurm/eval_retrieval.sh`
- `scripts/slurm/eval_zeroshot.sh`

Before running them, update the checkpoint paths and dataset settings in the launch scripts to match your environment.

For example:

```bash
bash scripts/slurm/launch_retrieval.sh
bash scripts/slurm/launch_zeroshot.sh
```

The evaluation scripts save their logs and outputs under the `evaluation/` directory.

## Results

### LiT text encoder ablation (Flickr30k validation)

Peak Rsum (sum of R@1, R@5 and R@10 in both directions), mean ± std over 3 seeds.

| Layers | Width | Rsum |
|---|---|---|
| 2 | 192 | 313.0 ± 6.2 |
| 4 | 192 | 313.8 ± 2.4 |
| 6 | 192 | 310.7 ± 3.3 |
| 12 | 192 | 307.4 ± 3.2 |
| 6 | 128 | 299.5 ± 3.2 |
| 6 | 384 | 321.9 ± 3.5 |
| 4 | 384 | 319.3 ± 0.6 |

Full tables are in `results/tables/`, figures in `results/figures/`.

![LiT depth and width](results/figures/lit_depth_width_ablation.png)

### Test retrieval

Rsum (sum of R@1, R@5 and R@10 in both directions), mean ± standard deviation over 3 seeds.

**Flickr30k test set (1K) — In-distribution retrieval**

| Model | Text layers | Width | Rsum |
|---|---:|---:|---:|
| Baseline | 6 | 192 | 146.29 ± 0.50 |
| LiT | 6 | 384 | 319.05 ± 1.36 |
| LiT | 4 | 384 | 319.55 ± 4.06 |

**MS COCO 2014 Karpathy test set (5K) — Cross-dataset retrieval**

| Model | Text layers | Width | Rsum |
|---|---:|---:|---:|
| Baseline | 6 | 192 | 30.88 ± 0.62 |
| LiT | 6 | 384 | 107.96 ± 0.60 |
| LiT | 4 | 384 | 107.77 ± 1.17 |

### Zero-shot classification

- Results are mean ± sample standard deviation across three random seeds (100, 101 and 102).
- Prompt templates are consistent across seeds for each dataset, but they differ across datasets.
- Random baselines assume uniform class probabilities. This assumption holds for the balanced CIFAR-10 and Food-101 datasets, but is only approximate for Oxford-IIIT Pets, which has an imbalanced class distribution.

**CIFAR-10 (Test, 10K images)**

| Model | Text encoder | Top-1 Accuracy (%) | Top-5 Accuracy (%) |
|---|---|---:|---:|
| Baseline | 6 layers, 192 dim | 15.63 ± 1.91 | 66.51 ± 3.21 |
| LiT | 4 layers, 384 dim | 49.28 ± 3.73 | 85.65 ± 3.89 |
| LiT | 6 layers, 384 dim | 48.29 ± 0.62 | 82.14 ± 2.25 |

Random baseline: 10% Top-1, 50% Top-5.

**Oxford-IIIT Pets (Test, 3.67K images)**

| Model | Text encoder | Top-1 Accuracy (%) | Top-5 Accuracy (%) |
|---|---|---:|---:|
| Baseline | 6 layers, 192 dim | 3.60 ± 0.41 | 16.36 ± 1.55 |
| LiT | 4 layers, 384 dim | 10.04 ± 1.54 | 26.62 ± 3.28 |
| LiT | 6 layers, 384 dim | 10.06 ± 1.40 | 27.35 ± 3.44 |

Random baseline: 2.70% Top-1, 13.51% Top-5.

**Food-101 (Test, 25.25K images)**

| Model | Text encoder | Top-1 Accuracy (%) | Top-5 Accuracy (%) |
|---|---|---:|---:|
| Baseline | 6 layers, 192 dim | 0.99 ± 0.05 | 5.30 ± 0.31 |
| LiT | 4 layers, 384 dim | 1.99 ± 0.15 | 8.35 ± 0.10 |
| LiT | 6 layers, 384 dim | 1.60 ± 0.23 | 7.37 ± 1.05 |

Random baseline: 0.99% Top-1, 4.95% Top-5.

## Demo

Build the embedding caches once per checkpoint (classification does not need this). Replace the example checkpoint, image folder, captions file, and output paths with your own. The generated caches can then be reused for inference with the corresponding checkpoint:

```bash
python scripts/build_cache.py --ckpt serve/best.pt --images <image folder> --out serve/images.pt
python scripts/build_cache.py --ckpt serve/best.pt --captions <captions file> --out serve/captions.pt
```

### Command-line inference

The following commands use example paths and inputs. Replace them with your own checkpoint, image, and cache paths.

```bash
python deployment/predict.py --ckpt serve/best.pt --task classify --image dog.jpg --classes "dog,cat,car"
python deployment/predict.py --ckpt serve/best.pt --task image2text --image dog.jpg --cache serve/captions.pt
python deployment/predict.py --ckpt serve/best.pt --task text2image --text "a dog on a beach" --cache serve/images.pt
```

### Web app

Make sure the checkpoint and cache files exist at the paths specified in the environment variables before starting the web app.

**Linux/macOS:**

```bash
CKPT=serve/best.pt IMAGE_CACHE=serve/images.pt CAPTION_CACHE=serve/captions.pt \
    uvicorn deployment.web:app
```

**Windows PowerShell:**

```powershell
$env:CKPT = "serve\best.pt"
$env:IMAGE_CACHE = "serve\images.pt"
$env:CAPTION_CACHE = "serve\captions.pt"
uvicorn deployment.web:app
```

Then open http://127.0.0.1:8000. This is a local demo without authentication.

Checkpoints and caches are not included in the repository. To run the demo, train a model or place a checkpoint at serve/best.pt, then build the caches with scripts/build_cache.py.

### Demo screenshots

The screenshots below demonstrate the web application's zero-shot classification and image–text retrieval capabilities. They were obtained using lit_train.lr_5e-4_train.epochs_30_model.text.num_layers_4_model.text.dim_emb_384_model.text.num_heads_6_seed_100 

**Zero-shot image classification**

Oxford-IIIT Pets:

![Oxford-IIIT Pets classification](results/figures/demo/oxford_pets_classification.png)

CIFAR-10 batch predictions:

![CIFAR-10 batch classification](results/figures/demo/cifar10_batch_classification.png)

Personal photo:

![Personal photo classification](results/figures/demo/personal_photo_classification.png)

**Image–text retrieval**

Oxford-IIIT Pets:

![Oxford-IIIT Pets image-to-text retrieval](results/figures/demo/oxford_pets_image2text.png)

Personal photo:

![Personal photo image-to-text retrieval](results/figures/demo/personal_photo_image2text.png)

## Repository layout

```text
configs/        experiment configs
miniclip/       model, data, training and evaluation code
scripts/        training, evaluation, cache building; slurm/ for batch jobs
deployment/     command-line prediction, API and web page
experiments/    notes for each study
results/        tables and figures
```

## Dataset & Acknowledgments

This project uses the [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/data/index.html) dataset for non-commercial research and educational purposes. The full dataset is not redistributed in this repository. A small number of sample captions are shown in the demo for illustrative purposes.

The Flickr30k images are sourced from Flickr and remain subject to the respective image owners' rights and Flickr's Terms of Use.

This project also uses the tokenizer implementation from OpenCLIP for text tokenization.

If you use this dataset, please cite the original paper:

```bibtex
@article{young2014image,
  title={From image descriptions to visual denotations: New similarity metrics for semantic inference over event descriptions},
  author={Young, Peter and Lai, Alice and Hodosh, Micah and Hockenmaier, Julia},
  journal={Transactions of the Association for Computational Linguistics},
  volume={2},
  pages={67--78},
  year={2014},
  publisher={MIT Press}
}
```

OpenCLIP:

```bibtex
@article{ilharco2021openclip,
  title={OpenCLIP},
  author={Ilharco, Gabriel and others},
  year={2021},
  note={https://github.com/mlfoundations/open_clip}
}
```
=======
# miniclip-pytorch
A PyTorch implementation of CLIP featuring custom Vision Transformer and text encoders, contrastive image-text learning, pretrained backbone integration, zero-shot evaluation, LiT transfer learning, ablation studies, and deployment support through ONNX, Docker, and FastAPI.
>>>>>>> origin/main
