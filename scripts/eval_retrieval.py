import torch, argparse
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from miniclip.model import build_model
from miniclip.data import ImageCaptionDataset, build_transform, build_tokenizer, load_caps, read_split
from miniclip.engine import evaluate


def main() -> None:
    """
    Evaluates a trained MiniCLIP model on an image-text retrieval dataset.

    Loads a model checkpoint and its configuration, reconstructs the model,
    prepares the evaluation dataset and dataloader, and computes retrieval
    metrics on the selected dataset split.

    Notes:
        - The evaluation device is CUDA when available, otherwise CPU.
        - Model architecture and data settings are restored from the
          checkpoint configuration.
        - An optional pretrained Vision Transformer can be attached to
          the vision encoder before loading the checkpoint weights.
        - Evaluation uses deterministic image transformations and does
          not shuffle the dataloader.
        - Prints the checkpoint path, training epoch, and evaluation metrics.
    """

    p = argparse.ArgumentParser(
        description="Evaluate a trained MiniCLIP checkpoint on image-text retrieval."
    )

    p.add_argument(
        "--ckpt",
        required=True,
        help="Path to the model checkpoint (e.g. checkpoints/best.pt)."
    )

    p.add_argument(
        "--img_dir",
        required=True,
        help="Directory containing the dataset images."
    )

    p.add_argument(
        "--captions_path",
        required=True,
        help="Path to the image-caption annotation file."
    )

    p.add_argument(
        "--split_path",
        required=True,
        help="Path to the split file containing image filenames to evaluate."
    )

    p.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Number of images processed per batch (default: 16)."
    )

    p.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of dataloader worker processes (default: 0)."
    )

    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device)
    opt = OmegaConf.create(ckpt["config"])

    model = build_model(opt).to(device)
    p = opt.model.get("pretrained", None)
    if p:
        from transformers import ViTForImageClassification
        hf = ViTForImageClassification.from_pretrained(p.name)
        model.vision.attach_pretrained(hf, lock=p.lock)
        model.to(device)
    model.load_state_dict(ckpt["model"])

    all_caps = load_caps(args.captions_path)
    split_img_ids = read_split(args.split_path)

    split_caps = all_caps.loc[split_img_ids]

    dataset = ImageCaptionDataset(
        split_caps,
        img_dir=args.img_dir,
        transform=build_transform(opt, False),
        tokenizer=build_tokenizer(opt.model.text.context_length),
        is_train=False
    )

    dataloader = DataLoader(
        dataset,
        args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    stats = evaluate(model, dataloader, device)
    print(f"{args.ckpt} (epoch {ckpt['epoch']}) | " + " | ".join(f"{k} {v:.2f}" for k, v in stats.items()))


if __name__ == "__main__":
    main()