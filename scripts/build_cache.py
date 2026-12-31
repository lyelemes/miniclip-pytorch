"""Precompute embeddings for a folder of images or a file of captions."""

import argparse
import hashlib
from pathlib import Path

import torch
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from miniclip.data import build_tokenizer
from miniclip.model import build_model


class ImageEmbeddingDataset(Dataset):
    """Loads images from a folder (including subfolders) for embedding."""

    def __init__(self, data_dir, mean, std, input_size: int):
        self.transform = transforms.Compose([
            transforms.Resize(input_size,
                              interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        self.image_paths = sorted(
            p for p in Path(data_dir).rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(image)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Precompute embeddings for images or captions and save them."
    )
    parser.add_argument("--ckpt", required=True, help="Path to the model checkpoint.")
    parser.add_argument("--out", required=True, help="Where to save the cache.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="Folder of images.")
    src.add_argument("--captions",
                     help="Text file, one caption per line; an 'id<TAB>' prefix is ignored.")
    
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device)
    opt = OmegaConf.create(ckpt["config"])

    model = build_model(opt).to(device)
    pretrained = opt.model.get("pretrained", None)
    if pretrained:
        from transformers import ViTForImageClassification
        hf = ViTForImageClassification.from_pretrained(pretrained.name)
        model.vision.attach_pretrained(hf, lock=pretrained.lock)
        model.to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    embs = []
    if args.images:
        dataset = ImageEmbeddingDataset(
            args.images, ckpt["mean"], ckpt["std"], opt.data.input_size
        )
        if len(dataset) == 0:
            raise ValueError(f"No images found in {args.images}")
        print(f"Loaded {len(dataset)} images")

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device == "cuda",
        )
        with torch.no_grad():
            for images in loader:
                emb = model.encode_image(images.to(device))
                embs.append(emb.cpu())  # already L2-normalized
        items = [str(p) for p in dataset.image_paths]
        kind = "image"
    else:
        with open(args.captions, "r", encoding="utf-8") as f:
            items = [line.strip().split("\t", 1)[-1] for line in f if line.strip()]
        if not items:
            raise ValueError(f"No captions found in {args.captions}")
        print(f"Loaded {len(items)} captions")

        tokenizer = build_tokenizer(opt.model.text.context_length)
        with torch.no_grad():
            for i in range(0, len(items), args.batch_size):
                tokens = tokenizer(items[i:i + args.batch_size])
                emb = model.encode_text(tokens.to(device))
                embs.append(emb.cpu())  # already L2-normalized
        kind = "text"

    embeddings = torch.cat(embs)
    torch.save(
        {
            "embeddings": embeddings,
            "items": items,
            "kind": kind,
            "ckpt_hash": file_hash(args.ckpt),
        },
        args.out,
    )
    print(f"Saved {tuple(embeddings.shape)} to {args.out}")


if __name__ == "__main__":
    main()