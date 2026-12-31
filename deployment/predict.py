"""Zero-shot classification and image/text retrieval for one query."""

import argparse
import hashlib

import torch
from omegaconf import OmegaConf
from PIL import Image

from miniclip.data import build_tokenizer, build_transform
from miniclip.model import build_model
from miniclip.zero_shot import build_class_features, build_prompts


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args():
    p = argparse.ArgumentParser(description="Predict for one image or text query.")
    p.add_argument("--ckpt", required=True, help="Path to the model checkpoint.")
    p.add_argument("--task", required=True,
                   choices=["classify", "image2text", "text2image"])
    p.add_argument("--image", help="Query image (classify, image2text).")
    p.add_argument("--text", help="Query text (text2image).")
    p.add_argument("--cache", help="Cache file made by build_cache.py.")
    p.add_argument("--classes", help='Comma-separated class names, e.g. "dog,cat,car".')
    p.add_argument("--template", default="a photo of a {}.",
                   help="Prompt template for --classes; {} is the class name.")
    p.add_argument("--k", type=int, default=5, help="Number of results.")
    args = p.parse_args()

    # Check arguments before the model loading.
    if args.task == "text2image" and not args.text:
        p.error("text2image needs --text")
    if args.task != "text2image" and not args.image:
        p.error(f"{args.task} needs --image")
    if args.task == "classify":
        if bool(args.classes) == bool(args.cache):
            p.error("classify needs exactly one of --classes or --cache")
    elif not args.cache:
        p.error(f"{args.task} needs --cache (make one with build_cache.py)")
    return args


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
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
    return model, opt


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, opt = load_model(args.ckpt, device)

    # Check was built with the same checkpoint.
    if args.cache:
        cache = torch.load(args.cache, map_location=device)
        if cache["ckpt_hash"] != file_hash(args.ckpt):
            raise ValueError("Cache was built with a different checkpoint.")
        wanted = "image" if args.task == "text2image" else "text"
        if cache["kind"] != wanted:
            raise ValueError(f"{args.task} needs a {wanted} cache.")
        candidates, items = cache["embeddings"].to(device), cache["items"]
    else:
        items = [c.strip() for c in args.classes.split(",") if c.strip()]
        if not items:
            raise ValueError("No class names given.")
        tokenizer = build_tokenizer(opt.model.text.context_length)
        prompts = build_prompts(items, args.template)
        candidates = build_class_features(model, prompts, tokenizer, device)

    # The query. Both encode methods already return normalized embeddings.
    with torch.no_grad():
        if args.task == "text2image":
            tokenizer = build_tokenizer(opt.model.text.context_length)
            query = model.encode_text(tokenizer([args.text]).to(device))
        else:
            transform = build_transform(opt, is_train=False)
            image = Image.open(args.image).convert("RGB")
            query = model.encode_image(transform(image).unsqueeze(0).to(device))

    scores = (query @ candidates.T)[0]
    values, indices = scores.topk(min(args.k, len(items)))
    for rank, (i, v) in enumerate(zip(indices.tolist(), values.tolist()), 1):
        print(f"{rank}. {items[i]}  (similarity {v:.3f})")


if __name__ == "__main__":
    main()
