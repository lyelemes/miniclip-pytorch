"""FastAPI service for zero-shot classification and image/text retrieval.

Environment variables:
    CKPT           model checkpoint (required)
    IMAGE_CACHE    cache of image embeddings, for /text2image (optional)
    CAPTION_CACHE  cache of caption embeddings, for /image2text (optional)
"""

import io
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from deployment.predict import file_hash, load_model
from miniclip.data import build_tokenizer, build_transform
from miniclip.zero_shot import build_class_features

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
state = {}


def load_cache(path, kind, ckpt_hash, device):
    cache = torch.load(path, map_location=device)
    if cache["ckpt_hash"] != ckpt_hash:
        raise RuntimeError(f"{path} was built with a different checkpoint.")
    if cache["kind"] != kind:
        raise RuntimeError(f"{path} is not a {kind} cache.")
    return cache


@asynccontextmanager
async def lifespan(app):
    # Load everything once, at startup.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.environ["CKPT"]
    model, opt = load_model(ckpt_path, device)
    state.update(
        device=device,
        model=model,
        tokenizer=build_tokenizer(opt.model.text.context_length),
        transform=build_transform(opt, is_train=False),
    )
    ckpt_hash = file_hash(ckpt_path)
    for name, kind, env in (("images", "image", "IMAGE_CACHE"),
                            ("captions", "text", "CAPTION_CACHE")):
        if os.environ.get(env):
            state[name] = load_cache(os.environ[env], kind, ckpt_hash, device)
    yield
    state.clear()


app = FastAPI(title="MiniCLIP", lifespan=lifespan)


def encode_upload(file: UploadFile):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read the file as an image.")
    batch = state["transform"](image).unsqueeze(0).to(state["device"])
    with torch.no_grad():
        return state["model"].encode_image(batch)


def topk(query, candidates, items, k):
    scores = (query @ candidates.to(query.device).T)[0]
    values, indices = scores.topk(max(1, min(k, len(items))))
    return [{"item": items[i], "similarity": round(v, 4)}
            for i, v in zip(indices.tolist(), values.tolist())]


def require_cache(name, env):
    if name not in state:
        raise HTTPException(503, f"No cache loaded. Set {env} and restart.")
    return state[name]


@app.get("/health")
def health():
    return {"status": "ok", "device": state["device"],
            "image_cache": "images" in state, "caption_cache": "captions" in state}


@app.post("/classify")
def classify(file: UploadFile = File(...),
             classes: str = Form(..., description="Comma-separated, e.g. dog,cat,car"),
             template: str = Form("a photo of a {}."),
             k: int = Form(5)):
    names = [c.strip() for c in classes.split(",") if c.strip()]
    if not names or len(names) > 1000:
        raise HTTPException(400, "Give between 1 and 1000 class names.")
    if "{}" not in template:
        raise HTTPException(400, "The template must contain {}.")
    query = encode_upload(file)
    # replace() rather than str.format(), since the template comes from the user
    prompts = [template.replace("{}", name) for name in names]
    features = build_class_features(state["model"], prompts,
                                    state["tokenizer"], state["device"])
    return {"results": topk(query, features.detach(), names, k)}


@app.post("/image2text")
def image2text(file: UploadFile = File(...), k: int = Form(5)):
    cache = require_cache("captions", "CAPTION_CACHE")
    query = encode_upload(file)
    return {"results": topk(query, cache["embeddings"], cache["items"], k)}


@app.post("/text2image")
def text2image(text: str = Form(...), k: int = Form(5)):
    cache = require_cache("images", "IMAGE_CACHE")
    with torch.no_grad():
        tokens = state["tokenizer"]([text]).to(state["device"])
        query = state["model"].encode_text(tokens)
    # Return file names only, not server paths.
    names = [os.path.basename(p) for p in cache["items"]]
    return {"results": topk(query, cache["embeddings"], names, k)}
