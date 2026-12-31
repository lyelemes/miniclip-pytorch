import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch, os, pandas as pd
from PIL import Image
import open_clip
import random
import torchvision.datasets as datasets


def build_transform(opt, is_train: bool) -> transforms.Compose:
    """
    Builds image transformations for training or evaluation.

    Args:
        - opt: configuration object containing data settings
        - is_train: whether to apply training augmentations (bool)

    Returns:
        - transform: composed image transformations (transforms.Compose)
    """
    d = opt.data
    interp = transforms.InterpolationMode.BICUBIC

    if is_train:
        crop_scale = tuple(d.get("crop_scale", (0.5, 1.0)))
        jitter = float(d.get("color_jitter", 0.0))

        tf = [transforms.RandomResizedCrop(d.input_size, scale=crop_scale, interpolation=interp)]
        if jitter > 0:
            tf.append(transforms.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter))
    
    else: # In eval mode, resize via interpolation, then apply a center crop.
        tf = [transforms.Resize(d.input_size, interpolation=interp),
              transforms.CenterCrop(d.input_size)]

    return transforms.Compose(tf + [transforms.ToTensor(),
                                    transforms.Normalize(d.mean, d.std)])


def build_tokenizer(context_length: int):
    """
    Creates the OpenCLIP tokenizer.
    Uses the OpenCLIP implementation:
    https://github.com/mlfoundations/open_clip

    Args:
        - context_length: maximum number of tokens per text input (int)

    Returns:
        - tokenizer: OpenCLIP tokenizer for ViT-B-32
    """
    return open_clip.get_tokenizer('ViT-B-32', context_length=context_length)


def load_caps(captions_path: str) -> pd.Series:
    """
    Loads image captions from a text file and groups them by image ID.

    Each line in the text file contains an image ID followed by a caption, separated
    by a tab. The image ID may include a '#n' suffix (e.g. '#0'),
    which is removed to obtain the original image filename.

    Args:
        - captions_path: path to the captions text file (str)

    Returns:
        - caps: pandas Series indexed by image ID, where each entry
            contains a list of captions for that image
            (Series values: list[str])
    """
    rows = []

    with open(captions_path, "r", encoding="utf-8") as f:
        for line in f:
            img_id, cap = line.strip().split("\t", 1)
            img_id = img_id.split("#", 1)[0]
            rows.append({
                "img_id": img_id, 
                "cap": cap
            })

    caps_df = pd.DataFrame(rows)

    caps = caps_df.groupby("img_id")["cap"].apply(list)

    return caps


def read_split(split_path: str) -> list[str]:
    """
    Reads image IDs from a dataset split file.

    Args:
        - split_path: path to the split text file (str)

    Returns:
        - split_img_ids: list of image IDs (list[str])
    """
    with open(split_path, "r", encoding="utf-8") as f:
        split_img_ids = [line.strip() for line in f if line.strip()]

    return split_img_ids


def build_dataset(opt, captions_path: str, split_path: str, split: str) -> "ImageCaptionDataset":
    """
    Builds an image-caption dataset for a specific split.

    Args:
        - opt: configuration object containing data and model settings
        - captions_path: path to the file with all captions (str)
        - split_path: path to the file containing image IDs for the split (str)
        - split: dataset split ("train", "val", or "test")

    Returns:
        - dataset: ImageCaptionDataset containing images and their captions
    """
    all_caps = load_caps(captions_path)

    split_img_ids = read_split(split_path)

    assert len(set(split_img_ids)) == len(split_img_ids), "duplicate names in split txt"

    split_caps = all_caps.loc[split_img_ids]

    return ImageCaptionDataset(split_caps,
                               img_dir=opt.data.img_dir,
                               transform=build_transform(opt, split=="train"),
                               tokenizer=build_tokenizer(opt.model.text.context_length),
                               is_train=(split=="train"))


class ImageCaptionDataset(torch.utils.data.Dataset):
    """
    Dataset for loading images and their corresponding captions.
    
    During training, one random caption is selected per image.
    During evaluation, all captions associated with an image are returned.
    """

    def __init__(self, split_caps: pd.Series, img_dir: str,
                 transform: transforms.Compose, tokenizer, is_train: bool):
        """
        Initializes the image-caption dataset.

        Args:
            - split_caps: pandas Series containing image IDs and their captions
                          Each value is a list[str]
            - img_dir: directory containing the image files (str)
            - transform: image preprocessing pipeline (transforms.Compose)
            - tokenizer: OpenCLIP tokenizer (callable)
            - is_train: whether the dataset is used for training (bool)

        Attributes:
            - names: image filenames (list[str])
            - captions: captions for each image (list[list[str]])
            - img_dir: image directory (str)
            - transform: image transformation pipeline
            - tokenizer: text tokenizer
            - is_train: training mode flag (bool)
        """
        self.names = list(split_caps.index)
        self.captions = list(split_caps.values)

        self.img_dir = img_dir
         
        self.transform = transform
        self.tokenizer = tokenizer

        self.is_train = is_train 

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieves an image-caption pair using an index.

        Args:
            - idx: index of the image in the dataset (int)

        Returns:
            - img: transformed image tensor (Tensor, shape: [3, H, W])
            - text tokens:
                - Training: tokenized randomly selected caption
                  (Tensor, shape: [context_length])
                - Evaluation: tokenized captions for the image
                  (Tensor, shape: [num_captions, context_length])
        """
        img = self.transform(Image.open(os.path.join(self.img_dir, self.names[idx])).convert("RGB"))

        caps = self.captions[idx]

        if self.is_train:
            cap = random.choice(caps)
            return img, self.tokenizer(cap)[0]
    
        return img, self.tokenizer(caps)

        
    def __len__(self) -> int:
        """
        Returns the number of images in the dataset.

        Returns:
            - length: total number of images (int)
        """
        return len(self.names)


def build_dataloader(opt, split: str) -> DataLoader:
    """
    Creates a PyTorch DataLoader for a specific dataset split.

    Args:
        - opt: configuration object containing dataset settings
        - split: dataset split, either "train", "val", or "test" (str)

    Returns:
        - dataloader: PyTorch DataLoader providing batches of images and captions

    DataLoader settings:
        - batch_size: number of samples per batch (int)
        - shuffle: randomly shuffles samples during training (bool)
        - drop_last: drops the final incomplete batch during training (bool)
        - num_workers: number of subprocesses for data loading (int)
        - pin_memory: enables pinned memory for faster GPU transfers (bool)
        - persistent_workers: keeps workers alive between epochs (bool)
    """
    assert split in ["train", "val", "test"], "split must train, val or test"
    
    d = opt.data

    paths = {"train": d.train_split_path, "val": d.val_split_path, "test": d.test_split_path}

    dataset = build_dataset(opt, d.captions_path, paths[split], split)

    return DataLoader(
        dataset, 
        d.batch_size,
        shuffle=(split == "train"),
        drop_last=(split == "train"),
        num_workers=d.num_workers,
        pin_memory=True,
        persistent_workers=d.num_workers>0,
    )
