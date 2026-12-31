import torch
import argparse
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from miniclip.model import build_model
from miniclip.zero_shot import (
    build_prompts,
    build_class_features,
    evaluate_zeroshot,
    build_zeroshot_dataloader,
    get_predictions
)
from miniclip.plot import plot_predictions
from miniclip.data import build_transform, build_tokenizer

import matplotlib.pyplot as plt


def main() -> None:
    """
    Evaluates a trained MiniCLIP model on a zero-shot classification dataset.

    The evaluation pipeline:
        1. Parses command-line arguments.
        2. Loads the model checkpoint and configuration.
        3. Reconstructs the model and loads trained weights.
        4. Builds the evaluation dataloader.
        5. Generates text prompts and class embeddings.
        6. Evaluates Top-1 and Top-5 accuracy.
        7. Generates and saves sample predictions.

    Args:
        None

    Returns:
        None: Prints evaluation metrics and saves predictions.png.
    """

    # --------------------------------------------------
    # Argument parsing
    # --------------------------------------------------

    p = argparse.ArgumentParser(
        description="Evaluate a trained MiniCLIP checkpoint on zero-shot classification."
    )

    p.add_argument(
        "--ckpt",
        required=True,
        help="Path to the model checkpoint (e.g. checkpoints/best.pt)."
    )

    p.add_argument(
        "--data_dir",
        required=True,
        help="Directory containing the dataset images."
    )

    p.add_argument(
        "--template",
        type=str,
        default="This image contains a {}.",
        help="Zero-shot prompt template. Use {} as the class label."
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

    # Parse command-line arguments.
    args = p.parse_args()

    # Ensure the prompt template contains a class-name placeholder.
    assert "{}" in args.template, "Must include {}"

    # --------------------------------------------------
    # Device and checkpoint loading
    # --------------------------------------------------

    # Select GPU if available, otherwise use CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load checkpoint and move tensors to the selected device.
    ckpt = torch.load(args.ckpt, map_location=device)

    # Reconstruct the model configuration from the checkpoint.
    opt = OmegaConf.create(ckpt["config"])

    # Build the MiniCLIP model using the saved configuration.
    model = build_model(opt).to(device)

    # --------------------------------------------------
    # Optional pretrained vision backbone
    # --------------------------------------------------

    # Retrieve pretrained vision backbone configuration.
    p = opt.model.get("pretrained", None)

    if p:
        from transformers import ViTForImageClassification

        # Load pretrained Hugging Face ViT weights.
        hf = ViTForImageClassification.from_pretrained(p.name)

        # Attach pretrained weights to the vision encoder.
        # Optionally lock/freeze the pretrained backbone.
        model.vision.attach_pretrained(hf, lock=p.lock)

        model.to(device)

    # Load the trained MiniCLIP checkpoint weights.
    model.load_state_dict(ckpt["model"])

    # --------------------------------------------------
    # Dataset preprocessing
    # --------------------------------------------------

    # Retrieve normalization parameters saved during training.
    mean = ckpt["mean"]
    std = ckpt["std"]

    # Build the zero-shot evaluation dataloader.
    # Training augmentation is disabled for evaluation.
    dataloader = build_zeroshot_dataloader(
        args.data_dir,
        build_transform(opt, False),
        args.batch_size,
        args.num_workers
    )

    # Extract class names from ImageFolder subdirectories.
    class_names = dataloader.dataset.classes

    # Build the tokenizer using the configured text context length.
    tokenizer = build_tokenizer(opt.model.text.context_length)

    # --------------------------------------------------
    # Zero-shot classification
    # --------------------------------------------------

    # Generate one text prompt for each dataset class.
    prompts = build_prompts(class_names, args.template)

    # Encode prompts into text embeddings.
    # Each embedding represents one candidate class.
    class_features = build_class_features(
        model,
        prompts,
        tokenizer,
        device
    )

    # Evaluate the model using Top-1 and Top-5 accuracy.
    stats = evaluate_zeroshot(
        model,
        dataloader,
        class_features,
        device
    )

    # Print evaluation metrics.
    print(stats)

    # --------------------------------------------------
    # Sample predictions and visualization
    # --------------------------------------------------

    # Build a separate dataloader for qualitative inspection.
    # A fixed seed ensures reproducible sample selection.
    sample_loader = DataLoader(
        dataloader.dataset,
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )

    # Retrieve one batch of sample images and ground-truth labels.
    images, targets = next(iter(sample_loader))

    # Generate zero-shot predictions for the sample images.
    preds = get_predictions(
        model,
        images,
        class_features,
        device
    )

    # Visualize predictions alongside ground-truth labels.
    fig = plot_predictions(
        images,
        preds,
        targets,
        class_names,
        mean,
        std
    )

    # Save the visualization to disk.
    fig.savefig("predictions.png", dpi=150)

    # Release the Matplotlib figure.
    plt.close(fig)


# Execute main() only when this file is run directly.
if __name__ == "__main__":
    main()