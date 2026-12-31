import torch
from torch.utils.data import DataLoader
import torchvision.datasets as datasets

from miniclip.engine import topk_recall


def build_zeroshot_dataset(
    data_dir: str,
    transform: callable
) -> datasets.ImageFolder:
    """
    Builds a zero-shot classification dataset.

    Args:
        data_dir (str): Path to the directory containing class subfolders.
        transform (callable): Image preprocessing transformations.

    Returns:
        datasets.ImageFolder: Dataset containing images and their labels.
    """
    return datasets.ImageFolder(root=data_dir, transform=transform)


def build_zeroshot_dataloader(
    data_dir: str,
    transform: callable,
    batch_size: int,
    num_workers: int
) -> DataLoader:
    """
    Builds a DataLoader for zero-shot evaluation.

    Args:
        data_dir (str): Path to the dataset directory.
        transform (callable): Image preprocessing transformations.
        batch_size (int): Number of images per batch.
        num_workers (int): Number of subprocesses used for data loading.

    Returns:
        DataLoader: DataLoader yielding batches of images and labels.
    """
    dataset = build_zeroshot_dataset(data_dir, transform)

    dataloader = DataLoader(
        dataset,
        batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    return dataloader


def evaluate_zeroshot(
    model: torch.nn.Module,
    loader: DataLoader,
    class_features: torch.Tensor,
    device: torch.device
) -> dict[str, float]:
    """
    Evaluates a model using zero-shot classification.

    Args:
        model (torch.nn.Module): Model used for image encoding.
        loader (DataLoader): Evaluation DataLoader.
        class_features (torch.Tensor): Text embeddings representing classes.
            Expected shape: (num_classes, embedding_dim).
        device (torch.device): Device used for inference (CPU or CUDA).

    Returns:
        dict[str, float]: Dictionary containing:
            - top1: Top-1 accuracy in percentage.
            - top5: Top-5 accuracy in percentage.
    """
    model.eval()

    # Accumulators for correct predictions.
    top1_correct = torch.zeros((), device=device, dtype=torch.long)
    top5_correct = torch.zeros((), device=device, dtype=torch.long)

    total = 0

    with torch.no_grad():
        for images, labels in loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Extract image embeddings.
            image_features = model.encode_image(images)

            # Calculate cosine similarity / similarity scores
            # between image embeddings and class text embeddings.
            sim = image_features @ class_features.T

            # Calculate Top-1 and Top-5 correct predictions.
            top1_count, n = topk_recall(sim, labels, 1)
            top5_count, _ = topk_recall(sim, labels, 5)

            top1_correct += top1_count
            top5_correct += top5_count

            total += n

    # Convert accumulated correct predictions into percentages.
    return {
        "top1": (top1_correct / total).item() * 100,
        "top5": (top5_correct / total).item() * 100
    }


def resize_positional_embeddings(
    model: torch.nn.Module,
    new_input: int,
    old_input: int,
    patch_size: int
) -> None:
    """
    Resizes the vision Transformer's positional embeddings.

    Args:
        model (torch.nn.Module): Model containing the vision backbone.
        new_input (int): New input image resolution.
        old_input (int): Original input image resolution.
        patch_size (int): Vision Transformer patch size.

    Returns:
        None: Updates the model's positional embeddings in place.
    """

    with torch.no_grad():

        # Calculate the original and new spatial grid dimensions.
        old_grid_size = old_input // patch_size
        new_grid_size = new_input // patch_size

        dim_emb = model.vision.backbone.pos_embed.size(-1)

        # Separate the CLS token positional embedding.
        cls_pos = model.vision.backbone.pos_embed[:, :1, :].clone()

        # Extract spatial positional embeddings.
        spatial_pos_embed = model.vision.backbone.pos_embed[:, 1:, :].clone()

        # Reshape spatial embeddings into a 2D grid.
        spatial_pos_embed = spatial_pos_embed.reshape(
            1, old_grid_size, old_grid_size, dim_emb
        )

        # Move embedding dimension to the channel dimension.
        spatial_pos_embed = spatial_pos_embed.permute(0, 3, 1, 2)

        # Interpolate positional embeddings to the new resolution.
        spatial_pos_embed = torch.nn.functional.interpolate(
            spatial_pos_embed,
            size=(new_grid_size, new_grid_size),
            mode="bicubic",
            align_corners=False
        )

        # Restore the original embedding dimension order.
        spatial_pos_embed = spatial_pos_embed.permute(0, 2, 3, 1)

        # Flatten spatial dimensions and concatenate the CLS embedding.
        model.vision.backbone.pos_embed = torch.nn.Parameter(
            torch.concat([
                cls_pos,
                torch.flatten(spatial_pos_embed, 1, 2)
            ], 1)
        )


def get_predictions(
    model: torch.nn.Module,
    images: torch.Tensor,
    class_features: torch.Tensor,
    device: torch.device
) -> torch.Tensor:
    """
    Predicts class labels using zero-shot classification.

    Args:
        model (torch.nn.Module): Model used for image encoding.
        images (torch.Tensor): Input image batch.
            Expected shape: (batch_size, channels, height, width).
        class_features (torch.Tensor): Text embeddings representing classes.
            Expected shape: (num_classes, embedding_dim).
        device (torch.device): Device used for inference.

    Returns:
        torch.Tensor: Predicted class indices.
            Shape: (batch_size,).
    """

    model.eval()

    with torch.no_grad():

        images = images.to(device, non_blocking=True)

        # Extract image embeddings.
        image_features = model.encode_image(images)

        # Calculate similarity scores against all class embeddings.
        sim = image_features @ class_features.T

        # Select the class with the highest similarity score.
        pred = torch.argmax(sim, dim=1)

    return pred


def build_prompts(
    class_names: list[str],
    template: str
) -> list[str]:
    """
    Generates text prompts for zero-shot classification.

    Args:
        class_names (list[str]): List of class names.
        template (str): Prompt template containing a {} placeholder.

    Returns:
        list[str]: Generated text prompts.

    Example:
        class_names = ["cat", "dog"]
        template = "A photo of a {}."

        Output:
            ["A photo of a cat.", "A photo of a dog."]
    """

    prompts = [template.format(c) for c in class_names]

    return prompts


def build_class_features(
    model: torch.nn.Module,
    prompts: list[str],
    tokenizer: callable,
    device: torch.device
) -> torch.Tensor:
    """
    Generates text embeddings for zero-shot classification.

    Args:
        model (torch.nn.Module): Model used for text encoding.
        prompts (list[str]): Text prompts representing each class.
        tokenizer (callable): Tokenizer used to convert prompts into tokens.
        device (torch.device): Device used for inference.

    Returns:
        torch.Tensor: Text embeddings for all classes.
            Shape: (num_classes, embedding_dim).
    """

    model.eval()

    with torch.no_grad():

        # Convert text prompts into token IDs.
        tokens = tokenizer(prompts).to(device)

        # Encode tokens into text embeddings.
        return model.encode_text(tokens)