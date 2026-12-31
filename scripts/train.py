import torch, time, os, argparse, torch.utils.tensorboard
from omegaconf import OmegaConf

from miniclip.data import build_dataloader
from miniclip.model import build_model
from miniclip.loss import clip_loss
from miniclip import utils

from miniclip.engine import train_one_epoch, evaluate


def train(opt, run_dir: str, resume: str | None = None) -> None:
    """
    Runs the CLIP model training and validation pipeline.

    Initializes the model, dataloaders, optimizer, learning-rate scheduler,
    and TensorBoard writer. Supports resuming from a saved checkpoint,
    evaluates the model periodically, and saves both the best and latest
    training checkpoints.

    Args:
        - opt: configuration object containing data, model, and training
               settings
        - run_dir: directory where TensorBoard logs and checkpoints
                   will be stored
        - resume: optional path to a checkpoint from which training
                  should resume (None by default)

    Notes:
        - device: computation device (CUDA if available, otherwise CPU)
        - train_loader: training dataloader
        - val_loader: validation dataloader
        - model: initialized CLIP model
        - optimizer: AdamW optimizer with configured parameter groups
        - scheduler: sequential warmup and cosine learning-rate scheduler
        - criterion: CLIP contrastive loss function
        - best_rsum: best validation recall sum recorded during training
        - start_epoch: epoch from which training resumes
        - Training statistics are logged to TensorBoard.
        - best.pt stores the checkpoint with the highest validation rsum.
        - last.pt stores the latest training checkpoint.
    """

    writer = torch.utils.tensorboard.SummaryWriter(os.path.join(run_dir, "tb"))

    t = opt.train
    d = opt.data

    best_rsum = -1.0
    start_epoch = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = build_dataloader(opt, "train")
    val_loader = build_dataloader(opt, "val")

    model = build_model(opt).to(device)

    p = opt.model.get("pretrained", None)
    if p:
        from transformers import ViTForImageClassification
        hf = ViTForImageClassification.from_pretrained(p.name)
        model.vision.attach_pretrained(hf, lock=p.lock)
        model.to(device)

    optimizer = utils.build_optimizer(model, opt)

    steps_per_epoch = len(train_loader)
    warmup_steps = steps_per_epoch * t.warmup_epochs
    total_steps = steps_per_epoch * t.epochs

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.05,
        end_factor=1.0,
        total_iters=warmup_steps,
    )

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps-warmup_steps,
        eta_min=t.min_lr,
    )

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], [warmup_steps],
    )

    if resume:
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        best_rsum = ckpt["best_metric"]
        start_epoch = ckpt["epoch"]

    criterion = clip_loss

    for epoch in range(start_epoch, t.epochs):

        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, t.grad_clip, t.amp
        )

        log = {f"train/{k}": v for k, v in train_stats.items()}

        if (epoch+1) % t.val_check_interval == 0 or (epoch+1) == t.epochs:

            val_stats = evaluate(model, val_loader, device)

            log.update({f"val/{k}": v for k, v in val_stats.items()})

        print(
            f"epoch {epoch+1}/{t.epochs} | " +
            " | ".join(f"{k} {v:.4g}" for k, v in log.items())
        )

        if "val/rsum" in log:
            if best_rsum < log["val/rsum"]:
                best_rsum = log["val/rsum"]
                utils.save_checkpoint(
                    f"{run_dir}/best.pt", model, optimizer, scheduler,
                    epoch+1, opt, "rsum", best_rsum
                )

        for k, v in log.items():
            writer.add_scalar(k, v, epoch + 1)

        utils.save_checkpoint(
            f"{run_dir}/last.pt", model, optimizer, scheduler,
            epoch+1, opt, "rsum", best_rsum
        )

    writer.close()


if __name__ == "__main__":
    """
    Command-line entry point for configuring and starting CLIP training.

    Parses configuration and runtime arguments, merges configuration
    overrides, prepares the run directory, sets random seeds, saves the
    merged configuration, and starts training.

    Command-line arguments:
        - --config: path to the YAML configuration file
        - --resume: optional checkpoint path for resuming training
        - --run_dir: optional output directory for logs and checkpoints
        - --override: optional list of configuration overrides
                      (e.g. train.lr=5e-4)
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--run_dir", default=None)
    parser.add_argument("--override", nargs="*", default=[])   # e.g. train.lr=5e-4
    args = parser.parse_args()

    opt = OmegaConf.merge(
        OmegaConf.load(args.config),
        OmegaConf.from_dotlist(args.override)
    )

    if args.run_dir:
        run_dir = args.run_dir
    else:
        name = os.path.splitext(os.path.basename(args.config))[0]
        run_dir = os.path.join(
            "checkpoints", name, time.strftime("%Y%m%d_%H%M%S")
        )

    os.makedirs(run_dir, exist_ok=True)

    utils.set_seed(opt.seed)

    if not os.path.exists(os.path.join(run_dir, "config.yaml")):
        OmegaConf.save(
            opt, os.path.join(run_dir, "config.yaml")
        )   # merged config, so the lr is recorded

    print("run_dir:", run_dir, flush=True)

    train(opt, run_dir, args.resume)