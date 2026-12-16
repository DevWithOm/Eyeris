"""Isolated research training pipeline for IDRiD lesion segmentation.

Safeguards:
- Freezes the 43/11 image-level train/val split (seed=42) and persists exact image IDs
  in ``dataset_manifest.json`` under ``outputs/research/segmentation/idrid/<experiment>/``.
- Strictly never accesses the 27 held-out official test images.
- Validates on full-image sliding-window reconstructions on the 11 validation images.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from torch.utils.data import DataLoader

from research.vision.segmentation.evaluate import evaluate_full_images_sliding_window
from research.vision.segmentation.idrid_dataset import (
    IDRiDFullImageDataset,
    build_idrid_split,
)
from research.vision.segmentation.idrid_patch_dataset import IDRiDPatchDataset
from research.vision.segmentation.model import (
    ResearchSegmentationLoss,
    ResearchUNet,
    save_research_checkpoint,
    seed_everything,
)


def load_experiment_config(config_path: Path, experiment_name: str | None = None) -> tuple[str, Dict[str, Any]]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_name = experiment_name or raw["default_experiment"]
    if exp_name not in raw["experiments"]:
        raise KeyError(f"Experiment {exp_name!r} not found in {config_path}")
    return exp_name, raw["experiments"][exp_name]


def _validate_output_root(output_root: Path) -> None:
    norm = output_root.as_posix()
    if "outputs/research/segmentation/idrid" not in norm:
        raise ValueError(
            f"Experiment outputs must remain under outputs/research/segmentation/idrid/, got {output_root}"
        )


def build_experiment_manifest(
    exp_name: str,
    cfg: Dict[str, Any],
    splits: Dict[str, List[str]],
    train_patch_ds: IDRiDPatchDataset,
) -> Dict[str, Any]:
    patch_type_counts = dict(collections.Counter(s.patch_type for s in train_patch_ds.patch_specs))
    return {
        "experiment_name": exp_name,
        "seed": cfg["seed"],
        "val_fraction": cfg["val_fraction"],
        "splits": {
            "train_count": len(splits["train"]),
            "val_count": len(splits["val"]),
            "test_count_excluded": len(splits["test"]),
            "train_image_ids": splits["train"],
            "val_image_ids": splits["val"],
            "test_access_blocked": True,
        },
        "training_patches": {
            "mode": cfg["patches"]["train_mode"],
            "patch_size": cfg["patches"]["patch_size"],
            "total_patches": len(train_patch_ds),
            "patch_type_distribution": patch_type_counts,
        },
    }


def run_experiment(
    config_path: Path,
    experiment_name: str | None = None,
    device: str | None = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    exp_name, cfg = load_experiment_config(config_path, experiment_name)
    out_dir = Path(cfg["output_root"])
    _validate_output_root(out_dir)

    seed = int(cfg["seed"])
    seed_everything(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    splits = build_idrid_split(
        root_dir=cfg["dataset_root"],
        val_fraction=float(cfg["val_fraction"]),
        seed=seed,
    )
    train_patch_ds = IDRiDPatchDataset(
        root_dir=cfg["dataset_root"],
        split="train",
        mode=cfg["patches"]["train_mode"],
        patch_size=int(cfg["patches"]["patch_size"]),
        overlap=int(cfg["patches"]["overlap"]),
        samples_per_lesion=int(cfg["patches"]["samples_per_lesion"]),
        bg_samples=int(cfg["patches"]["bg_samples"]),
        val_fraction=float(cfg["val_fraction"]),
        seed=seed,
        classes=cfg["model"]["classes"],
    )
    val_full_ds = IDRiDFullImageDataset(
        root_dir=cfg["dataset_root"],
        split="val",
        val_fraction=float(cfg["val_fraction"]),
        seed=seed,
        classes=cfg["model"]["classes"],
    )

    assert train_patch_ds.parent_image_ids.isdisjoint(splits["test"])
    assert set(val_full_ds.image_ids).isdisjoint(splits["test"])

    manifest = build_experiment_manifest(exp_name, cfg, splits, train_patch_ds)
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    e_cfg = cfg["evaluation"]

    model = ResearchUNet(
        in_channels=int(m_cfg["in_channels"]),
        num_classes=int(m_cfg["num_classes"]),
        base_channels=int(m_cfg["base_channels"]),
        bilinear=bool(m_cfg["bilinear"]),
        dropout=float(m_cfg["dropout"]),
        classes=m_cfg["classes"],
    ).to(dev)

    criterion = ResearchSegmentationLoss(
        loss_type=str(t_cfg["loss_type"]),
        alpha=float(t_cfg["alpha_primary"]),
        beta=float(t_cfg["beta_dice"]),
        smooth=float(t_cfg["dice_smooth"]),
        pos_weight=t_cfg.get("pos_weight"),
        num_classes=int(m_cfg["num_classes"]),
    ).to(dev)

    if dry_run:
        loader = DataLoader(train_patch_ds, batch_size=min(2, len(train_patch_ds)), shuffle=False)
        batch = next(iter(loader))
        imgs = batch["image"].to(dev)
        masks = batch["masks"].to(dev)
        valids = batch["mask_valid"].to(dev)
        logits = model(imgs)
        losses = criterion(logits, masks, valids)
        losses["loss"].backward()
        return {
            "status": "DRY_RUN_READY",
            "experiment": exp_name,
            "device": dev,
            "logits_shape": list(logits.shape),
            "loss": float(losses["loss"].item()),
            "manifest": manifest,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best_model.pt").exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment checkpoint at {out_dir / 'best_model.pt'}")
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "experiment_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cached_val_items = [val_full_ds[i] for i in range(len(val_full_ds))]
    cpu_criterion = ResearchSegmentationLoss(
        loss_type=str(t_cfg["loss_type"]),
        alpha=float(t_cfg["alpha_primary"]),
        beta=float(t_cfg["beta_dice"]),
        smooth=float(t_cfg["dice_smooth"]),
        pos_weight=t_cfg.get("pos_weight"),
        num_classes=int(m_cfg["num_classes"]),
    )

    train_loader = DataLoader(
        train_patch_ds,
        batch_size=int(t_cfg["batch_size"]),
        shuffle=True,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )
    use_amp = bool(t_cfg["use_amp"]) and dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: List[Dict[str, Any]] = []
    best_val_dice = -1.0
    best_epoch = 0
    patience = int(t_cfg["early_stopping_patience"])
    no_improve = 0
    early_stopped = False

    for epoch in range(1, int(t_cfg["epochs"]) + 1):
        t0 = time.perf_counter()
        if dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        model.train()
        total_loss = 0.0
        for batch in train_loader:
            imgs = batch["image"].to(dev)
            masks = batch["masks"].to(dev)
            valids = batch["mask_valid"].to(dev)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                losses = criterion(logits, masks, valids)
            scaler.scale(losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(losses["loss"].item())

        val_metrics = evaluate_full_images_sliding_window(
            model=model,
            dataset=val_full_ds,
            device=dev,
            patch_size=int(e_cfg["patch_size"]),
            overlap=int(e_cfg["overlap"]),
            threshold=float(e_cfg["threshold"]),
            tile_batch_size=int(e_cfg["tile_batch_size"]),
            allow_test_eval=False,
            include_auprc=False,
            cached_items=cached_val_items,
            criterion=cpu_criterion,
        )
        duration_s = round(time.perf_counter() - t0, 2)
        peak_mem_mb = (
            round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
            if dev.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )
        train_loss_avg = round(total_loss / max(len(train_loader), 1), 4)
        record = {
            "epoch": epoch,
            "duration_s": duration_s,
            "peak_gpu_mem_mb": peak_mem_mb,
            "train_loss": train_loss_avg,
            "val_loss": val_metrics.get("val_loss"),
            "val_metrics": val_metrics,
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{int(t_cfg['epochs']):02d} [{duration_s:.1f}s | {peak_mem_mb:.0f} MB] "
            f"train_loss={train_loss_avg:.4f} val_loss={val_metrics.get('val_loss', 0.0):.4f} "
            f"val_dice={val_metrics['mean_dice']:.4f} "
            f"(MA={val_metrics.get('dice_MA', 0.0):.4f} HE={val_metrics.get('dice_HE', 0.0):.4f} "
            f"EX={val_metrics.get('dice_EX', 0.0):.4f} SE={val_metrics.get('dice_SE', 0.0):.4f})",
            flush=True,
        )

        if val_metrics["mean_dice"] > best_val_dice:
            best_val_dice = val_metrics["mean_dice"]
            best_epoch = epoch
            no_improve = 0
            save_research_checkpoint(
                path=out_dir / "best_model.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_metrics=val_metrics,
                extra_metadata={"experiment_name": exp_name, "seed": seed},
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                early_stopped = True
                break

    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Reload best checkpoint and compute final validation metrics with AUPRC
    from research.vision.segmentation.model import load_research_checkpoint
    best_model, _ = load_research_checkpoint(out_dir / "best_model.pt", device=dev)
    final_val_metrics = evaluate_full_images_sliding_window(
        model=best_model,
        dataset=val_full_ds,
        device=dev,
        patch_size=int(e_cfg["patch_size"]),
        overlap=int(e_cfg["overlap"]),
        threshold=float(e_cfg["threshold"]),
        tile_batch_size=int(e_cfg["tile_batch_size"]),
        allow_test_eval=False,
        include_auprc=True,
        cached_items=cached_val_items,
        criterion=cpu_criterion,
    )
    (out_dir / "final_val_metrics.json").write_text(json.dumps(final_val_metrics, indent=2), encoding="utf-8")

    # Save training & validation curves
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    ep = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(ep, [h["train_loss"] for h in history], label="Train Loss", marker="o", markersize=3)
    ax1.plot(ep, [h["val_loss"] for h in history], label="Val Loss", marker="s", markersize=3)
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.4)
    ax1.legend()

    ax2.plot(ep, [h["val_metrics"]["mean_dice"] for h in history], label="Val Mean Dice", marker="o", markersize=3)
    ax2.plot(ep, [h["val_metrics"]["mean_iou"] for h in history], label="Val Mean IoU", marker="^", markersize=3)
    ax2.set_title("Validation Full-Image Dice & IoU")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.grid(True, alpha=0.4)
    ax2.legend()
    plt.tight_layout()
    fig.savefig(plots_dir / "loss_and_dice_curves.png", dpi=160)
    plt.close(fig)

    return {
        "status": "COMPLETED",
        "experiment": exp_name,
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "early_stopped": early_stopped,
        "epochs_trained": len(history),
        "peak_gpu_mem_mb": max((h["peak_gpu_mem_mb"] for h in history), default=0.0),
        "final_val_metrics": final_val_metrics,
        "output_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train isolated IDRiD research U-Net.")
    parser.add_argument("--config", type=str, default="research/vision/segmentation/config.yaml")
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = run_experiment(
        config_path=Path(args.config),
        experiment_name=args.experiment,
        device=args.device,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
