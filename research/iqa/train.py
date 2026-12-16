"""
Reproducible training pipeline for Task 2.3 binary retinal IQA models
(MobileNetV3-Large and EfficientNet-B0).

Strict safeguards:
- Uses ONLY official `train` and `validation` splits during training, early stopping,
  checkpoint selection, and validation temperature calibration.
- Never modifies `src/vision/quality.py`, `integration/model_orchestrator.py`, or
  production DR classifier weights (`ai_models/classification/`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from research.iqa.config import (
    IQADataConfig,
    IQAExperimentConfig,
    IQAModelConfig,
    IQATrainConfig,
    IQATransformConfig,
    collect_dependency_versions,
)
from research.iqa.dataset import (
    IQA_CLASS_NAMES,
    DeepDRiDIQADataset,
    compute_binary_class_weights,
    load_and_validate_manifest,
)
from research.iqa.evaluate import evaluate_learned_checkpoint
from research.iqa.inference import resolve_torch_device
from research.iqa.metrics import TemperatureScaler, compute_binary_iqa_metrics
from research.iqa.models import (
    build_iqa_model,
    count_parameters,
    set_backbone_trainable,
    split_backbone_and_head_params,
)
from research.iqa.transforms import (
    build_base_resize_transform,
    build_eval_transforms,
    build_post_resize_eval_transforms,
    build_post_resize_train_transforms,
    build_train_transforms,
    describe_preprocessing,
)


def set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _selection_score(metrics: dict[str, Any], metric_name: str, val_loss: float) -> float:
    if metric_name == "val_loss":
        return -float(val_loss)
    if metric_name == "val_auroc":
        auroc = metrics["ranking_metrics"].get("auroc_gradable")
        return float(auroc) if auroc is not None else float(metrics["per_class"]["macro_f1"] or 0.0)
    return float(metrics["per_class"]["macro_f1"] or 0.0)


def _run_eval_pass(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, torch.Tensor, list[int]]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    logits_list: list[torch.Tensor] = []
    labels_list: list[int] = []

    with torch.no_grad():
        for x_batch, y_batch, _meta in loader:
            x_dev = x_batch.to(device, non_blocking=True)
            y_dev = y_batch.long().to(device, non_blocking=True)
            logits = model(x_dev)
            loss = criterion(logits, y_dev)
            bs = x_dev.size(0)
            total_loss += float(loss.item()) * bs
            total_items += bs
            logits_list.append(logits.detach().cpu())
            labels_list.extend(int(v) for v in y_batch.tolist())

    mean_loss = total_loss / max(1, total_items)
    all_logits = torch.cat(logits_list, dim=0) if logits_list else torch.empty((0, 2))
    return mean_loss, all_logits, labels_list


def run_iqa_training(
    cfg: IQAExperimentConfig,
    project_root: Path = PROJECT_ROOT,
    evaluate_test_after_train: bool = True,
) -> dict[str, Any]:
    """
    Execute full reproducible IQA training, validation checkpoint selection,
    optional validation-only temperature calibration, and artifact persistence.
    """
    cfg.validate()
    set_reproducible_seed(cfg.train.seed)
    device = resolve_torch_device(cfg.train.device)
    amp_enabled = bool(cfg.train.use_amp and device.type == "cuda")

    out_dir = Path(cfg.train.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_dir / "config.json")

    loaded = load_and_validate_manifest(cfg.data, project_root=project_root, verify_images_exist=True)
    train_records = loaded["splits"]["train"]
    val_records = loaded["splits"]["validation"]
    if not train_records or not val_records:
        raise ValueError("Both train and validation splits must be non-empty.")

    base_resize_tf = build_base_resize_transform(cfg.transforms)
    post_train_tf = build_post_resize_train_transforms(cfg.transforms)
    post_eval_tf = build_post_resize_eval_transforms(cfg.transforms)

    use_ram_cache = cfg.data.num_workers == 0 and (len(train_records) + len(val_records)) <= 5000
    if use_ram_cache:
        train_ds = DeepDRiDIQADataset(train_records, transform=post_train_tf, base_resize_transform=base_resize_tf)
        val_ds = DeepDRiDIQADataset(val_records, transform=post_eval_tf, base_resize_transform=base_resize_tf)
    else:
        train_ds = DeepDRiDIQADataset(train_records, transform=build_train_transforms(cfg.transforms))
        val_ds = DeepDRiDIQADataset(val_records, transform=build_eval_transforms(cfg.transforms))

    generator = torch.Generator()
    generator.manual_seed(cfg.train.seed)
    pin_mem = bool(device.type == "cuda" and cfg.data.pin_memory)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=pin_mem,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=pin_mem,
    )

    model = build_iqa_model(cfg.model).to(device)
    if cfg.model.freeze_backbone_epochs > 0:
        set_backbone_trainable(model, False)

    backbone_params, head_params = split_backbone_and_head_params(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": cfg.train.backbone_learning_rate},
            {"params": head_params, "lr": cfg.train.learning_rate},
        ],
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.train.epochs))
    grad_scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    train_labels = [int(r["gt_overall_quality"]) for r in train_records]
    class_weights_tensor: torch.Tensor | None = None
    if cfg.train.use_class_weights:
        class_weights_tensor = compute_binary_class_weights(train_labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    no_improve_epochs = 0

    for epoch in range(1, cfg.train.epochs + 1):
        if cfg.model.freeze_backbone_epochs > 0 and epoch == cfg.model.freeze_backbone_epochs + 1:
            set_backbone_trainable(model, True)

        model.train()
        running_loss = 0.0
        total_train = 0
        train_probs_all: list[np.ndarray] = []
        train_y_all: list[int] = []

        for x_batch, y_batch, _meta in train_loader:
            x_dev = x_batch.to(device, non_blocking=True)
            y_dev = y_batch.long().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = torch.amp.autocast("cuda") if amp_enabled else contextlib.nullcontext()
            with amp_ctx:
                logits = model(x_dev)
                loss = criterion(logits, y_dev)

            if grad_scaler is not None:
                grad_scaler.scale(loss).backward()
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                optimizer.step()

            bs = x_dev.size(0)
            running_loss += float(loss.item()) * bs
            total_train += bs
            with torch.no_grad():
                probs = torch.softmax(logits.detach().cpu(), dim=1).numpy()
                train_probs_all.append(probs[:, 1])
                train_y_all.extend(int(v) for v in y_batch.tolist())

        scheduler.step()
        train_loss = running_loss / max(1, total_train)
        train_probs_cat = np.concatenate(train_probs_all, axis=0) if train_probs_all else np.array([])
        train_metrics = compute_binary_iqa_metrics(train_y_all, train_probs_cat.tolist())

        val_loss, val_logits, val_y = _run_eval_pass(model, val_loader, criterion, device=device)
        val_probs = torch.softmax(val_logits, dim=1).numpy()
        val_metrics = compute_binary_iqa_metrics(val_y, val_probs[:, 1].tolist())

        score_val = _selection_score(val_metrics, cfg.train.selection_metric, val_loss)
        epoch_rec = {
            "epoch": epoch,
            "lr_head": float(optimizer.param_groups[1]["lr"]),
            "lr_backbone": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "train_accuracy": train_metrics["rates"]["accuracy"],
            "train_macro_f1": train_metrics["per_class"]["macro_f1"],
            "val_loss": val_loss,
            "val_accuracy": val_metrics["rates"]["accuracy"],
            "val_macro_f1": val_metrics["per_class"]["macro_f1"],
            "val_far": val_metrics["rates"]["false_acceptance_rate_far"],
            "val_strict_frr": val_metrics["rates"]["strict_false_rejection_rate_frr"],
            "val_auroc": val_metrics["ranking_metrics"].get("auroc_gradable"),
            "selection_metric": cfg.train.selection_metric,
            "selection_value": score_val,
        }
        history.append(epoch_rec)
        f1_s = f"{epoch_rec['val_macro_f1']:.4f}" if epoch_rec["val_macro_f1"] is not None else "n/a"
        far_s = f"{epoch_rec['val_far']:.4f}" if epoch_rec["val_far"] is not None else "n/a"
        frr_s = f"{epoch_rec['val_strict_frr']:.4f}" if epoch_rec["val_strict_frr"] is not None else "n/a"
        print(
            f"[{cfg.experiment_name}] Epoch {epoch:02d}/{cfg.train.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_macro_f1={f1_s} val_far={far_s} val_frr={frr_s}",
            flush=True,
        )

        if score_val > best_score:
            best_score = score_val
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "experiment_name": cfg.experiment_name,
                    "best_epoch": best_epoch,
                    "stopped_epoch": len(history),
                    "early_stopped": False,
                    "epochs": history,
                },
                f,
                indent=2,
            )

        if no_improve_epochs >= cfg.train.early_stopping_patience:
            break

    if best_state_dict is None:
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Restore best weights strictly for validation calibration & final validation report
    model.load_state_dict(best_state_dict, strict=True)
    model.to(device)
    val_loss_best, val_logits_best, val_y_best = _run_eval_pass(model, val_loader, criterion, device=device)

    cal_meta: dict[str, Any] = {"method": "uncalibrated", "is_fitted": False, "fitted_split": None}
    if cfg.train.fit_temperature_calibration and len(val_logits_best) > 0:
        scaler = TemperatureScaler()
        cal_meta = scaler.fit(
            val_logits_best,
            torch.tensor(val_y_best, dtype=torch.long),
            split_name="validation",
        )

    preprocessing_meta = describe_preprocessing(cfg.transforms)
    deps = collect_dependency_versions()
    ckpt_path = out_dir / "best_model.pt"

    checkpoint_payload = {
        "checkpoint_format_version": "eyeris-iqa-v2.3",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": cfg.model.architecture,
        "class_names": IQA_CLASS_NAMES,
        "best_epoch": best_epoch,
        "selection_metric": cfg.train.selection_metric,
        "best_selection_value": best_score,
        "seed": cfg.train.seed,
        "parameter_counts": count_parameters(model),
        "class_weights": class_weights_tensor.detach().cpu().tolist() if class_weights_tensor is not None else None,
        "preprocessing": preprocessing_meta,
        "calibration": cal_meta,
        "dataset_provenance": {
            "manifest_path": cfg.data.manifest_path,
            "dataset_version": cfg.data.dataset_version,
            "cross_split_duplicate_policy": cfg.data.cross_split_duplicate_policy,
            "split_counts": loaded["summary"]["split_counts"],
        },
        "dependency_versions": deps,
        "config": cfg.to_dict(),
        "model_state_dict": best_state_dict,
    }
    torch.save(checkpoint_payload, ckpt_path)

    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_name": cfg.experiment_name,
                "best_epoch": best_epoch,
                "stopped_epoch": len(history),
                "early_stopped": no_improve_epochs >= cfg.train.early_stopping_patience,
                "epochs": history,
            },
            f,
            indent=2,
        )

    # Save validation metrics report cleanly via unified evaluator (both raw and calibrated)
    val_report = evaluate_learned_checkpoint(
        checkpoint_path=ckpt_path,
        manifest_cfg=cfg.data,
        output_dir=out_dir,
        split_name="validation",
        batch_size=cfg.train.batch_size,
        device=cfg.train.device,
        project_root=project_root,
    )

    eval_report: dict[str, Any] | None = None
    if evaluate_test_after_train:
        eval_report = evaluate_learned_checkpoint(
            checkpoint_path=ckpt_path,
            manifest_cfg=cfg.data,
            output_dir=out_dir,
            split_name="evaluation",
            batch_size=cfg.train.batch_size,
            device=cfg.train.device,
            project_root=project_root,
        )

    return {
        "output_dir": str(out_dir),
        "checkpoint_path": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_selection_value": best_score,
        "val_loss_best": val_loss_best,
        "calibration": cal_meta,
        "validation_report": val_report,
        "evaluation_report": eval_report,
    }


def dry_run_iqa_pipeline(cfg: IQAExperimentConfig, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Validate manifest, single-batch transforms, and model setup without executing training."""
    cfg.validate()
    device = resolve_torch_device(cfg.train.device)
    loaded = load_and_validate_manifest(cfg.data, project_root=project_root, verify_images_exist=True)
    eval_tf = build_eval_transforms(cfg.transforms)
    val_ds = DeepDRiDIQADataset(loaded["splits"]["validation"], transform=eval_tf)
    x0, _y0, meta0 = val_ds[0]
    model = build_iqa_model(cfg.model).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(x0.unsqueeze(0).to(device))
    return {
        "dry_run_status": "READY",
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "architecture": cfg.model.architecture,
        "pretrained": cfg.model.pretrained,
        "parameter_counts": count_parameters(model),
        "sample_tensor_shape": list(x0.shape),
        "sample_output_shape": list(logits.shape),
        "sample_verified_id": meta0["sample_id"],
        "num_workers": cfg.data.num_workers,
        "split_counts": loaded["summary"]["split_counts"],
        "cross_split_duplicate_ids": loaded["summary"]["remaining_flagged_cross_split_ids"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EYERIS Task 2.3 binary retinal IQA model.")
    parser.add_argument("--architecture", choices=["mobilenet_v3_large", "efficientnet_b0"], default="mobilenet_v3_large")
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--manifest", default="data/manifests/iqa/deepdrid_manifest.csv")
    parser.add_argument("--data-root", default=None, help="Override path to DeepDRiD directory (e.g. Google Drive)")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--selection-metric", choices=["val_macro_f1", "val_auroc", "val_loss"], default="val_macro_f1")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers")
    parser.add_argument(
        "--duplicate-policy",
        default="keep_all",
        choices=["keep_all", "exclude_eval_cross_split_leak", "exclude_symmetric_cross_split_leak"],
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--eval-after-train", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest, transforms, model instantiation, and dataloader without training.",
    )
    args = parser.parse_args()

    exp_name = args.experiment_name or f"deepdrid_{args.architecture}_{args.image_size}"
    out_dir = args.output_dir or f"outputs/iqa_experiments/{exp_name}"
    data_kwargs: dict[str, Any] = {
        "manifest_path": args.manifest,
        "data_root_override": args.data_root,
        "cross_split_duplicate_policy": args.duplicate_policy,
    }
    if args.num_workers is not None:
        data_kwargs["num_workers"] = args.num_workers

    cfg = IQAExperimentConfig(
        experiment_name=exp_name,
        data=IQADataConfig(**data_kwargs),
        transforms=IQATransformConfig(image_size=args.image_size),
        model=IQAModelConfig(architecture=args.architecture, pretrained=not args.no_pretrained),
        train=IQATrainConfig(
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            backbone_learning_rate=args.backbone_lr,
            early_stopping_patience=args.patience,
            selection_metric=args.selection_metric,
            device=args.device,
            output_dir=out_dir,
        ),
    )
    if args.dry_run:
        summary = dry_run_iqa_pipeline(cfg)
        print(json.dumps(summary, indent=2))
        return

    res = run_iqa_training(cfg, evaluate_test_after_train=args.eval_after_train)
    print(f"Training finished -> best_epoch={res['best_epoch']} checkpoint={res['checkpoint_path']}")


if __name__ == "__main__":
    main()
