"""Full-image sliding-window evaluation for isolated IDRiD research segmentation.

Test-set isolation rule:
- Validation ('val') is the default evaluation split.
- Test ('test') evaluation requires explicit ``allow_test_eval=True`` (CLI ``--allow-test-eval``)
  and must never be used for training, early stopping, or threshold tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from PIL import Image

from research.vision.segmentation.idrid_dataset import (
    EXPECTED_IDRID_SIZE,
    LESION_CLASSES,
    IDRiDFullImageDataset,
    normalize_rgb_image,
)
from research.vision.segmentation.idrid_patch_dataset import (
    generate_tile_grid,
    reconstruct_from_tiles,
)
from research.vision.segmentation.model import ResearchUNet, load_research_checkpoint


def _binned_auprc(probs: torch.Tensor, targets: torch.Tensor, num_bins: int = 1024) -> float | None:
    """Compute pixel-level AUPRC using histogram binning (returns None if no positives)."""
    total_pos = float(targets.sum().item())
    if total_pos <= 0.0:
        return None
    p_flat = probs.reshape(-1).clamp(0.0, 1.0)
    t_flat = targets.reshape(-1)
    bin_idx = torch.clamp((p_flat * (num_bins - 1)).long(), 0, num_bins - 1)
    pos_hist = torch.zeros(num_bins, dtype=torch.float64)
    tot_hist = torch.zeros(num_bins, dtype=torch.float64)
    pos_hist.scatter_add_(0, bin_idx, t_flat.double())
    tot_hist.scatter_add_(0, bin_idx, torch.ones_like(t_flat, dtype=torch.float64))

    # Cumulative from highest probability bin down to 0
    tp_cum = torch.flip(torch.cumsum(torch.flip(pos_hist, [0]), 0), [0])
    fp_cum = torch.flip(torch.cumsum(torch.flip(tot_hist - pos_hist, [0]), 0), [0])
    precision = tp_cum / torch.clamp(tp_cum + fp_cum, min=1.0)
    recall = tp_cum / total_pos

    # Prepend (recall=0, precision=1)
    rec = torch.cat([torch.tensor([0.0], dtype=torch.float64), recall])
    prec = torch.cat([torch.tensor([1.0], dtype=torch.float64), precision])
    auprc = float(torch.trapz(prec, rec).item())
    return round(max(0.0, min(1.0, auprc)), 4)


def compute_segmentation_metrics(
    probs: torch.Tensor,
    targets: torch.Tensor,
    mask_valid: torch.Tensor,
    threshold: float = 0.5,
    classes: Sequence[str] = LESION_CLASSES,
    include_auprc: bool = False,
) -> Dict[str, Any]:
    """Compute micro-averaged per-class metrics strictly over ``mask_valid == True``.

    Empty-mask convention:
    - Missing masks (``mask_valid == False``) are excluded from all sums.
    - Valid empty masks (``mask_valid == True`` and ``target.sum() == 0``) ARE included:
      false-positive predictions reduce Dice/IoU/Precision; if both ``pred_sum == 0`` and
      ``target_sum == 0`` across all valid samples, Dice/IoU/Precision/Recall = 1.0.
    """
    preds = (probs >= threshold).float()
    targets_f = targets.float()
    results: Dict[str, Any] = {}
    valid_dices: List[float] = []
    valid_ious: List[float] = []

    for c_idx, cls in enumerate(classes):
        valid_mask = mask_valid[:, c_idx]
        n_valid = int(valid_mask.sum().item())
        n_missing = int((~valid_mask).sum().item())
        results[f"valid_count_{cls}"] = n_valid
        results[f"missing_mask_count_{cls}"] = n_missing
        if n_valid == 0:
            results[f"empty_mask_count_{cls}"] = 0
            continue

        p = preds[valid_mask, c_idx]
        t = targets_f[valid_mask, c_idx]
        n_empty = int((t.sum(dim=(-2, -1)) == 0).sum().item())
        results[f"empty_mask_count_{cls}"] = n_empty

        tp = float((p * t).sum().item())
        fp = float((p * (1.0 - t)).sum().item())
        fn = float(((1.0 - p) * t).sum().item())
        pred_sum = tp + fp
        target_sum = tp + fn

        if pred_sum == 0.0 and target_sum == 0.0:
            dice = iou = precision = recall = 1.0
        else:
            dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
            iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
            precision = tp / pred_sum if pred_sum > 0 else (1.0 if target_sum == 0 else 0.0)
            recall = tp / target_sum if target_sum > 0 else 1.0

        results[f"dice_{cls}"] = round(dice, 4)
        results[f"iou_{cls}"] = round(iou, 4)
        results[f"precision_{cls}"] = round(precision, 4)
        results[f"recall_{cls}"] = round(recall, 4)
        if include_auprc:
            results[f"auprc_{cls}"] = _binned_auprc(probs[valid_mask, c_idx], t)
        valid_dices.append(dice)
        valid_ious.append(iou)

    results["mean_dice"] = round(sum(valid_dices) / max(len(valid_dices), 1), 4)
    results["mean_iou"] = round(sum(valid_ious) / max(len(valid_ious), 1), 4)
    return results


@torch.no_grad()
def evaluate_full_images_sliding_window(
    model: ResearchUNet,
    dataset: IDRiDFullImageDataset,
    device: str = "cpu",
    patch_size: int = 512,
    overlap: int = 256,
    threshold: float = 0.5,
    tile_batch_size: int = 4,
    allow_test_eval: bool = False,
    include_auprc: bool = False,
    cached_items: List[Dict[str, Any]] | None = None,
    criterion: Any = None,
) -> Dict[str, Any]:
    """Evaluate ``model`` on full native-resolution images using tiled reconstruction."""
    if dataset.split == "test" and not allow_test_eval:
        raise ValueError(
            "Test-set evaluation is blocked unless allow_test_eval=True is explicitly provided."
        )

    model.eval()
    all_probs: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    all_valids: List[torch.Tensor] = []

    coords = generate_tile_grid(
        width=EXPECTED_IDRID_SIZE[0],
        height=EXPECTED_IDRID_SIZE[1],
        patch_size=patch_size,
        overlap=overlap,
    )

    items = cached_items if cached_items is not None else [dataset[i] for i in range(len(dataset))]
    for sample, item in zip(dataset.samples, items):
        with Image.open(sample["image_path"]) as im:
            rgb_im = im.convert("RGB")
            tile_tensors = [normalize_rgb_image(rgb_im.crop(box)) for box in coords]

        tile_probs: List[torch.Tensor] = []
        for start in range(0, len(tile_tensors), tile_batch_size):
            batch = torch.stack(tile_tensors[start : start + tile_batch_size], dim=0).to(device)
            probs_batch = torch.sigmoid(model(batch)).cpu()
            tile_probs.extend(probs_batch[i] for i in range(probs_batch.size(0)))

        full_prob = reconstruct_from_tiles(tile_probs, coords, image_size=EXPECTED_IDRID_SIZE)
        all_probs.append(full_prob)
        all_targets.append(item["masks"])
        all_valids.append(item["mask_valid"])

    stacked_probs = torch.stack(all_probs, dim=0)
    stacked_targets = torch.stack(all_targets, dim=0)
    stacked_valids = torch.stack(all_valids, dim=0)

    metrics = compute_segmentation_metrics(
        probs=stacked_probs,
        targets=stacked_targets,
        mask_valid=stacked_valids,
        threshold=threshold,
        classes=dataset.classes,
        include_auprc=include_auprc,
    )
    if criterion is not None:
        clipped = stacked_probs.clamp(1e-6, 1.0 - 1e-6)
        logits_recon = torch.log(clipped / (1.0 - clipped))
        losses = criterion(logits_recon, stacked_targets, stacked_valids)
        metrics["val_loss"] = round(float(losses["loss"].item()), 4)
    metrics["split"] = dataset.split
    metrics["num_images"] = len(dataset)
    metrics["image_ids"] = list(dataset.image_ids)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate research IDRiD U-Net with sliding windows.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset-root", type=str, default="data/raw/IDRiD")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--allow-test-eval", action="store_true")
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tile-batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test_eval:
        raise ValueError("Refusing to evaluate on held-out test split without --allow-test-eval.")

    model, _ = load_research_checkpoint(args.checkpoint, device=args.device)
    ds = IDRiDFullImageDataset(root_dir=args.dataset_root, split=args.split)
    metrics = evaluate_full_images_sliding_window(
        model=model,
        dataset=ds,
        device=args.device,
        patch_size=args.patch_size,
        overlap=args.overlap,
        threshold=args.threshold,
        tile_batch_size=args.tile_batch_size,
        allow_test_eval=args.allow_test_eval,
    )
    print(json.dumps(metrics, indent=2))
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
