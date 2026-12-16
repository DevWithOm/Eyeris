"""
Research-only checkpoint loader and inference module for learned IQA models.

Strictly isolated from production DR screening (`integration/model_orchestrator.py`)
and `src/vision/quality.py`. Keeps raw softmax probabilities strictly separate from
validation-fitted temperature-calibrated probabilities.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from research.iqa.config import IQAExperimentConfig, IQAResearchAbstentionConfig
from research.iqa.dataset import IQA_CLASS_NAMES
from research.iqa.metrics import TemperatureScaler, apply_research_abstention_policy
from research.iqa.models import build_iqa_model
from research.iqa.transforms import build_eval_transforms


def resolve_torch_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(device_pref)


class IQAResearchPredictor:
    """Loads a saved Task 2.3 research checkpoint for reproducible single/batch inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "auto",
        abstention_override: IQAResearchAbstentionConfig | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"IQA checkpoint not found: {self.checkpoint_path}")

        self.device = resolve_torch_device(device)
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        self.config = IQAExperimentConfig.from_dict(payload["config"])
        # During inference we reconstruct the exact architecture from checkpoint weights without network downloads
        infer_model_cfg = self.config.model
        infer_model_cfg.pretrained = False
        self.model = build_iqa_model(infer_model_cfg)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        self.transform = build_eval_transforms(self.config.transforms)
        self.preprocessing = payload.get("preprocessing", {})
        self.dataset_provenance = payload.get("dataset_provenance", {})
        self.calibration_meta = payload.get("calibration") or {"is_fitted": False, "method": "uncalibrated"}
        self.scaler: TemperatureScaler | None = (
            TemperatureScaler.from_metadata(self.calibration_meta).to(self.device)
            if self.calibration_meta.get("is_fitted")
            else None
        )
        self.abstention_cfg = abstention_override or self.config.abstention

    def predict_logits_batch(self, batch_tensor: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Run forward pass on tensor `[B, 3, H, W]`, returning `(logits_cpu [B, 2], latency_ms)`."""
        t0 = time.perf_counter()
        with torch.no_grad():
            inp = batch_tensor.to(self.device, non_blocking=True)
            logits = self.model(inp).detach().cpu()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return logits, float(elapsed_ms)

    def predict_image(self, image_path: str | Path) -> dict[str, Any]:
        """Run single-image research IQA prediction returning raw and optional calibrated outputs."""
        img_p = Path(image_path)
        if not img_p.is_file():
            raise FileNotFoundError(f"Image not found: {img_p}")

        t0 = time.perf_counter()
        with Image.open(img_p) as im:
            tensor = self.transform(im.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor.to(self.device)).detach().cpu()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        raw_probs = torch.softmax(logits, dim=1)[0].tolist()
        pred_cls = int(1 if raw_probs[1] >= 0.5 else 0)

        is_cal = bool(self.scaler is not None and self.scaler.is_fitted)
        cal_probs: list[float] | None = None
        if is_cal and self.scaler is not None:
            cal_probs = self.scaler.to("cpu").predict_probs(logits)[0].tolist()
            self.scaler.to(self.device)

        decision_prob = cal_probs[1] if cal_probs is not None else raw_probs[1]
        research_policy: str | None = None
        if self.abstention_cfg.enabled:
            research_policy = apply_research_abstention_policy([decision_prob], self.abstention_cfg)[0]

        return {
            "image_path": str(img_p),
            "architecture": self.config.model.architecture,
            "predicted_class": pred_cls,
            "predicted_label": IQA_CLASS_NAMES[pred_cls],
            "raw_probabilities": {
                "UNGRADABLE": round(float(raw_probs[0]), 6),
                "GRADABLE": round(float(raw_probs[1]), 6),
            },
            "calibrated_probabilities": (
                {
                    "UNGRADABLE": round(float(cal_probs[0]), 6),
                    "GRADABLE": round(float(cal_probs[1]), 6),
                }
                if cal_probs is not None
                else None
            ),
            "is_calibrated": is_cal,
            "calibration_metadata": self.calibration_meta,
            "research_policy_decision": research_policy,
            "preprocessing": self.preprocessing,
            "latency_ms": latency_ms,
        }


def predict_iqa_image(
    image_path: str | Path,
    checkpoint_path: str | Path,
    device: str = "auto",
) -> dict[str, Any]:
    """Convenience function for single-image learned IQA research inference."""
    predictor = IQAResearchPredictor(checkpoint_path=checkpoint_path, device=device)
    return predictor.predict_image(image_path=image_path)
