"""
Configuration dataclasses and serialization utilities for EYERIS 2.0 IQA research.

Strictly isolated from production clinical screening, referral rules, and DR weights.
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SUPPORTED_ARCHITECTURES = ("mobilenet_v3_large", "efficientnet_b0")
SUPPORTED_DUPLICATE_POLICIES = (
    "keep_all",
    "exclude_eval_cross_split_leak",
    "exclude_symmetric_cross_split_leak",
)
SUPPORTED_SELECTION_METRICS = ("val_macro_f1", "val_auroc", "val_loss")


def default_num_workers() -> int:
    """Use 0 workers on Windows to avoid multiprocessing spawn overhead, 2 on Linux/Colab."""
    return 0 if platform.system() == "Windows" else 2


@dataclass
class IQADataConfig:
    """Dataset manifest, path resolution, and split/duplicate governance configuration."""

    manifest_path: str = "data/manifests/iqa/deepdrid_manifest.csv"
    leakage_report_path: str = "data/manifests/iqa/leakage_audit_report.json"
    dataset_version: str = "DeepDRiD-regular_fundus-56d8af71319803150d0e7b90533e0918c7bf85ee"
    # Optional Colab / Google Drive base folder that overrides the `data/external/deepdrid` prefix
    # when manifest `image_path` entries are resolved outside the local workspace.
    data_root_override: str | None = None
    manifest_path_prefix: str = "data/external/deepdrid"
    cross_split_duplicate_policy: str = "keep_all"
    allow_cross_split_leakage: bool = False
    num_workers: int = field(default_factory=default_num_workers)
    pin_memory: bool = True

    def validate(self) -> None:
        if self.cross_split_duplicate_policy not in SUPPORTED_DUPLICATE_POLICIES:
            raise ValueError(
                f"Unsupported cross_split_duplicate_policy={self.cross_split_duplicate_policy!r}; "
                f"expected one of {SUPPORTED_DUPLICATE_POLICIES}"
            )


@dataclass
class IQATransformConfig:
    """Deterministic evaluation and label-preserving retinal training transforms."""

    image_size: int = 224
    # For IQA, border blackness and aperture clipping carry quality signal, so crop_borders=False by default.
    crop_borders: bool = False
    crop_tolerance: int = 10
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    # Retinal-preserving geometric augmentations only (never alter sharpness, contrast, or illumination)
    random_horizontal_flip_p: float = 0.5
    random_vertical_flip_p: float = 0.5
    random_rotation_degrees: float = 15.0

    def validate(self) -> None:
        if self.image_size < 64:
            raise ValueError(f"image_size must be >= 64, got {self.image_size}")


@dataclass
class IQAModelConfig:
    """Binary gradability classifier architecture configuration."""

    architecture: str = "mobilenet_v3_large"
    num_classes: int = 2
    pretrained: bool = True
    dropout: float = 0.3
    freeze_backbone_epochs: int = 0

    def validate(self) -> None:
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture={self.architecture!r}; expected one of {SUPPORTED_ARCHITECTURES}"
            )
        if self.num_classes != 2:
            raise ValueError(f"Task 2.3 Stage-1 requires binary num_classes=2, got {self.num_classes}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")


@dataclass
class IQATrainConfig:
    """Reproducible training hyperparameters and checkpoint/early-stopping controls."""

    seed: int = 42
    epochs: int = 25
    batch_size: int = 16
    learning_rate: float = 3e-4
    backbone_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    use_class_weights: bool = True
    early_stopping_patience: int = 6
    selection_metric: str = "val_macro_f1"
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    use_amp: bool = True
    fit_temperature_calibration: bool = True
    output_dir: str = "outputs/iqa_experiments/default"

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.selection_metric not in SUPPORTED_SELECTION_METRICS:
            raise ValueError(
                f"Unsupported selection_metric={self.selection_metric!r}; "
                f"expected one of {SUPPORTED_SELECTION_METRICS}"
            )


@dataclass
class IQAResearchAbstentionConfig:
    """
    Optional research-only uncertainty/review band thresholds fitted or analyzed
    exclusively on validation probabilities. Never alters production QualityStatus gates.
    """

    enabled: bool = False
    ungradable_upper_prob: float = 0.40
    gradable_lower_prob: float = 0.65

    def validate(self) -> None:
        if not (0.0 <= self.ungradable_upper_prob <= self.gradable_lower_prob <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0.0 <= ungradable_upper_prob <= gradable_lower_prob <= 1.0"
            )


@dataclass
class IQAExperimentConfig:
    """Top-level serializable experiment bundle configuration."""

    experiment_name: str = "deepdrid_iqa_baseline_cnn"
    data: IQADataConfig = field(default_factory=IQADataConfig)
    transforms: IQATransformConfig = field(default_factory=IQATransformConfig)
    model: IQAModelConfig = field(default_factory=IQAModelConfig)
    train: IQATrainConfig = field(default_factory=IQATrainConfig)
    abstention: IQAResearchAbstentionConfig = field(default_factory=IQAResearchAbstentionConfig)

    def validate(self) -> None:
        self.data.validate()
        self.transforms.validate()
        self.model.validate()
        self.train.validate()
        self.abstention.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "IQAExperimentConfig":
        cfg = cls(
            experiment_name=raw.get("experiment_name", "deepdrid_iqa_baseline_cnn"),
            data=IQADataConfig(**raw.get("data", {})),
            transforms=IQATransformConfig(**raw.get("transforms", {})),
            model=IQAModelConfig(**raw.get("model", {})),
            train=IQATrainConfig(**raw.get("train", {})),
            abstention=IQAResearchAbstentionConfig(**raw.get("abstention", {})),
        )
        cfg.validate()
        return cfg

    @classmethod
    def load_json(cls, path: str | Path) -> "IQAExperimentConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def collect_dependency_versions() -> dict[str, str]:
    """Capture exact Python and library versions for experiment provenance."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for mod_name in ("torch", "torchvision", "PIL", "cv2", "numpy", "pandas", "sklearn", "scipy"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[mod_name] = "unavailable"
    return versions
