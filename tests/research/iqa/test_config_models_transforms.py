"""Unit tests for Task 2.3 IQA config, transforms, and model architectures."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from research.iqa.config import (
    IQADataConfig,
    IQAExperimentConfig,
    IQAModelConfig,
    IQATrainConfig,
    IQATransformConfig,
)
from research.iqa.models import (
    build_iqa_model,
    count_parameters,
    set_backbone_trainable,
    split_backbone_and_head_params,
)
from research.iqa.transforms import (
    build_eval_transforms,
    build_train_transforms,
    describe_preprocessing,
)


def test_config_roundtrip_and_validation(tmp_path):
    cfg = IQAExperimentConfig(
        experiment_name="test_exp",
        data=IQADataConfig(cross_split_duplicate_policy="keep_all"),
        transforms=IQATransformConfig(image_size=224, crop_borders=False),
        model=IQAModelConfig(architecture="efficientnet_b0", pretrained=False, dropout=0.3),
        train=IQATrainConfig(seed=123, epochs=5, batch_size=8),
    )
    cfg.validate()
    p = cfg.save_json(tmp_path / "config.json")
    loaded = IQAExperimentConfig.load_json(p)
    assert loaded.experiment_name == "test_exp"
    assert loaded.model.architecture == "efficientnet_b0"
    assert loaded.train.seed == 123

    with pytest.raises(ValueError, match="Unsupported architecture"):
        IQAModelConfig(architecture="resnet50", pretrained=False).validate()

    with pytest.raises(ValueError, match="binary num_classes=2"):
        IQAModelConfig(architecture="mobilenet_v3_large", num_classes=5, pretrained=False).validate()


@pytest.mark.parametrize("arch", ["mobilenet_v3_large", "efficientnet_b0"])
def test_iqa_model_builders_output_shape_and_freezing(arch):
    cfg = IQAModelConfig(architecture=arch, pretrained=False, dropout=0.25)
    model = build_iqa_model(cfg)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 2)

    set_backbone_trainable(model, False)
    frozen_counts = count_parameters(model)
    bb_params, head_params = split_backbone_and_head_params(model)
    assert len(bb_params) > 0 and len(head_params) > 0
    assert 0 < frozen_counts["trainable"] < frozen_counts["total"]

    set_backbone_trainable(model, True)
    unfrozen_counts = count_parameters(model)
    assert unfrozen_counts["trainable"] == unfrozen_counts["total"]


def test_transforms_deterministic_eval_and_label_preserving_metadata():
    t_cfg = IQATransformConfig(image_size=224, crop_borders=False)
    eval_tf = build_eval_transforms(t_cfg)
    train_tf = build_train_transforms(t_cfg)

    arr = np.full((300, 300, 3), 120, dtype=np.uint8)
    arr[60:240, 60:240, 2] = 180
    pil_img = Image.fromarray(arr)

    t1 = eval_tf(pil_img)
    t2 = eval_tf(pil_img)
    assert t1.shape == (3, 224, 224)
    assert torch.allclose(t1, t2)

    t_train = train_tf(pil_img)
    assert t_train.shape == (3, 224, 224)

    meta = describe_preprocessing(t_cfg)
    assert meta["crop_borders"] is False
    assert meta["train_augmentations"]["photometric_or_blur_jitter_disabled"] is True
    assert meta["eval_deterministic"] is True
