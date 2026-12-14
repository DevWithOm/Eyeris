import json
import math
import os
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image

from integration.decision_engine import evaluate_screening_decision
from integration.error_handler import ErrorCode, ScreeningException
from integration.result_formatter import format_pipeline_output

_DEFAULT_CALIBRATION_ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "model_registry" / "temperature_scaling.json"


def _load_valid_temperature_scaler(artifact_path: Path) -> tuple[Any | None, str]:
    """Loads a fitted TemperatureScaler only if a valid, fitted artifact exists."""
    if not artifact_path.is_file():
        return None, f"unavailable (artifact not found: {artifact_path})"
    try:
        with open(artifact_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            return None, "unavailable (calibration artifact must be a JSON object)"
        if payload.get("is_fitted") is not True:
            return None, "unavailable (calibration artifact is not marked as fitted)"
        if "temperature" not in payload or not isinstance(payload["temperature"], (int, float)):
            return None, "unavailable (calibration artifact missing numeric temperature)"

        from ai_models.explainability.calibration import TemperatureScaler

        scaler = TemperatureScaler.load(artifact_path)
        temp_val = float(scaler.temperature.item())
        if not scaler.is_fitted or not math.isfinite(temp_val) or temp_val <= 0.0:
            return None, "unavailable (calibration artifact is not fitted or has invalid temperature)"
        return scaler, str(artifact_path)
    except Exception as e:
        return None, f"unavailable (calibration load error: {e})"


def _run_quality_stage(
    image_path: str,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Runs computer vision image quality assessment.
    Uses PIL to verify basic file readability and resolution if advanced CV is unavailable.
    """
    try:
        from computer_vision.image_quality import assess_quality

        res = assess_quality(image_path)
        if isinstance(res, dict):
            overall_score = float(res.get("quality_score", 0.0))
            is_grad = bool(res.get("is_gradable", False))
            reasons = list(res.get("reason_codes", []))
            sharp = float(res.get("blur_score", 0.0))
            illum = float(res.get("illumination_score", 0.0))
            fov_s = res.get("field_of_view_status", "ADEQUATE")
            fdef = 0.95 if fov_s == "ADEQUATE" else (0.6 if fov_s == "PARTIAL_CLIPPED" else 0.2)

            metrics = {
                "sharpness_score": min(max(sharp, 0.0), 1.0),
                "illumination_score": min(max(illum, 0.0), 1.0),
                "contrast_score": min(max(illum, 0.0), 1.0),
                "field_definition_score": min(max(fdef, 0.0), 1.0),
            }

            quality_payload = {
                "is_gradable": is_grad,
                "overall_quality_score": overall_score,
                "quality_score": overall_score,
                "status": res.get("status", "GRADABLE" if is_grad else "UNGRADABLE"),
                "blur_score": sharp,
                "illumination_score": illum,
                "field_of_view_status": fov_s,
                "reason_codes": reasons,
                "rejection_reasons": reasons,
                "recapture_suggestion": res.get("recapture_suggestion"),
                "metrics": metrics,
                "details": res.get("details", {}),
            }
            provenance = {
                "available": True,
                "status": "AVAILABLE",
                "engine": "heuristic_cv",
                "quality_status": quality_payload["status"],
            }
            return quality_payload, provenance
    except (ImportError, NotImplementedError, AttributeError):
        pass

    # Fallback heuristic inspection of dimensions and channel readability if CV package unavailable
    try:
        with Image.open(image_path) as img:
            w, h = img.size
            is_gradable_bool = w >= 256 and h >= 256
            score = 0.90 if is_gradable_bool else 0.40
            reasons = [] if is_gradable_bool else [f"Image resolution {w}x{h} below 256x256 minimum required"]
            quality_payload = {
                "is_gradable": is_gradable_bool,
                "overall_quality_score": score,
                "quality_score": score,
                "status": "GRADABLE" if is_gradable_bool else "UNGRADABLE",
                "blur_score": score,
                "illumination_score": score,
                "field_of_view_status": "ADEQUATE" if is_gradable_bool else "INSUFFICIENT",
                "reason_codes": reasons,
                "metrics": {
                    "sharpness_score": score,
                    "illumination_score": score,
                    "contrast_score": score,
                    "field_definition_score": 0.95 if is_gradable_bool else 0.50,
                },
                "rejection_reasons": reasons,
            }
            provenance = {
                "available": True,
                "status": "FALLBACK_PIL",
                "engine": "pil_dimension_check",
                "quality_status": quality_payload["status"],
            }
            return quality_payload, provenance
    except Exception as e:
        raise ScreeningException(
            code=ErrorCode.QUALITY_CHECK_FAILED,
            message=f"Could not open or inspect image quality: {e}",
        )


def _run_classification_stage(
    image_path: str,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """
    Executes Member 1 classification model.
    Returns None if real model is unavailable and allow_mock is False.
    """
    cfg = config or {}
    allow_mock = cfg.get("allow_mock", False)
    err_detail: str | None = None
    resolved_ckpt: str | None = None

    try:
        from ai_models.classification.model import DEFAULT_CHECKPOINT_PATH, _LOCAL_FALLBACK_CHECKPOINT_PATH
        from ai_models.classification.predict import predict_grade

        if DEFAULT_CHECKPOINT_PATH.exists():
            resolved_ckpt = str(DEFAULT_CHECKPOINT_PATH)
        elif _LOCAL_FALLBACK_CHECKPOINT_PATH.exists():
            resolved_ckpt = str(_LOCAL_FALLBACK_CHECKPOINT_PATH)

        pred = predict_grade(image_path)
        if isinstance(pred, dict):
            probs = pred.get("probabilities", [])
            raw_probs = (
                {str(i): float(probs[i]) for i in range(len(probs))}
                if isinstance(probs, list)
                else pred.get("raw_probabilities", {})
            )
            pred["raw_probabilities"] = raw_probs
            if "referable_dr" not in pred:
                pred["referable_dr"] = bool(pred.get("predicted_grade", 0) >= 2)
            pred["is_mock"] = False
            provenance = {
                "available": True,
                "status": "AVAILABLE",
                "model_name": pred.get("model_name"),
                "model_version": pred.get("model_version"),
                "checkpoint_path": resolved_ckpt,
                "checkpoint_loaded": True,
                "is_mock": False,
                "error": None,
            }
            return pred, provenance
    except (ImportError, NotImplementedError, AttributeError, FileNotFoundError) as e:
        err_detail = str(e)
    except Exception as e:
        err_detail = f"Unexpected classification error: {e}"

    if not allow_mock:
        return None, {
            "available": False,
            "status": "UNAVAILABLE",
            "model_name": None,
            "model_version": None,
            "checkpoint_path": resolved_ckpt,
            "checkpoint_loaded": False,
            "is_mock": False,
            "error": err_detail or "Classification model unavailable",
        }

    mock_payload = {
        "predicted_grade": 2,
        "grade_name": "Moderate",
        "probabilities": [0.05, 0.15, 0.68, 0.09, 0.03],
        "raw_probabilities": {
            "0": 0.05,
            "1": 0.15,
            "2": 0.68,
            "3": 0.09,
            "4": 0.03,
        },
        "raw_confidence": 0.68,
        "confidence": 0.68,
        "referable_dr": True,
        "model_name": "efficientnet_b0",
        "model_version": "mock-synthetic-v0",
        "is_mock": True,
    }
    return mock_payload, {
        "available": True,
        "status": "MOCK",
        "model_name": "efficientnet_b0",
        "model_version": "mock-synthetic-v0",
        "checkpoint_path": None,
        "checkpoint_loaded": False,
        "is_mock": True,
        "error": err_detail,
    }


def _run_segmentation_stage(
    image_path: str,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """
    Executes Member 2 U-Net segmentation.
    Fail-closed: never emits lesion predictions when checkpoint is missing/invalid.
    """
    cfg = config or {}
    allow_mock = cfg.get("allow_mock", False)
    checkpoint_override = cfg.get("segmentation_checkpoint_path")
    output_dir = cfg.get("segmentation_output_dir", "storage/segmentation_masks")
    err_detail: str | None = None

    try:
        from ai_models.segmentation.predict import segment_lesions

        seg = segment_lesions(
            image_path=image_path,
            checkpoint_path=checkpoint_override,
            output_dir=output_dir,
        )
        if isinstance(seg, dict):
            if seg.get("status") != "SUCCESS":
                ckpt_status = seg.get("checkpoint_status", "unavailable")
                ckpt_path = seg.get("checkpoint_path")
                unavailable_payload = {
                    "status": "UNAVAILABLE",
                    "checkpoint_status": ckpt_status,
                    "lesions_detected": None,
                    "lesion_detected": None,
                    "mask_shape": None,
                    "lesion_areas": None,
                    "lesion_mask_path": None,
                    "model_version": None,
                    "is_mock": False,
                }
                provenance = {
                    "available": False,
                    "status": "UNAVAILABLE",
                    "checkpoint_status": ckpt_status,
                    "checkpoint_path": ckpt_path,
                    "model_version": None,
                    "is_mock": False,
                    "error": ckpt_status,
                }
                return unavailable_payload, provenance

            areas = seg.get("per_class_areas") or {}
            pixel_counts = seg.get("per_class_pixel_counts")
            raw_mask_shape = seg.get("mask_shape")
            mask_shape = (
                [int(raw_mask_shape[0]), int(raw_mask_shape[1])]
                if isinstance(raw_mask_shape, (list, tuple)) and len(raw_mask_shape) == 2
                else None
            )
            if isinstance(pixel_counts, dict):
                lesion_areas = {
                    "hard_exudates_pixels": int(pixel_counts.get("EX", 0)),
                    "hemorrhages_pixels": int(pixel_counts.get("HE", 0)),
                    "microaneurysms_pixels": int(pixel_counts.get("MA", 0)),
                    "cotton_wool_spots_pixels": int(pixel_counts.get("SE", 0)),
                }
            elif mask_shape is not None:
                total_mask_pixels = mask_shape[0] * mask_shape[1]
                lesion_areas = {
                    "hard_exudates_pixels": int(round(float(areas.get("EX", 0.0)) * total_mask_pixels)),
                    "hemorrhages_pixels": int(round(float(areas.get("HE", 0.0)) * total_mask_pixels)),
                    "microaneurysms_pixels": int(round(float(areas.get("MA", 0.0)) * total_mask_pixels)),
                    "cotton_wool_spots_pixels": int(round(float(areas.get("SE", 0.0)) * total_mask_pixels)),
                }
            else:
                lesion_areas = None
            detected = bool(
                seg.get("lesions_detected")
                if seg.get("lesions_detected") is not None
                else seg.get("lesion_detected", False)
            )
            seg["status"] = "AVAILABLE"
            seg["lesions_detected"] = detected
            seg["lesion_detected"] = detected
            seg["mask_shape"] = mask_shape
            seg["lesion_areas"] = lesion_areas
            seg["lesion_mask_path"] = seg.get("mask_path")
            seg["model_version"] = "unet-v1.0"
            seg["is_mock"] = False

            provenance = {
                "available": True,
                "status": "AVAILABLE",
                "checkpoint_status": seg.get("checkpoint_status"),
                "checkpoint_path": seg.get("checkpoint_path"),
                "model_version": "unet-v1.0",
                "is_mock": False,
                "error": None,
            }
            return seg, provenance
    except (ImportError, NotImplementedError, AttributeError) as e:
        err_detail = str(e)
    except Exception as e:
        err_detail = f"Unexpected segmentation error: {e}"

    if not allow_mock:
        return (
            {
                "status": "UNAVAILABLE",
                "checkpoint_status": err_detail or "unavailable",
                "lesions_detected": None,
                "lesion_detected": None,
                "mask_shape": None,
                "lesion_areas": None,
                "lesion_mask_path": None,
                "model_version": None,
                "is_mock": False,
            },
            {
                "available": False,
                "status": "UNAVAILABLE",
                "checkpoint_status": err_detail or "unavailable",
                "checkpoint_path": checkpoint_override,
                "model_version": None,
                "is_mock": False,
                "error": err_detail,
            },
        )

    return (
        {
            "status": "MOCK",
            "checkpoint_status": "mock",
            "lesions_detected": True,
            "lesion_detected": True,
            "mask_shape": [512, 512],
            "lesion_areas": {
                "hard_exudates_pixels": 1240,
                "hemorrhages_pixels": 780,
                "microaneurysms_pixels": 190,
                "cotton_wool_spots_pixels": 0,
            },
            "lesion_mask_path": None,
            "model_version": "mock-synthetic-v0",
            "is_mock": True,
        },
        {
            "available": True,
            "status": "MOCK",
            "checkpoint_status": "mock",
            "checkpoint_path": None,
            "model_version": "mock-synthetic-v0",
            "is_mock": True,
            "error": err_detail,
        },
    )


def _run_explainability_stage(
    image_path: str,
    classification_result: dict[str, Any] | None,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """
    Executes Member 3 Grad-CAM and Calibration provenance stage.
    Reuses exact classification preprocessing tensor for Grad-CAM.
    Does not fabricate calibrated confidence when no fitted calibration artifact exists.
    """
    cfg = config or {}
    allow_mock = cfg.get("allow_mock", False)
    cal_artifact = Path(cfg.get("calibration_artifact_path") or _DEFAULT_CALIBRATION_ARTIFACT)
    err_detail: str | None = None

    # Do not run real Grad-CAM when classification is missing or mocked.
    if classification_result is None:
        return None, {
            "available": False,
            "status": "UNAVAILABLE",
            "reason": "classification_unavailable",
            "gradcam_target_layer": None,
            "crop_borders": True,
            "used_shared_tensor": False,
            "calibration_method": "uncalibrated",
            "is_calibrated": False,
            "calibration_artifact_path": str(cal_artifact),
            "calibration_artifact_status": "not_evaluated",
            "is_mock": False,
            "error": "Classification result unavailable; skipping Grad-CAM generation.",
        }

    if classification_result.get("is_mock"):
        if not allow_mock:
            return None, {
                "available": False,
                "status": "UNAVAILABLE",
                "reason": "classification_is_mock",
                "gradcam_target_layer": None,
                "crop_borders": True,
                "used_shared_tensor": False,
                "calibration_method": "uncalibrated",
                "is_calibrated": False,
                "calibration_artifact_path": str(cal_artifact),
                "calibration_artifact_status": "not_evaluated",
                "is_mock": False,
                "error": "Refusing real Grad-CAM against mocked classification when allow_mock=False.",
            }
        target_class = classification_result.get("predicted_grade", 2)
        return (
            {
                "status": "MOCK",
                "gradcam_heatmap_path": None,
                "overlay_image_path": None,
                "target_class": target_class,
                "calibrated_confidence": None,
                "raw_confidence": classification_result.get("raw_confidence"),
                "uncertainty_score": 0.118,
                "is_uncertain": False,
                "is_calibrated": False,
                "calibration_method": "uncalibrated",
                "is_mock": True,
            },
            {
                "available": True,
                "status": "MOCK",
                "reason": "classification_is_mock",
                "gradcam_target_layer": None,
                "crop_borders": True,
                "used_shared_tensor": False,
                "calibration_method": "uncalibrated",
                "is_calibrated": False,
                "calibration_artifact_path": str(cal_artifact),
                "calibration_artifact_status": "not_evaluated",
                "is_mock": True,
                "error": None,
            },
        )

    try:
        from ai_models.classification.model import get_gradcam_target_layer
        from ai_models.classification.predict import get_cached_model
        from ai_models.classification.preprocessing import preprocess_fundus_with_metadata
        from ai_models.explainability.confidence import compute_entropy
        from ai_models.explainability.gradcam import generate_gradcam
        from ai_models.explainability.visualization import overlay_heatmap_on_image

        model = get_cached_model()
        target_layer = get_gradcam_target_layer(model)
        target_class = classification_result.get("predicted_grade") if classification_result else None

        # Exact same preprocessing pipeline and tensor used by DR classification
        prep = preprocess_fundus_with_metadata(image_path, image_size=224, crop_borders=True)

        gradcam_out = generate_gradcam(
            image_path=image_path,
            model=model,
            target_layer=target_layer,
            target_class=target_class,
            preprocessed_tensor=prep["tensor"],
            crop_box=prep["crop_box"],
            processed_image=prep["processed_image"],
        )

        raw_probs = (
            classification_result.get("probabilities")
            if classification_result
            else gradcam_out.get("class_probabilities")
        )
        raw_conf: float | None = None
        if raw_probs:
            raw_probs_arr = np.array(raw_probs, dtype=np.float32).reshape(1, -1)
            raw_conf = round(float(np.max(raw_probs_arr)), 4)

        scaler, cal_status = _load_valid_temperature_scaler(cal_artifact)
        if scaler is not None and gradcam_out.get("logits") is not None:
            logits_arr = np.array([gradcam_out["logits"]], dtype=np.float32)
            cal_probs = scaler.predict_proba(logits_arr)
            calibrated_confidence: float | None = round(float(np.max(cal_probs)), 4)
            norm_entropy: float | None = float(compute_entropy(cal_probs, normalize=True)[0])
            is_calibrated = True
            calibration_method = "temperature_scaling"
        else:
            calibrated_confidence = None
            is_calibrated = False
            calibration_method = "uncalibrated"
            norm_entropy = (
                float(compute_entropy(np.array(raw_probs, dtype=np.float32).reshape(1, -1), normalize=True)[0])
                if raw_probs
                else None
            )

        case_id = cfg.get("case_id", "case")
        storage_dir = Path("storage/cases") / case_id
        storage_dir.mkdir(parents=True, exist_ok=True)
        heatmap_path = storage_dir / "gradcam_heatmap.png"
        overlay_path = storage_dir / "gradcam_overlay.jpg"

        heatmap_2d = gradcam_out.get("heatmap")
        if heatmap_2d is not None:
            _orig_img, color_hm, overlay_img = overlay_heatmap_on_image(
                image_path,
                heatmap_2d,
                crop_box=gradcam_out.get("crop_box"),
            )
            color_hm.save(heatmap_path)
            overlay_img.save(overlay_path)
            saved_heatmap = str(heatmap_path)
            saved_overlay = str(overlay_path)
        else:
            saved_heatmap = None
            saved_overlay = None

        uncertainty_score = round(norm_entropy, 4) if norm_entropy is not None else None
        explainability_payload = {
            "status": "AVAILABLE",
            "gradcam_heatmap_path": saved_heatmap,
            "overlay_image_path": saved_overlay,
            "target_class": target_class if target_class is not None else gradcam_out.get("target_class", 0),
            "calibrated_confidence": calibrated_confidence,
            "raw_confidence": raw_conf,
            "uncertainty_score": uncertainty_score,
            "is_uncertain": (uncertainty_score > 0.35) if uncertainty_score is not None else None,
            "is_calibrated": is_calibrated,
            "calibration_method": calibration_method,
            "metadata": gradcam_out.get("metadata", {}),
            "is_mock": False,
        }
        provenance = {
            "available": True,
            "status": "AVAILABLE",
            "gradcam_target_layer": gradcam_out.get("target_layer"),
            "crop_borders": True,
            "used_shared_tensor": bool(gradcam_out.get("metadata", {}).get("used_shared_tensor", False)),
            "calibration_method": calibration_method,
            "is_calibrated": is_calibrated,
            "calibration_artifact_path": str(cal_artifact),
            "calibration_artifact_status": cal_status,
            "is_mock": False,
            "error": None,
        }
        return explainability_payload, provenance
    except Exception as e:
        err_detail = f"{type(e).__name__}: {e}"

    if not allow_mock or not classification_result:
        return None, {
            "available": False,
            "status": "UNAVAILABLE",
            "gradcam_target_layer": None,
            "crop_borders": True,
            "used_shared_tensor": False,
            "calibration_method": "uncalibrated",
            "is_calibrated": False,
            "calibration_artifact_path": str(cal_artifact),
            "calibration_artifact_status": "unavailable",
            "is_mock": False,
            "error": err_detail,
        }

    target_class = classification_result.get("predicted_grade", 2)
    return (
        {
            "status": "MOCK",
            "gradcam_heatmap_path": None,
            "overlay_image_path": None,
            "target_class": target_class,
            "calibrated_confidence": None,
            "raw_confidence": classification_result.get("raw_confidence"),
            "uncertainty_score": 0.118,
            "is_uncertain": False,
            "is_calibrated": False,
            "calibration_method": "uncalibrated",
            "is_mock": True,
        },
        {
            "available": True,
            "status": "MOCK",
            "gradcam_target_layer": None,
            "crop_borders": True,
            "used_shared_tensor": False,
            "calibration_method": "uncalibrated",
            "is_calibrated": False,
            "calibration_artifact_path": str(cal_artifact),
            "calibration_artifact_status": "unavailable",
            "is_mock": True,
            "error": err_detail,
        },
    )


def orchestrate_screening(
    case_id: str,
    image_path: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Main pipeline sequencer orchestrating all screening stages:
    QC -> Classification -> Segmentation -> Explainability -> Decision.
    """
    cfg = dict(config or {})
    cfg.setdefault("case_id", case_id)
    if not os.path.exists(image_path):
        raise ScreeningException(
            code=ErrorCode.IMAGE_NOT_FOUND,
            message=f"Retinal fundus image not found at {image_path}",
        )

    # 1. Quality Assessment Stage
    quality, quality_prov = _run_quality_stage(image_path, cfg)
    if not quality.get("is_gradable", True) or quality.get("overall_quality_score", 1.0) < 0.6:
        decision = evaluate_screening_decision(quality=quality, classification=None)
        provenance = {
            "quality": quality_prov,
            "classification": {"available": False, "status": "SKIPPED", "reason": "quality_rejected"},
            "segmentation": {"available": False, "status": "SKIPPED", "reason": "quality_rejected"},
            "explainability": {"available": False, "status": "SKIPPED", "reason": "quality_rejected"},
        }
        return format_pipeline_output(
            case_id=case_id,
            quality=quality,
            classification=None,
            segmentation=None,
            explainability=None,
            decision=decision,
            status="rejected_quality",
            provenance=provenance,
        )

    # 2. Classification Stage
    classification, cls_prov = _run_classification_stage(image_path, cfg)

    # 3. Segmentation Stage
    segmentation, seg_prov = _run_segmentation_stage(image_path, cfg)

    # 4. Explainability & Calibration Stage
    explainability, expl_prov = _run_explainability_stage(image_path, classification, cfg)

    # 5. Clinical Decision Engine
    decision = evaluate_screening_decision(
        quality=quality,
        classification=classification,
        explainability=explainability,
        segmentation=segmentation,
    )

    # Status: if classification is None, status is pending_review
    status = "completed" if classification else "pending_review"

    provenance = {
        "quality": quality_prov,
        "classification": cls_prov,
        "segmentation": seg_prov,
        "explainability": expl_prov,
    }

    # 6. Format Canonical Output
    return format_pipeline_output(
        case_id=case_id,
        quality=quality,
        classification=classification,
        segmentation=segmentation,
        explainability=explainability,
        decision=decision,
        status=status,
        provenance=provenance,
    )
