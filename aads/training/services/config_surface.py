"""Normalization helpers for the public continual-training config contract."""

from __future__ import annotations

from typing import Any, Dict, Optional

from aads.shared.json_utils import deep_merge
from aads.training.services.ood_score_selection import normalize_requested_primary_score_method

DEFAULT_BACKBONE_MODEL_NAME = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DEFAULT_FUSION_LAYERS = [2, 5, 8, 11]
DEFAULT_FUSION_OUTPUT_DIM = 768
DEFAULT_DEVICE = "cuda"
VALID_AUGMENTATION_POLICIES = {"none", "basic", "randaugment", "augmix"}


def _build_default_continual_surface(*, model_name: str, device: Any) -> Dict[str, Any]:
    return {
        "backbone": {"model_name": str(model_name)},
        "adapter": {
            "target_modules_strategy": "all_linear_transformer",
            "lora_r": 16,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
        },
        "fusion": {
            "layers": list(DEFAULT_FUSION_LAYERS),
            "output_dim": DEFAULT_FUSION_OUTPUT_DIM,
            "dropout": 0.1,
            "gating": "softmax",
        },
        "ood": {
            "threshold_factor": 3.0,
            "primary_score_method": "auto",
            "ber_enabled": False,
            "ber_lambda_old": 0.1,
            "ber_lambda_new": 0.1,
            "ber_warmup_steps": 50,
            "energy_temperature_mode": "auto",
            "energy_temperature": 1.0,
            "energy_temperature_range": [0.5, 3.0],
            "energy_temperature_steps": 16,
            "react_enabled": False,
            "react_percentile": 0.99,
            "react_apply_during_calibration": True,
            "react_apply_during_inference": True,
            "radial_l2_enabled": True,
            "radial_beta_range": [0.5, 2.0],
            "radial_beta_steps": 16,
            "real_split_enabled": True,
            "real_split_dev_fraction": 0.4,
            "real_split_min_per_slice": 2,
            "real_split_min_total": 30,
            "real_split_manifest_name": "ood_split_manifest.json",
            "enforce_oe_disjoint": True,
            "real_dev_selection_enabled": True,
            "real_dev_target_fpr": 0.05,
            "knn_backend": "auto",
            "knn_chunk_size": 2048,
            "sure_enabled": True,
            "sure_semantic_percentile": 90.0,
            "sure_confidence_percentile": 97.0,
            "conformal_enabled": True,
            "conformal_alpha": 0.05,
            "conformal_method": "raps",
            "conformal_raps_lambda": 0.2,
            "conformal_raps_k_reg": 1,
            "oe_enabled": True,
            "oe_loss_weight": 0.5,
            "oe_target": "uniform",
            "oe_root": "",
        },
        "classifier_rebalance": {
            "enabled": False,
            "epochs": 3,
            "learning_rate": 5e-5,
            "weight_decay": 0.0,
            "sampler": "weighted",
            "objective": "logit_adjusted_cross_entropy",
            "logit_adjustment_tau": 1.0,
        },
        "class_balance": {
            "allow_sampler_and_loss_rebalance": False,
        },
        "optimization": {
            "grad_accumulation_steps": 4,
            "max_grad_norm": 1.0,
            "mixed_precision": "auto",
            "label_smoothing": 0.0,
            "loss_name": "logitnorm",
            "logitnorm_tau": 1.0,
            "scheduler": {
                "name": "cosine",
                "warmup_ratio": 0.1,
                "min_lr": 1e-6,
                "step_on": "batch",
            },
        },
        "data": {
            "sampler": "auto",
            "loader_error_policy": "tolerant",
            "target_size": 224,
            "augmentation_policy": "randaugment",
            "randaugment_num_ops": 2,
            "randaugment_magnitude": 7,
            "augmix_severity": 3,
            "augmix_width": 3,
            "augmix_depth": -1,
            "augmix_alpha": 1.0,
            "allow_under_min_training": False,
            "cache_size": 1000,
            "validate_images_on_init": False,
        },
        # The early-stopping metric and mode and the best-checkpoint metric are left out on purpose:
        # normalize_continual_training_config derives each from the others when it is not given.
        "early_stopping": {
            "enabled": True,
            "patience": 5,
            "min_delta": 0.0,
        },
        "evaluation": {
            "emit_ood_gate": True,
            "require_ood_for_gate": True,
            "ood_benchmark_min_classes": 3,
            "min_in_distribution_samples": 30,
            "min_ood_samples": 30,
            "min_ood_samples_per_type": 5,
            "gate_auxiliary_ood_diagnostics": False,
        },
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "num_epochs": 10,
        "batch_size": 8,
        "device": str(device),
        "strict_model_loading": False,
        "seed": 42,
        "deterministic": True,
    }


def normalize_continual_training_config(
    training_continual: Optional[Dict[str, Any]],
    *,
    model_name: str = DEFAULT_BACKBONE_MODEL_NAME,
    device: Any = DEFAULT_DEVICE,
) -> Dict[str, Any]:
    normalized = deep_merge(
        _build_default_continual_surface(model_name=model_name, device=device),
        dict(training_continual or {}),
    )

    backbone = normalized["backbone"]
    adapter = normalized["adapter"]
    fusion = normalized["fusion"]
    ood = normalized["ood"]
    classifier_rebalance = normalized["classifier_rebalance"]
    class_balance = normalized["class_balance"]
    optimization = normalized["optimization"]
    scheduler = optimization["scheduler"]
    data = normalized["data"]
    early_stopping = normalized["early_stopping"]
    evaluation = normalized["evaluation"]

    backbone["model_name"] = str(backbone["model_name"])

    adapter["target_modules_strategy"] = str(adapter["target_modules_strategy"])
    adapter["lora_r"] = int(adapter["lora_r"])
    adapter["lora_alpha"] = int(adapter["lora_alpha"])
    adapter["lora_dropout"] = float(adapter["lora_dropout"])

    raw_layers = fusion["layers"]
    fusion["layers"] = [int(value) for value in list(raw_layers or DEFAULT_FUSION_LAYERS)]
    fusion["output_dim"] = int(fusion["output_dim"])
    fusion["dropout"] = float(fusion["dropout"])
    fusion["gating"] = str(fusion["gating"])

    normalized["learning_rate"] = float(normalized["learning_rate"])
    normalized["weight_decay"] = float(normalized["weight_decay"])
    normalized["num_epochs"] = int(normalized["num_epochs"])
    normalized["batch_size"] = int(normalized["batch_size"])
    normalized["device"] = str(normalized["device"])
    normalized["strict_model_loading"] = bool(normalized["strict_model_loading"])
    normalized["seed"] = int(normalized["seed"])
    normalized["deterministic"] = bool(normalized["deterministic"])

    ood["threshold_factor"] = float(ood["threshold_factor"])
    ood["primary_score_method"] = normalize_requested_primary_score_method(ood["primary_score_method"])
    ood["ber_enabled"] = bool(ood["ber_enabled"])
    ood["ber_lambda_old"] = float(ood["ber_lambda_old"])
    ood["ber_lambda_new"] = float(ood["ber_lambda_new"])
    ood["ber_warmup_steps"] = int(ood["ber_warmup_steps"])
    ood["energy_temperature_mode"] = str(ood["energy_temperature_mode"])
    ood["energy_temperature"] = float(ood["energy_temperature"])
    raw_energy_range = list(ood["energy_temperature_range"])
    if len(raw_energy_range) < 2:
        raw_energy_range = [0.5, 3.0]
    ood["energy_temperature_range"] = [float(raw_energy_range[0]), float(raw_energy_range[1])]
    ood["energy_temperature_steps"] = int(ood["energy_temperature_steps"])
    ood["react_enabled"] = bool(ood["react_enabled"])
    ood["react_percentile"] = float(ood["react_percentile"])
    if not 0.0 < ood["react_percentile"] <= 1.0:
        raise ValueError("training.continual.ood.react_percentile must be in (0, 1].")
    ood["react_apply_during_calibration"] = bool(ood["react_apply_during_calibration"])
    ood["react_apply_during_inference"] = bool(ood["react_apply_during_inference"])
    ood["radial_l2_enabled"] = bool(ood["radial_l2_enabled"])
    raw_beta_range = list(ood["radial_beta_range"])
    if len(raw_beta_range) < 2:
        raw_beta_range = [0.5, 2.0]
    ood["radial_beta_range"] = [float(raw_beta_range[0]), float(raw_beta_range[1])]
    ood["radial_beta_steps"] = int(ood["radial_beta_steps"])
    ood["real_split_enabled"] = bool(ood["real_split_enabled"])
    ood["real_split_dev_fraction"] = max(0.05, min(0.95, float(ood["real_split_dev_fraction"])))
    ood["real_split_min_per_slice"] = max(2, int(ood["real_split_min_per_slice"]))
    ood["real_split_min_total"] = max(0, int(ood["real_split_min_total"]))
    ood["real_split_manifest_name"] = str(
        ood["real_split_manifest_name"] or "ood_split_manifest.json"
    )
    ood["enforce_oe_disjoint"] = bool(ood["enforce_oe_disjoint"])
    ood["real_dev_selection_enabled"] = bool(ood["real_dev_selection_enabled"])
    ood["real_dev_target_fpr"] = max(0.0, min(1.0, float(ood["real_dev_target_fpr"])))
    ood["knn_backend"] = str(ood["knn_backend"])
    ood["knn_chunk_size"] = int(ood["knn_chunk_size"])
    ood["sure_enabled"] = bool(ood["sure_enabled"])
    ood["sure_semantic_percentile"] = float(ood["sure_semantic_percentile"])
    ood["sure_confidence_percentile"] = float(ood["sure_confidence_percentile"])
    ood["conformal_enabled"] = bool(ood["conformal_enabled"])
    ood["conformal_alpha"] = float(ood["conformal_alpha"])
    ood["conformal_method"] = str(ood["conformal_method"])
    ood["conformal_raps_lambda"] = float(ood["conformal_raps_lambda"])
    ood["conformal_raps_k_reg"] = int(ood["conformal_raps_k_reg"])
    ood["oe_enabled"] = bool(ood["oe_enabled"])
    ood["oe_loss_weight"] = float(ood["oe_loss_weight"])
    if ood["oe_loss_weight"] < 0.0:
        raise ValueError("training.continual.ood.oe_loss_weight must be non-negative.")
    ood["oe_target"] = str(ood["oe_target"]).strip().lower()
    if ood["oe_target"] not in {"uniform"}:
        raise ValueError("training.continual.ood.oe_target must be 'uniform'.")
    ood["oe_root"] = str(ood["oe_root"] or "")

    classifier_rebalance["enabled"] = bool(classifier_rebalance["enabled"])
    classifier_rebalance["epochs"] = int(classifier_rebalance["epochs"])
    if classifier_rebalance["epochs"] < 1:
        raise ValueError("training.continual.classifier_rebalance.epochs must be at least 1.")
    classifier_rebalance["learning_rate"] = float(classifier_rebalance["learning_rate"])
    if classifier_rebalance["learning_rate"] <= 0.0:
        raise ValueError("training.continual.classifier_rebalance.learning_rate must be positive.")
    classifier_rebalance["weight_decay"] = float(classifier_rebalance["weight_decay"])
    classifier_rebalance["sampler"] = str(classifier_rebalance["sampler"]).strip().lower()
    if classifier_rebalance["sampler"] not in {"weighted", "shuffle", "auto"}:
        raise ValueError(
            "training.continual.classifier_rebalance.sampler must be one of: auto, shuffle, weighted."
        )
    classifier_rebalance["objective"] = str(
        classifier_rebalance["objective"]
    ).strip().lower()
    if classifier_rebalance["objective"] not in {"cross_entropy", "logit_adjusted_cross_entropy"}:
        raise ValueError(
            "training.continual.classifier_rebalance.objective must be one of: "
            "cross_entropy, logit_adjusted_cross_entropy."
        )
    classifier_rebalance["logit_adjustment_tau"] = float(
        classifier_rebalance["logit_adjustment_tau"]
    )
    if classifier_rebalance["logit_adjustment_tau"] < 0.0:
        raise ValueError("training.continual.classifier_rebalance.logit_adjustment_tau must be non-negative.")

    class_balance["allow_sampler_and_loss_rebalance"] = bool(
        class_balance["allow_sampler_and_loss_rebalance"]
    )

    optimization["grad_accumulation_steps"] = int(optimization["grad_accumulation_steps"])
    optimization["max_grad_norm"] = float(optimization["max_grad_norm"])
    optimization["mixed_precision"] = str(optimization["mixed_precision"])
    optimization["label_smoothing"] = float(optimization["label_smoothing"])
    optimization["loss_name"] = str(optimization["loss_name"])
    optimization["logitnorm_tau"] = float(optimization["logitnorm_tau"])
    scheduler["name"] = str(scheduler["name"])
    scheduler["warmup_ratio"] = float(scheduler["warmup_ratio"])
    scheduler["min_lr"] = float(scheduler["min_lr"])
    scheduler["step_on"] = str(scheduler["step_on"])

    data["sampler"] = str(data["sampler"])
    data["loader_error_policy"] = str(data["loader_error_policy"])
    data["target_size"] = int(data["target_size"])
    data["augmentation_policy"] = str(data["augmentation_policy"]).strip().lower()
    if data["augmentation_policy"] not in VALID_AUGMENTATION_POLICIES:
        raise ValueError(
            "training.continual.data.augmentation_policy must be one of: "
            + ", ".join(sorted(VALID_AUGMENTATION_POLICIES))
        )
    data["randaugment_num_ops"] = int(data["randaugment_num_ops"])
    if data["randaugment_num_ops"] < 1:
        raise ValueError("training.continual.data.randaugment_num_ops must be at least 1.")
    data["randaugment_magnitude"] = int(data["randaugment_magnitude"])
    if not 0 <= data["randaugment_magnitude"] <= 30:
        raise ValueError("training.continual.data.randaugment_magnitude must be between 0 and 30.")
    data["augmix_severity"] = int(data["augmix_severity"])
    if not 1 <= data["augmix_severity"] <= 10:
        raise ValueError("training.continual.data.augmix_severity must be between 1 and 10.")
    data["augmix_width"] = int(data["augmix_width"])
    if data["augmix_width"] < 1:
        raise ValueError("training.continual.data.augmix_width must be at least 1.")
    data["augmix_depth"] = int(data["augmix_depth"])
    if data["augmix_depth"] == 0 or data["augmix_depth"] < -1:
        raise ValueError("training.continual.data.augmix_depth must be -1 or a positive integer.")
    data["augmix_alpha"] = float(data["augmix_alpha"])
    if data["augmix_alpha"] <= 0.0:
        raise ValueError("training.continual.data.augmix_alpha must be positive.")
    data["allow_under_min_training"] = bool(data["allow_under_min_training"])
    data["cache_size"] = int(data["cache_size"])
    data["validate_images_on_init"] = bool(data["validate_images_on_init"])

    evaluation_best_metric = str(evaluation.get("best_metric", early_stopping.get("metric", "val_loss")))
    evaluation["best_metric"] = evaluation_best_metric
    evaluation["emit_ood_gate"] = bool(evaluation["emit_ood_gate"])
    evaluation["require_ood_for_gate"] = bool(evaluation["require_ood_for_gate"])
    evaluation["ood_benchmark_min_classes"] = int(evaluation["ood_benchmark_min_classes"])
    evaluation["min_in_distribution_samples"] = int(evaluation["min_in_distribution_samples"])
    evaluation["min_ood_samples"] = int(evaluation["min_ood_samples"])
    evaluation["min_ood_samples_per_type"] = int(evaluation["min_ood_samples_per_type"])
    evaluation["gate_auxiliary_ood_diagnostics"] = bool(
        evaluation["gate_auxiliary_ood_diagnostics"]
    )
    evaluation.pop("ood_fallback_strategy", None)
    evaluation.pop("ood_benchmark_auto_run", None)

    early_metric = str(early_stopping.get("metric", evaluation_best_metric))
    inferred_mode = "min" if early_metric in {"val_loss", "generalization_gap"} else "max"
    early_stopping["enabled"] = bool(early_stopping["enabled"])
    early_stopping["metric"] = early_metric
    early_stopping["mode"] = str(early_stopping.get("mode", inferred_mode))
    early_stopping["patience"] = int(early_stopping["patience"])
    early_stopping["min_delta"] = float(early_stopping["min_delta"])

    return normalized


def extract_continual_training_config(
    config: Optional[Dict[str, Any]],
    *,
    model_name: str = DEFAULT_BACKBONE_MODEL_NAME,
    device: Any = DEFAULT_DEVICE,
) -> Dict[str, Any]:
    payload = dict(config or {})
    if not payload:
        source: Dict[str, Any] = {}
    else:
        training = payload.get("training")
        if isinstance(training, dict) and isinstance(training.get("continual"), dict):
            source = dict(training.get("continual", {}))
        elif any(
            key in payload
            for key in ("backbone", "adapter", "fusion", "ood", "optimization", "data", "early_stopping", "evaluation")
        ):
            source = payload
        else:
            raise ValueError(
                "Continual training config must be provided under training.continual or as a canonical continual block."
            )
    return normalize_continual_training_config(source, model_name=model_name, device=device)
