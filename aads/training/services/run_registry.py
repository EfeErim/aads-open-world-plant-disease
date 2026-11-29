"""Build a local training-run registry for Pareto preparation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aads.shared.coercion import utc_now_iso
from aads.shared.json_utils import nested_dict, read_json, write_json
from aads.training.services.optimization import (
    OPTIMIZATION_PROFILE,
    build_bayesian_recommendations,
    build_pareto_frontiers,
)
from aads.training.services.traceability import (
    build_experiment_manifest,
    build_optimization_record,
    load_authoritative_artifacts_from_root,
)

JsonDict = dict[str, Any]

REGISTRY_SCHEMA = "v1_training_run_registry"
TRIAL_SCHEMA = "v1_training_registry_trial"
LINEAGE_SCHEMA = "v1_artifact_lineage_report"
PRIORITY_KEY = "artifact_root_priority"
UNRANKED_PRIORITY = 99
AUTOMATIC_WINS_FILENAME = "automatic_wins.md"
MACRO_F1 = "classification.macro_f1"
OOD_AUROC = "ood.ood_auroc"
OOD_FPR = "ood.ood_false_positive_rate"


def _text(payload: Mapping[str, Any], key: str) -> str:
    """The value under ``key`` as a string; a missing, null or empty value is ""."""
    return str(payload.get(key) or "")


def _optional_text(payload: Mapping[str, Any], key: str) -> str | None:
    """The value under ``key`` as a string, or None when the key is missing or null."""
    value = payload.get(key)
    return None if value is None else str(value)


@dataclass(frozen=True)
class RegistrySource:
    """Where a trial record was found on disk."""

    run_dir: str | None
    artifact_root: str | None
    artifact_root_priority: int

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RegistrySource:
        return cls(
            run_dir=_optional_text(payload, "run_dir"),
            artifact_root=_optional_text(payload, "artifact_root"),
            artifact_root_priority=int(payload.get(PRIORITY_KEY, UNRANKED_PRIORITY)),
        )

    def to_dict(self) -> JsonDict:
        return {
            "run_dir": self.run_dir,
            "artifact_root": self.artifact_root,
            PRIORITY_KEY: self.artifact_root_priority,
        }


@dataclass(frozen=True)
class RegistryTrial:
    """A typed view of one registry trial record.

    ``payload`` is the record exactly as it is written to ``trials.jsonl`` and handed to the
    optimization module; the other fields are read from it once.
    """

    payload: JsonDict
    source: RegistrySource
    record_quality: str | None
    run_id: str | None
    run_label: str | None
    created_at: str | None
    adapter_export_path: str
    comparability: JsonDict
    status: JsonDict
    objectives: JsonDict
    objective_directions: JsonDict
    parameters: JsonDict
    manifest_artifacts: JsonDict
    manifest_dataset_key: str | None

    @classmethod
    def from_payload(cls, payload: JsonDict) -> RegistryTrial:
        manifest = nested_dict(payload, "experiment_manifest")
        return cls(
            payload=payload,
            source=RegistrySource.from_payload(nested_dict(payload, "registry_source")),
            record_quality=_optional_text(payload, "record_quality"),
            run_id=_optional_text(payload, "run_id"),
            run_label=_optional_text(payload, "run_label"),
            created_at=_optional_text(payload, "created_at"),
            adapter_export_path=_text(payload, "adapter_export_path"),
            comparability=nested_dict(payload, "comparability"),
            status=nested_dict(payload, "status"),
            objectives=nested_dict(payload, "objectives"),
            objective_directions=nested_dict(payload, "objective_directions"),
            parameters=nested_dict(payload, "parameters"),
            manifest_artifacts=nested_dict(manifest, "artifacts"),
            manifest_dataset_key=_optional_text(manifest, "dataset_key"),
        )

    @property
    def cohort_key(self) -> str:
        return _text(self.comparability, "cohort_key")

    @property
    def sort_created_at(self) -> str:
        return self.created_at or ""


def discover_artifact_roots(runs_root: str | Path) -> list[Path]:
    root = Path(runs_root)
    candidates: set[Path] = set()
    if not root.exists():
        return []
    for summary_path in root.rglob("training/summary.json"):
        if "_index" in summary_path.parts:
            continue
        candidates.add(summary_path.parent.parent)
    for optimization_path in root.rglob("training/optimization_record.json"):
        if "_index" in optimization_path.parts:
            continue
        candidates.add(optimization_path.parent.parent)
    for manifest_path in root.rglob("training/experiment_manifest.json"):
        if "_index" in manifest_path.parts:
            continue
        candidates.add(manifest_path.parent.parent)
    return sorted(candidates, key=lambda item: str(item).lower())


def _find_run_dir(artifact_root: Path, runs_root: Path) -> Path:
    current = artifact_root.resolve()
    runs_root = runs_root.resolve()
    while current != current.parent:
        if current.parent == runs_root:
            return current
        if current.parent.is_relative_to(runs_root) and (
            (current / "outputs").is_dir()
            or (current / "telemetry").is_dir()
            or (current / "checkpoint_state").is_dir()
            or (current / "notebooks").is_dir()
        ):
            return current
        current = current.parent
    return artifact_root


def _artifact_root_priority(artifact_root: Path) -> int:
    normalized = artifact_root.as_posix().lower()
    if "/outputs/colab_notebook_training/artifacts" in normalized:
        return 0
    if normalized.endswith("/checkpoint_state/artifacts"):
        return 1
    if normalized.endswith("/telemetry/artifacts"):
        return 2
    if normalized.endswith("/training_metrics"):
        return 3
    return 4


def _read_json_if_exists(path: Path, *, default: Any) -> Any:
    if not path.exists():
        return default
    return read_json(path, default=default)


def _collect_summary_payload(artifact_root: Path, run_dir: Path) -> JsonDict:
    summary = _read_json_if_exists(artifact_root / "training" / "summary.json", default={})
    if isinstance(summary, dict) and summary:
        return dict(summary)

    telemetry_summary = _read_json_if_exists(run_dir / "telemetry" / "summary.json", default={})
    checkpoint_summary = _read_json_if_exists(run_dir / "checkpoint_state" / "summary.json", default={})
    merged: JsonDict = {}
    for payload in (nested_dict(telemetry_summary, "run_overview"), checkpoint_summary):
        if isinstance(payload, dict):
            merged.update({key: value for key, value in payload.items() if value not in (None, "", [], {})})
    return merged


def _load_traceability_record(artifact_root: Path) -> tuple[JsonDict, JsonDict, str]:
    manifest_path = artifact_root / "training" / "experiment_manifest.json"
    optimization_path = artifact_root / "training" / "optimization_record.json"
    if manifest_path.exists() and optimization_path.exists():
        manifest = read_json(manifest_path, default={}, expect_type=dict)
        optimization = read_json(optimization_path, default={}, expect_type=dict)
        return dict(manifest), dict(optimization), "canonical"
    return {}, {}, "backfilled"


def _build_backfilled_records(artifact_root: Path, run_dir: Path) -> tuple[JsonDict, JsonDict]:
    summary = _collect_summary_payload(artifact_root, run_dir)
    run_context = _read_json_if_exists(artifact_root / "training" / "run_context.json", default={})
    production_readiness = _read_json_if_exists(artifact_root / "production_readiness.json", default={})
    authoritative_artifacts = load_authoritative_artifacts_from_root(
        artifact_root,
        classification_split=_text(nested_dict(production_readiness, "classification_evidence"), "split_name"),
    )
    surface = _text(summary, "surface").strip() or None
    created_at = _text(summary, "created_at") or _text(nested_dict(run_context), "created_at")
    manifest = build_experiment_manifest(
        summary_payload=summary,
        run_context_payload=run_context,
        artifact_root=artifact_root,
        explicit_surface=surface,
        created_at=created_at,
        record_quality="backfilled",
    )
    optimization = build_optimization_record(
        summary_payload=summary,
        run_context_payload=run_context,
        production_readiness_payload=production_readiness,
        authoritative_artifacts=authoritative_artifacts,
        artifact_root=artifact_root,
        explicit_surface=surface,
        created_at=created_at,
        record_quality="backfilled",
    )
    return manifest, optimization


def _build_trial_record(
    *,
    artifact_root: Path,
    run_dir: Path,
    experiment_manifest: JsonDict,
    optimization_record: JsonDict,
    record_quality: str,
) -> RegistryTrial:
    source = RegistrySource(
        run_dir=str(run_dir),
        artifact_root=str(artifact_root),
        artifact_root_priority=_artifact_root_priority(artifact_root),
    )
    record = dict(optimization_record)
    record["schema_version"] = TRIAL_SCHEMA
    record["registry_source"] = source.to_dict()
    record["experiment_manifest"] = experiment_manifest
    record["record_quality"] = record_quality
    return RegistryTrial.from_payload(record)


def _choose_preferred_trial(left: RegistryTrial, right: RegistryTrial) -> RegistryTrial:
    left_quality = left.record_quality or "backfilled"
    right_quality = right.record_quality or "backfilled"
    if left_quality != right_quality:
        return left if left_quality == "canonical" else right
    left_priority = left.source.artifact_root_priority
    right_priority = right.source.artifact_root_priority
    if left_priority != right_priority:
        return left if left_priority < right_priority else right
    return left


def collect_trial_records(runs_root: str | Path) -> list[JsonDict]:
    root = Path(runs_root)
    selected: dict[tuple[str, str], RegistryTrial] = {}
    for artifact_root in discover_artifact_roots(root):
        run_dir = _find_run_dir(artifact_root, root)
        manifest, optimization, quality = _load_traceability_record(artifact_root)
        if not manifest or not optimization:
            manifest, optimization = _build_backfilled_records(artifact_root, run_dir)
            quality = "backfilled"
        trial = _build_trial_record(
            artifact_root=artifact_root,
            run_dir=run_dir,
            experiment_manifest=manifest,
            optimization_record=optimization,
            record_quality=quality,
        )
        key = (run_dir.name, trial.run_id or str(artifact_root))
        current = selected.get(key)
        selected[key] = trial if current is None else _choose_preferred_trial(current, trial)
    ordered = sorted(selected.values(), key=lambda item: (item.sort_created_at, item.run_id or ""))
    return [trial.payload for trial in ordered]


def build_pareto_inputs(trials: Iterable[RegistryTrial]) -> JsonDict:
    grouped: dict[str, list[RegistryTrial]] = defaultdict(list)
    incomplete: list[RegistryTrial] = []
    for trial in trials:
        if trial.cohort_key:
            grouped[trial.cohort_key].append(trial)
        else:
            incomplete.append(trial)
    cohorts = []
    for cohort_key, cohort_trials in sorted(grouped.items(), key=lambda item: item[0]):
        cohorts.append(
            {
                "cohort_key": cohort_key,
                "comparability": dict(cohort_trials[0].comparability),
                "run_count": len(cohort_trials),
                "runs": [
                    {
                        "run_id": trial.run_id,
                        "run_label": trial.run_label,
                        "created_at": trial.created_at,
                        "record_quality": trial.record_quality,
                        "status": dict(trial.status),
                        "objectives": dict(trial.objectives),
                        "objective_directions": dict(trial.objective_directions),
                        "parameters": dict(trial.parameters),
                        "artifact_root": trial.source.artifact_root,
                    }
                    for trial in sorted(cohort_trials, key=lambda item: item.sort_created_at)
                ],
            }
        )
    return {
        "schema_version": REGISTRY_SCHEMA,
        "generated_at": utc_now_iso(),
        "optimization_profile": OPTIMIZATION_PROFILE,
        "cohort_count": len(cohorts),
        "cohorts": cohorts,
        "incomplete_trials": [
            {
                "run_id": trial.run_id,
                "run_label": trial.run_label,
                "record_quality": trial.record_quality,
                "artifact_root": trial.source.artifact_root,
            }
            for trial in incomplete
        ],
    }


def _format_metric(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "n/a"


def _format_parameter_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value or "n/a")


def _set_value(parameters: Mapping[str, Any], key: str) -> Any:
    """The parameter value, or None when it is missing, null or empty."""
    value = parameters.get(key)
    return None if value in (None, "") else value


def _switch(parameters: Mapping[str, Any], key: str) -> bool | None:
    """A recorded on/off parameter, or None when the run did not record it at all."""
    return bool(parameters[key]) if key in parameters else None


@dataclass(frozen=True)
class WinnerParameters:
    """The training parameters that the automatic-wins report highlights for a frontier run."""

    label_smoothing: Any
    energy_temperature_mode: str
    energy_temperature: Any
    react_enabled: bool | None
    react_percentile: Any
    augmentation_policy: str
    randaugment_num_ops: Any
    randaugment_magnitude: Any
    augmix: tuple[tuple[str, Any], ...]
    rebalance_enabled: bool | None
    rebalance_objective: str
    rebalance_sampler: str
    rebalance_epochs: Any
    rebalance_tau: Any
    oe_enabled: bool | None
    oe_target: str
    oe_loss_weight: Any

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, Any]) -> WinnerParameters:
        return cls(
            label_smoothing=_set_value(parameters, "training.optimization.label_smoothing"),
            energy_temperature_mode=_text(parameters, "training.ood.energy_temperature_mode").strip(),
            energy_temperature=_set_value(parameters, "training.ood.energy_temperature"),
            react_enabled=_switch(parameters, "training.ood.react_enabled"),
            react_percentile=_set_value(parameters, "training.ood.react_percentile"),
            augmentation_policy=_text(parameters, "training.data.augmentation_policy").strip(),
            randaugment_num_ops=_set_value(parameters, "training.data.randaugment_num_ops"),
            randaugment_magnitude=_set_value(parameters, "training.data.randaugment_magnitude"),
            augmix=tuple(
                (label, _set_value(parameters, f"training.data.augmix_{label}"))
                for label in ("severity", "width", "depth", "alpha")
            ),
            rebalance_enabled=_switch(parameters, "training.classifier_rebalance.enabled"),
            rebalance_objective=_text(parameters, "training.classifier_rebalance.objective").strip(),
            rebalance_sampler=_text(parameters, "training.classifier_rebalance.sampler").strip(),
            rebalance_epochs=_set_value(parameters, "training.classifier_rebalance.epochs"),
            rebalance_tau=_set_value(parameters, "training.classifier_rebalance.logit_adjustment_tau"),
            oe_enabled=_switch(parameters, "training.ood.oe_enabled"),
            oe_target=_text(parameters, "training.ood.oe_target").strip(),
            oe_loss_weight=_set_value(parameters, "training.ood.oe_loss_weight"),
        )


def _with_details(label: str, details: list[str]) -> str:
    return f"{label} ({', '.join(details)})" if details else label


def _winner_parameter_highlights(parameters: WinnerParameters) -> list[tuple[str, str]]:
    highlights: list[tuple[str, str]] = []

    if parameters.label_smoothing is not None:
        highlights.append(("label smoothing", _format_parameter_value(parameters.label_smoothing)))

    if parameters.energy_temperature_mode:
        energy_detail = parameters.energy_temperature_mode
        if energy_detail == "fixed" and parameters.energy_temperature is not None:
            energy_detail = f"{energy_detail} ({_format_parameter_value(parameters.energy_temperature)})"
        highlights.append(("energy temperature", energy_detail))

    if parameters.react_enabled is not None:
        react_detail = "off"
        if parameters.react_enabled:
            react_detail = "on"
            if parameters.react_percentile is not None:
                react_detail = f"on (percentile {_format_parameter_value(parameters.react_percentile)})"
        highlights.append(("ReAct", react_detail))

    if parameters.augmentation_policy:
        augmentation_detail = parameters.augmentation_policy
        if augmentation_detail == "randaugment":
            randaugment_parts = []
            if parameters.randaugment_num_ops is not None:
                randaugment_parts.append(f"ops {_format_parameter_value(parameters.randaugment_num_ops)}")
            if parameters.randaugment_magnitude is not None:
                randaugment_parts.append(f"magnitude {_format_parameter_value(parameters.randaugment_magnitude)}")
            augmentation_detail = _with_details(augmentation_detail, randaugment_parts)
        elif augmentation_detail == "augmix":
            augmix_parts = [
                f"{label} {_format_parameter_value(value)}" for label, value in parameters.augmix if value is not None
            ]
            augmentation_detail = _with_details(augmentation_detail, augmix_parts)
        highlights.append(("augmentation", augmentation_detail))

    if parameters.rebalance_enabled is not None:
        rebalance_detail = "off"
        if parameters.rebalance_enabled:
            rebalance_parts = []
            if parameters.rebalance_objective:
                rebalance_parts.append(parameters.rebalance_objective)
            if parameters.rebalance_sampler:
                rebalance_parts.append(f"sampler {parameters.rebalance_sampler}")
            if parameters.rebalance_epochs is not None:
                rebalance_parts.append(f"epochs {_format_parameter_value(parameters.rebalance_epochs)}")
            if parameters.rebalance_tau is not None:
                rebalance_parts.append(f"tau {_format_parameter_value(parameters.rebalance_tau)}")
            rebalance_detail = _with_details("on", rebalance_parts)
        highlights.append(("classifier rebalance", rebalance_detail))

    if parameters.oe_enabled is not None:
        oe_detail = "off"
        if parameters.oe_enabled:
            oe_parts = []
            if parameters.oe_target:
                oe_parts.append(parameters.oe_target)
            if parameters.oe_loss_weight is not None:
                oe_parts.append(f"weight {_format_parameter_value(parameters.oe_loss_weight)}")
            oe_detail = _with_details("on", oe_parts)
        highlights.append(("OE", oe_detail))

    return highlights


@dataclass(frozen=True)
class FrontierRun:
    run_id: str
    artifact_root: str
    readiness_status: str
    macro_f1: Any
    ood_auroc: Any
    ood_false_positive_rate: Any
    parameters: WinnerParameters

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FrontierRun:
        objectives = nested_dict(payload, "objectives")
        return cls(
            run_id=_text(payload, "run_id"),
            artifact_root=_text(payload, "artifact_root"),
            readiness_status=_text(nested_dict(payload, "status"), "readiness_status"),
            macro_f1=objectives.get(MACRO_F1),
            ood_auroc=objectives.get(OOD_AUROC),
            ood_false_positive_rate=objectives.get(OOD_FPR),
            parameters=WinnerParameters.from_parameters(nested_dict(payload, "parameters")),
        )


@dataclass(frozen=True)
class ExcludedRun:
    run_id: str
    reason: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ExcludedRun:
        return cls(run_id=_text(payload, "run_id"), reason=_text(payload, "reason"))


@dataclass(frozen=True)
class FrontierCohort:
    """One cohort of ``build_pareto_frontiers`` output, as the automatic-wins report reads it."""

    cohort_key: str
    crop_name: str
    part_name: str
    eligible_run_count: int
    excluded_run_count: int
    frontier_count: int
    frontier_runs: tuple[FrontierRun, ...]
    excluded_runs: tuple[ExcludedRun, ...]

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FrontierCohort:
        comparability = nested_dict(payload, "comparability")
        return cls(
            cohort_key=_text(payload, "cohort_key"),
            crop_name=_text(comparability, "crop_name") or "unknown",
            part_name=_text(comparability, "part_name") or "unspecified",
            eligible_run_count=int(payload["eligible_run_count"]),
            excluded_run_count=int(payload["excluded_run_count"]),
            frontier_count=int(payload["frontier_count"]),
            frontier_runs=tuple(
                FrontierRun.from_payload(run) for run in payload["frontier_runs"] if isinstance(run, Mapping)
            ),
            excluded_runs=tuple(
                ExcludedRun.from_payload(run) for run in payload["excluded_runs"] if isinstance(run, Mapping)
            ),
        )


@dataclass(frozen=True)
class RegistryCounts:
    generated_at: str
    trial_count: int
    cohort_count: int
    canonical_count: int
    backfilled_count: int


def _render_automatic_wins_markdown(*, counts: RegistryCounts, cohorts: list[FrontierCohort]) -> str:
    lines: list[str] = [
        "# Automatic Wins",
        "",
        "Generated automatically from the local run registry. A cohort `win` means a Pareto-frontier run inside one comparable cohort.",
        "",
        "## Registry Snapshot",
        "",
        f"- Generated at: `{counts.generated_at}`",
        f"- Optimization profile: `{OPTIMIZATION_PROFILE}`",
        f"- Indexed trials: `{counts.trial_count}`",
        f"- Comparable cohorts: `{counts.cohort_count}`",
        f"- Canonical records: `{counts.canonical_count}`",
        f"- Backfilled records: `{counts.backfilled_count}`",
        "",
        "## Cohort Winners",
        "",
    ]

    if not cohorts:
        lines.append("No comparable cohorts were indexed.")
        lines.append("")
        return "\n".join(lines)

    for cohort in cohorts:
        lines.extend(
            [
                f"### {cohort.crop_name} / {cohort.part_name}",
                "",
                f"- Cohort key: `{cohort.cohort_key}`",
                f"- Eligible runs: `{cohort.eligible_run_count}`",
                f"- Excluded runs: `{cohort.excluded_run_count}`",
                f"- Frontier wins: `{cohort.frontier_count}`",
                "",
            ]
        )
        if cohort.frontier_runs:
            lines.append("| Run ID | Macro F1 | OOD AUROC | OOD FPR | Readiness | Artifact Root |")
            lines.append("| --- | ---: | ---: | ---: | --- | --- |")
            for run in cohort.frontier_runs:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            run.run_id,
                            _format_metric(run.macro_f1),
                            _format_metric(run.ood_auroc),
                            _format_metric(run.ood_false_positive_rate),
                            run.readiness_status,
                            f"`{run.artifact_root}`",
                        ]
                    )
                    + " |"
                )
            lines.append("")
            highlight_lines = []
            for run in cohort.frontier_runs:
                highlights = _winner_parameter_highlights(run.parameters)
                if highlights:
                    highlight_lines.append(
                        f"- `{run.run_id}`: " + "; ".join(f"{label} `{value}`" for label, value in highlights)
                    )
            if highlight_lines:
                lines.append("#### Winner Config Highlights")
                lines.append("")
                lines.extend(highlight_lines)
                lines.append("")
        else:
            lines.append("No eligible Pareto-frontier wins were found for this cohort.")
            if cohort.excluded_runs:
                lines.append("")
                lines.append("| Excluded Run ID | Reason |")
                lines.append("| --- | --- |")
                for excluded in cohort.excluded_runs:
                    lines.append(f"| {excluded.run_id} | {excluded.reason} |")
            lines.append("")

    return "\n".join(lines)


@dataclass(frozen=True)
class LineageRow:
    """One adapter's path from training run to readiness evidence."""

    run_id: str | None
    crop_name: str | None
    part_name: str | None
    dataset_key: str | None
    record_quality: str | None
    artifact_root: str | None
    adapter_export_path: str
    readiness_status: str | None
    readiness_evidence_path: str

    @classmethod
    def from_trial(cls, trial: RegistryTrial) -> LineageRow:
        artifacts = trial.manifest_artifacts
        return cls(
            run_id=trial.run_id,
            crop_name=_optional_text(trial.comparability, "crop_name"),
            part_name=_optional_text(trial.comparability, "part_name"),
            dataset_key=_optional_text(trial.comparability, "dataset_key") or trial.manifest_dataset_key,
            record_quality=trial.record_quality,
            artifact_root=trial.source.artifact_root,
            adapter_export_path=(
                _text(artifacts, "adapter_export_path")
                or _text(artifacts, "adapter_dir")
                or trial.adapter_export_path
            ),
            readiness_status=_optional_text(trial.status, "readiness_status"),
            readiness_evidence_path=(
                _text(artifacts, "production_readiness") or _text(artifacts, "production_readiness_json")
            ),
        )

    @property
    def is_missing_lineage(self) -> bool:
        return not self.artifact_root or not self.readiness_status

    def to_dict(self) -> JsonDict:
        return {
            "run_id": self.run_id,
            "crop_name": self.crop_name,
            "part_name": self.part_name,
            "dataset_key": self.dataset_key,
            "record_quality": self.record_quality,
            "artifact_root": self.artifact_root,
            "adapter_export_path": self.adapter_export_path,
            "readiness_status": self.readiness_status,
            "readiness_evidence_path": self.readiness_evidence_path,
        }


def _lineage_report_payload(rows: list[LineageRow]) -> JsonDict:
    return {
        "schema_version": LINEAGE_SCHEMA,
        "generated_at": utc_now_iso(),
        "adapter_count": len(rows),
        "missing_lineage_count": sum(1 for row in rows if row.is_missing_lineage),
        "adapters": [row.to_dict() for row in rows],
    }


def _render_summary_dashboard(counts: RegistryCounts, rows: list[LineageRow]) -> str:
    lines = [
        "# Run Registry Dashboard",
        "",
        f"- Generated at: `{counts.generated_at}`",
        f"- Indexed trials: `{counts.trial_count}`",
        f"- Comparable cohorts: `{counts.cohort_count}`",
        f"- Adapter lineage rows: `{len(rows)}`",
        f"- Missing lineage rows: `{sum(1 for row in rows if row.is_missing_lineage)}`",
        "",
        "## Adapters To Readiness",
        "",
        "| Run ID | Crop | Part | Readiness | Artifact Root |",
        "| --- | --- | --- | --- | --- |",
    ]
    if not rows:
        lines.append("| n/a | n/a | n/a | n/a | n/a |")
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.run_id or "",
                    row.crop_name or "",
                    row.part_name or "",
                    row.readiness_status or "",
                    f"`{row.artifact_root or ''}`",
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def write_registry(
    *,
    trials: Iterable[JsonDict],
    output_root: str | Path,
    enable_bayesian_proposals: bool = True,
    proposal_count: int = 3,
    candidate_pool_size: int = 256,
    random_seed: int = 42,
    search_space_payload: Any = None,
) -> JsonDict:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    trial_payloads = list(trials)
    registry_trials = [RegistryTrial.from_payload(payload) for payload in trial_payloads]
    trials_jsonl = root / "trials.jsonl"
    with trials_jsonl.open("w", encoding="utf-8") as handle:
        for payload in trial_payloads:
            handle.write(json.dumps(payload, ensure_ascii=False))
            handle.write("\n")

    pareto_inputs = build_pareto_inputs(registry_trials)
    pareto_inputs_path = write_json(root / "pareto_inputs.json", pareto_inputs, ensure_ascii=False)
    pareto_frontiers = build_pareto_frontiers(trial_payloads)
    pareto_frontiers_path = write_json(root / "pareto_frontiers.json", pareto_frontiers, ensure_ascii=False)
    bayesian_recommendations_path = root / "bayesian_recommendations.json"
    bayesian_recommendations = None
    if enable_bayesian_proposals:
        bayesian_recommendations = build_bayesian_recommendations(
            trial_payloads,
            proposal_count=proposal_count,
            candidate_pool_size=candidate_pool_size,
            random_seed=random_seed,
            search_space_payload=search_space_payload,
        )
        write_json(bayesian_recommendations_path, bayesian_recommendations, ensure_ascii=False)
    elif bayesian_recommendations_path.exists():
        bayesian_recommendations_path.unlink()
    counts = RegistryCounts(
        generated_at=pareto_inputs["generated_at"],
        trial_count=len(registry_trials),
        cohort_count=pareto_inputs["cohort_count"],
        canonical_count=sum(1 for trial in registry_trials if trial.record_quality == "canonical"),
        backfilled_count=sum(1 for trial in registry_trials if trial.record_quality == "backfilled"),
    )
    paths: JsonDict = {
        "trials_jsonl": str(trials_jsonl),
        "pareto_inputs_json": str(pareto_inputs_path),
        "pareto_frontiers_json": str(pareto_frontiers_path),
    }
    latest_registry_payload: JsonDict = {
        "schema_version": REGISTRY_SCHEMA,
        "generated_at": counts.generated_at,
        "optimization_profile": OPTIMIZATION_PROFILE,
        "bayesian_optimization_enabled": bool(enable_bayesian_proposals),
        "trial_count": counts.trial_count,
        "canonical_count": counts.canonical_count,
        "backfilled_count": counts.backfilled_count,
        "cohort_count": counts.cohort_count,
        "paths": paths,
        "cohorts": [
            {
                "cohort_key": cohort["cohort_key"],
                "run_count": cohort["run_count"],
                "comparability": cohort["comparability"],
            }
            for cohort in pareto_inputs["cohorts"]
        ],
    }
    if bayesian_recommendations is not None:
        paths["bayesian_recommendations_json"] = str(bayesian_recommendations_path)
        latest_registry_payload["bayesian_recommendation_cohort_count"] = bayesian_recommendations["cohort_count"]
    automatic_wins_markdown = _render_automatic_wins_markdown(
        counts=counts,
        cohorts=[FrontierCohort.from_payload(cohort) for cohort in pareto_frontiers["cohorts"]],
    )
    automatic_wins_markdown_path = root / AUTOMATIC_WINS_FILENAME
    automatic_wins_markdown_path.write_text(automatic_wins_markdown, encoding="utf-8")
    paths["automatic_wins_markdown"] = str(automatic_wins_markdown_path)
    lineage_rows = [LineageRow.from_trial(trial) for trial in registry_trials]
    lineage_report_path = write_json(
        root / "artifact_lineage_report.json", _lineage_report_payload(lineage_rows), ensure_ascii=False
    )
    paths["artifact_lineage_report_json"] = str(lineage_report_path)
    summary_dashboard_path = root / "summary_dashboard.md"
    summary_dashboard_path.write_text(_render_summary_dashboard(counts, lineage_rows), encoding="utf-8")
    paths["summary_dashboard_markdown"] = str(summary_dashboard_path)
    latest_registry_path = write_json(root / "latest_registry.json", latest_registry_payload, ensure_ascii=False)
    result = {
        "trials_jsonl": trials_jsonl,
        "pareto_inputs_json": pareto_inputs_path,
        "pareto_frontiers_json": pareto_frontiers_path,
        "automatic_wins_markdown": automatic_wins_markdown_path,
        "artifact_lineage_report_json": lineage_report_path,
        "summary_dashboard_markdown": summary_dashboard_path,
        "latest_registry_json": latest_registry_path,
        "latest_registry": latest_registry_payload,
    }
    if bayesian_recommendations is not None:
        result["bayesian_recommendations_json"] = bayesian_recommendations_path
        result["bayesian_recommendations"] = bayesian_recommendations
    return result


def build_run_registry(
    *,
    runs_root: str | Path,
    output_root: str | Path | None = None,
    enable_bayesian_proposals: bool = False,
    proposal_count: int = 3,
    candidate_pool_size: int = 256,
    random_seed: int = 42,
    search_space_payload: Any = None,
) -> JsonDict:
    resolved_runs_root = Path(runs_root)
    resolved_output_root = Path(output_root) if output_root is not None else (resolved_runs_root / "_index")
    trials = collect_trial_records(resolved_runs_root)
    return write_registry(
        trials=trials,
        output_root=resolved_output_root,
        enable_bayesian_proposals=enable_bayesian_proposals,
        proposal_count=proposal_count,
        candidate_pool_size=candidate_pool_size,
        random_seed=random_seed,
        search_space_payload=search_space_payload,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--enable-bayesian-proposals", action="store_true")
    parser.add_argument("--proposal-count", type=int, default=3)
    parser.add_argument("--candidate-pool-size", type=int, default=256)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.set_defaults(enable_bayesian_proposals=True)
    args = parser.parse_args()
    result = build_run_registry(
        runs_root=args.runs_root,
        output_root=args.output_root,
        enable_bayesian_proposals=args.enable_bayesian_proposals,
        proposal_count=args.proposal_count,
        candidate_pool_size=args.candidate_pool_size,
        random_seed=args.random_seed,
    )
    print(json.dumps(result["latest_registry"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
