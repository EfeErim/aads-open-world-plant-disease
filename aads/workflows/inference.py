"""Canonical inference workflow."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from aads.pipeline.router_adapter_runtime import RouterAdapterRuntime
from aads.shared.contracts import InferenceResult


class InferenceWorkflow:
    """Stable app-facing entrypoint for router-driven inference."""

    def __init__(
        self,
        *,
        config: dict[str, Any] | None = None,
        environment: str | None = None,
        device: str = "cuda",
        adapter_root: str | Path | None = None,
        status_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.runtime = RouterAdapterRuntime(
            config=config,
            environment=environment,
            device=device,
            adapter_root=adapter_root,
            status_callback=status_callback,
        )

    def predict_result(
        self,
        image: Any,
        *,
        crop_hint: str | None = None,
        part_hint: str | None = None,
        return_ood: bool = True,
        trust_crop_hint: bool = False,
    ) -> InferenceResult:
        return self.runtime.predict_result(
            image,
            crop_hint=crop_hint,
            part_hint=part_hint,
            return_ood=return_ood,
            trust_crop_hint=trust_crop_hint,
        )

    def predict(
        self,
        image: Any,
        *,
        crop_hint: str | None = None,
        part_hint: str | None = None,
        return_ood: bool = True,
        trust_crop_hint: bool = False,
    ) -> dict[str, Any]:
        return self.predict_result(
            image,
            crop_hint=crop_hint,
            part_hint=part_hint,
            return_ood=return_ood,
            trust_crop_hint=trust_crop_hint,
        ).to_dict(include_ood=return_ood)
