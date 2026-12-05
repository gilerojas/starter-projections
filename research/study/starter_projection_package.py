"""Versioned, immutable E7 model-package storage.

The package is deliberately lazy: loading its manifest does not load every
forest into memory. Daily inference can load one component or probability view
at a time and release it before moving to the next group.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn


PACKAGE_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
CURRENT_POINTER_FILENAME = "current.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_ready(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def numeric_reference_stats(
    frame: pd.DataFrame,
    columns: list[str],
) -> dict[str, dict[str, float | None]]:
    """Persist only the moments used by inference-time z-score features."""
    stats: dict[str, dict[str, float | None]] = {}
    for column in columns:
        if column not in frame.columns:
            stats[column] = {"mean": None, "std": None}
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        mean = float(values.mean()) if values.notna().any() else None
        std = float(values.std()) if values.notna().sum() > 1 else None
        stats[column] = {
            "mean": mean if mean is not None and np.isfinite(mean) else None,
            "std": std if std is not None and np.isfinite(std) else None,
        }
    return stats


@dataclass(frozen=True)
class E7Package:
    root: Path
    manifest: dict[str, Any]

    @property
    def version(self) -> str:
        return str(self.manifest["package_version"])

    def _load(self, relative_path: str) -> Any:
        return joblib.load(self.root / relative_path)

    def load_component(self, target: str) -> Any:
        return self._load(self.manifest["models"]["components"][target])

    def load_scenario_component(self, target: str) -> Any:
        return self._load(
            self.manifest["models"]["scenario_components"][target]
        )

    def load_probability_view(self, view: str) -> tuple[Any, Any]:
        files = self.manifest["models"]["probability_views"][view]
        return self._load(files["model"]), self._load(files["calibrator"])


def load_e7_package(
    package_dir: Path,
    *,
    verify_checksums: bool = True,
) -> E7Package:
    package_dir = package_dir.expanduser().resolve()
    manifest_path = package_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing E7 package manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != PACKAGE_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported E7 package schema: "
            f"{manifest.get('schema_version')}"
        )
    if package_dir.name != manifest.get("package_version"):
        raise ValueError("Package directory and manifest version disagree.")

    for relative_path, expected in manifest.get("checksums", {}).items():
        model_path = package_dir / relative_path
        if not model_path.exists():
            raise FileNotFoundError(f"Missing E7 package model: {model_path}")
        if verify_checksums and _sha256(model_path) != expected:
            raise ValueError(f"Checksum mismatch: {model_path}")
    return E7Package(root=package_dir, manifest=manifest)


def activate_e7_package(packages_root: Path, package_version: str) -> Path:
    """Atomically update a small pointer after package verification."""
    package = load_e7_package(packages_root / package_version)
    pointer = packages_root / CURRENT_POINTER_FILENAME
    temporary = pointer.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {
                "package_version": package.version,
                "activated_at_utc": _utc_now(),
            },
            indent=2,
        )
        + "\n"
    )
    os.replace(temporary, pointer)
    return pointer


def resolve_current_e7_package(packages_root: Path) -> E7Package:
    pointer = packages_root / CURRENT_POINTER_FILENAME
    if not pointer.exists():
        raise FileNotFoundError(f"No active E7 package pointer: {pointer}")
    payload = json.loads(pointer.read_text())
    return load_e7_package(packages_root / payload["package_version"])


def save_e7_package(
    *,
    packages_root: Path,
    package_version: str,
    source_run_id: str,
    description: str,
    train_cutoff_date: str,
    training_rows: int,
    training_seasons: list[int],
    cache_version: str,
    feature_cols: list[str],
    categorical_cols: list[str],
    component_models: Mapping[str, Any],
    scenario_models: Mapping[str, Any],
    scenario_feature_cols: list[str],
    full_probability_model: Any,
    full_probability_calibrator: Any,
    baseline_probability_model: Any,
    baseline_probability_calibrator: Any,
    baseline_feature_cols: list[str],
    opponent_probability_model: Any,
    opponent_probability_calibrator: Any,
    opponent_feature_cols: list[str],
    reference_stats: Mapping[str, Mapping[str, float | None]],
    thresholds: Mapping[str, float],
    ace_cutoff: float,
    code_revision: str | None = None,
) -> E7Package:
    """Write an immutable package, then verify it before making it visible."""
    packages_root = packages_root.expanduser().resolve()
    packages_root.mkdir(parents=True, exist_ok=True)
    final_dir = packages_root / package_version
    if final_dir.exists():
        raise FileExistsError(f"E7 package already exists: {final_dir}")

    temporary = packages_root / f".tmp-{package_version}-{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    try:
        component_files: dict[str, str] = {}
        scenario_files: dict[str, str] = {}
        probability_files: dict[str, dict[str, str]] = {}

        component_dir = temporary / "components"
        scenario_dir = temporary / "scenario_components"
        probability_dir = temporary / "probability_views"
        component_dir.mkdir()
        scenario_dir.mkdir()
        probability_dir.mkdir()

        for target, model in component_models.items():
            relative = f"components/{target}.joblib"
            joblib.dump(model, temporary / relative)
            component_files[target] = relative
        for target, model in scenario_models.items():
            relative = f"scenario_components/{target}.joblib"
            joblib.dump(model, temporary / relative)
            scenario_files[target] = relative
        for view, model, calibrator in (
            (
                "full",
                full_probability_model,
                full_probability_calibrator,
            ),
            (
                "pitcher_only",
                baseline_probability_model,
                baseline_probability_calibrator,
            ),
            (
                "opponent_context",
                opponent_probability_model,
                opponent_probability_calibrator,
            ),
        ):
            view_dir = probability_dir / view
            view_dir.mkdir()
            model_relative = f"probability_views/{view}/model.joblib"
            calibrator_relative = (
                f"probability_views/{view}/calibrator.joblib"
            )
            joblib.dump(model, temporary / model_relative)
            joblib.dump(calibrator, temporary / calibrator_relative)
            probability_files[view] = {
                "model": model_relative,
                "calibrator": calibrator_relative,
            }

        artifact_files = sorted(
            path
            for path in temporary.rglob("*")
            if path.is_file() and path.name != MANIFEST_FILENAME
        )
        checksums = {
            str(path.relative_to(temporary)): _sha256(path)
            for path in artifact_files
        }
        manifest = {
            "schema_version": PACKAGE_SCHEMA_VERSION,
            "package_version": package_version,
            "created_at_utc": _utc_now(),
            "source_run_id": source_run_id,
            "description": description,
            "train_cutoff_date": train_cutoff_date,
            "training_rows": int(training_rows),
            "training_seasons": list(training_seasons),
            "cache_version": cache_version,
            "ace_cutoff": float(ace_cutoff),
            "thresholds": dict(thresholds),
            "feature_contract": {
                "feature_cols": list(feature_cols),
                "categorical_cols": list(categorical_cols),
                "component_feature_cols": {
                    target: list(
                        getattr(model, "_malli_feature_cols", feature_cols)
                    )
                    for target, model in component_models.items()
                },
                "scenario_feature_cols": list(scenario_feature_cols),
                "scenario_component_feature_cols": {
                    target: list(
                        getattr(
                            model,
                            "_malli_feature_cols",
                            scenario_feature_cols,
                        )
                    )
                    for target, model in scenario_models.items()
                },
                "probability_views": {
                    "full": list(feature_cols),
                    "pitcher_only": list(baseline_feature_cols),
                    "opponent_context": list(opponent_feature_cols),
                },
            },
            "reference_stats": dict(reference_stats),
            "models": {
                "components": component_files,
                "scenario_components": scenario_files,
                "probability_views": probability_files,
            },
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
            "code_revision": code_revision,
            "checksums": checksums,
        }
        (temporary / MANIFEST_FILENAME).write_text(
            json.dumps(_json_ready(manifest), indent=2) + "\n"
        )
        os.replace(temporary, final_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return load_e7_package(final_dir)
