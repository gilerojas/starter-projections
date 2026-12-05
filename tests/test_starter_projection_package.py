from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.study.starter_projection_package import (
    activate_e7_package,
    load_e7_package,
    numeric_reference_stats,
    resolve_current_e7_package,
    save_e7_package,
)
from scripts.run_starter_projection_experiment import _reference_z


class FakeModel:
    def __init__(self, name: str, features: list[str]) -> None:
        self.name = name
        self._malli_feature_cols = features

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame[self._malli_feature_cols].sum(axis=1).to_numpy()


def save_fake_package(root: Path, version: str = "e7_package_2026-08-01"):
    component = {"outs": FakeModel("outs", ["a", "b"])}
    scenario = {
        "outs": FakeModel("scenario_outs", ["a", "b", "scenario_regime"])
    }
    return save_e7_package(
        packages_root=root,
        package_version=version,
        source_run_id="test-run",
        description="test package",
        train_cutoff_date="2026-07-31",
        training_rows=100,
        training_seasons=[2024, 2025, 2026],
        cache_version="test-cache",
        feature_cols=["a", "b"],
        categorical_cols=[],
        component_models=component,
        scenario_models=scenario,
        scenario_feature_cols=["a", "b", "scenario_regime"],
        full_probability_model=FakeModel("full", ["a", "b"]),
        full_probability_calibrator={"name": "full-calibrator"},
        baseline_probability_model=FakeModel("pitcher", ["a"]),
        baseline_probability_calibrator={"name": "pitcher-calibrator"},
        baseline_feature_cols=["a"],
        opponent_probability_model=FakeModel("opponent", ["a", "b"]),
        opponent_probability_calibrator={"name": "opponent-calibrator"},
        opponent_feature_cols=["a", "b"],
        reference_stats={"a": {"mean": 1.0, "std": 2.0}},
        thresholds={"ace_min_probability": 0.32},
        ace_cutoff=59.0,
        code_revision="test",
    )


def test_package_round_trip_is_lazy_and_versioned(tmp_path: Path) -> None:
    package = save_fake_package(tmp_path)

    assert package.version == "e7_package_2026-08-01"
    assert package.load_component("outs").name == "outs"
    assert package.load_scenario_component("outs").name == "scenario_outs"
    full_model, full_calibrator = package.load_probability_view("full")
    assert full_model.name == "full"
    assert full_calibrator["name"] == "full-calibrator"

    manifest = json.loads((package.root / "manifest.json").read_text())
    assert manifest["train_cutoff_date"] == "2026-07-31"
    assert manifest["feature_contract"]["feature_cols"] == ["a", "b"]
    assert manifest["checksums"]


def test_loaded_component_reproduces_original_prediction(tmp_path: Path) -> None:
    original = FakeModel("outs", ["a", "b"])
    expected = original.predict(pd.DataFrame({"a": [1.0], "b": [2.0]}))
    package = save_fake_package(tmp_path)

    loaded = package.load_component("outs")
    actual = loaded.predict(pd.DataFrame({"a": [1.0], "b": [2.0]}))

    np.testing.assert_array_equal(actual, expected)


def test_package_is_immutable_and_checksum_validated(tmp_path: Path) -> None:
    package = save_fake_package(tmp_path)

    with pytest.raises(FileExistsError):
        save_fake_package(tmp_path)

    model_path = package.root / package.manifest["models"]["components"]["outs"]
    model_path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_e7_package(package.root)


def test_activation_pointer_is_atomic_and_resolvable(tmp_path: Path) -> None:
    package = save_fake_package(tmp_path)

    pointer = activate_e7_package(tmp_path, package.version)
    current = resolve_current_e7_package(tmp_path)

    assert pointer.name == "current.json"
    assert current.version == package.version


def test_numeric_reference_stats_store_only_moments() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "text": ["x", "y", "z"]})
    stats = numeric_reference_stats(frame, ["a", "missing"])

    assert stats["a"]["mean"] == 2.0
    assert stats["a"]["std"] == 1.0
    assert stats["missing"] == {"mean": None, "std": None}


def test_saved_reference_stats_reproduce_training_z_scores() -> None:
    reference = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    frame = pd.DataFrame({"a": [1.5, 2.5]})
    stats = numeric_reference_stats(reference, ["a"])

    expected = _reference_z(reference, frame, "a")
    actual = _reference_z(stats, frame, "a")

    np.testing.assert_allclose(actual, expected)
