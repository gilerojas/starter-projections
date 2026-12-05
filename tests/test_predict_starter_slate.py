from pathlib import Path

import pandas as pd

from research.study.starter_projection_package import E7Package
from scripts import run_starter_projection_experiment as modeling
from scripts.predict_starter_slate import (
    apply_package_thresholds,
    ensure_features,
)


def test_ensure_features_adds_only_missing_columns() -> None:
    frame = pd.DataFrame({"present": [1.0]})

    result = ensure_features(frame, ["present", "missing"])

    assert result["present"].tolist() == [1.0]
    assert result["missing"].isna().all()


def test_apply_package_thresholds_uses_frozen_manifest(
    tmp_path: Path,
) -> None:
    original = modeling.REGIME_ACE_MIN_PROBABILITY
    package = E7Package(
        root=tmp_path,
        manifest={
            "thresholds": {
                key: 0.123
                for key in (
                    "regime_ace_min_probability",
                    "regime_ace_max_bust_probability",
                    "regime_bust_min_probability",
                    "regime_bust_max_ace_probability",
                    "matchup_upside_min_ace_probability",
                    "matchup_upside_max_baseline_ace_probability",
                    "matchup_upside_min_context_lift",
                    "matchup_upside_max_bust_probability",
                    "fade_max_ace_probability",
                    "fade_min_bust_probability",
                    "fade_context_min_bust_probability",
                    "fade_min_context_bust_lift",
                )
            }
        },
    )
    try:
        apply_package_thresholds(package)
        assert modeling.REGIME_ACE_MIN_PROBABILITY == 0.123
    finally:
        modeling.REGIME_ACE_MIN_PROBABILITY = original
