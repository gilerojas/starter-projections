#!/usr/bin/env python3
"""Generate one prospective starter slate from a frozen E7 package."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.study.starter_projection_package import (
    E7Package,
    load_e7_package,
    resolve_current_e7_package,
)
from scripts import run_starter_projection_experiment as modeling


THRESHOLD_GLOBALS = {
    "regime_ace_min_probability": "REGIME_ACE_MIN_PROBABILITY",
    "regime_ace_max_bust_probability": "REGIME_ACE_MAX_BUST_PROBABILITY",
    "regime_bust_min_probability": "REGIME_BUST_MIN_PROBABILITY",
    "regime_bust_max_ace_probability": "REGIME_BUST_MAX_ACE_PROBABILITY",
    "matchup_upside_min_ace_probability": (
        "MATCHUP_UPSIDE_MIN_ACE_PROBABILITY"
    ),
    "matchup_upside_max_baseline_ace_probability": (
        "MATCHUP_UPSIDE_MAX_BASELINE_ACE_PROBABILITY"
    ),
    "matchup_upside_min_context_lift": (
        "MATCHUP_UPSIDE_MIN_CONTEXT_LIFT"
    ),
    "matchup_upside_max_bust_probability": (
        "MATCHUP_UPSIDE_MAX_BUST_PROBABILITY"
    ),
    "fade_max_ace_probability": "FADE_MAX_ACE_PROBABILITY",
    "fade_min_bust_probability": "FADE_MIN_BUST_PROBABILITY",
    "fade_context_min_bust_probability": (
        "FADE_CONTEXT_MIN_BUST_PROBABILITY"
    ),
    "fade_min_context_bust_lift": "FADE_MIN_CONTEXT_BUST_LIFT",
}


def apply_package_thresholds(package: E7Package) -> None:
    """Use the editorial policy frozen with the model, not today's code."""
    thresholds = package.manifest["thresholds"]
    for manifest_key, global_name in THRESHOLD_GLOBALS.items():
        if manifest_key not in thresholds:
            raise ValueError(
                f"Package is missing threshold {manifest_key!r}."
            )
        setattr(modeling, global_name, float(thresholds[manifest_key]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-date", required=True)
    parser.add_argument(
        "--package-root",
        default=os.environ.get(
            "MLB_MODEL_PACKAGE_ROOT",
            str(ROOT / "research/study/models/starter_projection"),
        ),
    )
    parser.add_argument(
        "--package-version",
        help="Version directory to use. Omit to resolve current.json.",
    )
    parser.add_argument(
        "--features",
        default=str(ROOT / "research/study/models/starter_projection/features/starter_features.parquet"),
    )
    parser.add_argument(
        "--output-root",
        default=str(ROOT / "research/study/models/starter_projection/slates"),
    )
    parser.add_argument("--run-id")
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="Faster, but inappropriate for the first run of a package.",
    )
    return parser.parse_args()


def load_package(args: argparse.Namespace) -> E7Package:
    root = Path(args.package_root).expanduser()
    if args.package_version:
        return load_e7_package(
            root / args.package_version,
            verify_checksums=not args.skip_checksums,
        )
    return resolve_current_e7_package(root)


def ensure_features(
    frame: pd.DataFrame,
    required: list[str],
) -> pd.DataFrame:
    out = frame.copy()
    for column in required:
        if column not in out.columns:
            out[column] = np.nan
    return out


def projection_columns(frame: pd.DataFrame) -> list[str]:
    fixed = [
        "model_package_version",
        "feature_data_through",
        "prediction_run_id",
        "generated_at",
        "game_date",
        "game_pk",
        "pitcher",
        "pitcher_name",
        "pitcher_team",
        "opponent",
        "team_name",
        "opponent_name",
        "venue_name",
        "projected_malli_score",
        "upside_malli_score",
        "calibrated_upside_malli_score",
        "regime_expected_malli_score",
        "projected_dominance_score",
        "projected_run_prevention_score",
        "projected_workload",
        "projected_whip",
        "opponent_whiff_boost",
        "opponent_damage_risk",
        "pitcher_recent_form",
        "pitcher_damage_risk",
        "workload_risk",
        "upside_trust",
        "good_upside_shot",
        "reckless_upside_shot",
    ]
    component_cols = [
        column
        for column in frame.columns
        if column.startswith("pred_")
        or column.startswith("upside_pred_")
        or column.startswith("calibrated_upside_pred_")
        or column.startswith("regime_expected_pred_")
    ]
    explanation_cols = [
        column
        for column in frame.columns
        if column.startswith("regime_")
        or column.startswith("conviction_")
        or column.startswith("pitcher_baseline_")
        or column.startswith("opponent_context_")
        or column.startswith("season_form_")
        or column.startswith("matchup_")
        or column.startswith("park_")
        or column.startswith("recent_form_")
        or column.startswith("context_")
        or column.startswith("editorial_")
    ]
    ordered = [*fixed, *component_cols, *explanation_cols]
    return list(dict.fromkeys(column for column in ordered if column in frame))


def write_slate(
    slate: pd.DataFrame,
    output_root: Path,
    project_date: str,
    run_id: str,
) -> tuple[Path, Path]:
    # Shadow scorer intentionally discovers one immutable run directory deep.
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    output_root.mkdir(parents=True, exist_ok=True)
    filename = f"script_future_projected_malliscore_{project_date}.csv"
    run_path = run_dir / filename
    latest_path = output_root / filename
    slate.to_csv(run_path, index=False)
    temporary = latest_path.with_suffix(".tmp")
    slate.to_csv(temporary, index=False)
    os.replace(temporary, latest_path)
    return latest_path, run_path


def main() -> int:
    args = parse_args()
    package = load_package(args)
    apply_package_thresholds(package)
    run_id = args.run_id or (
        datetime.now().strftime("%Y%m%d_%H%M%S")
        + f"_daily-{package.version}"
    )

    history = pd.read_parquet(Path(args.features).expanduser())
    history["game_date"] = pd.to_datetime(history["game_date"]).dt.date
    feature_data_through = str(
        pd.to_datetime(history["game_date"]).max().date()
    )
    feature_cutoff = pd.to_datetime(feature_data_through).date()
    package_cutoff = pd.to_datetime(
        package.manifest["train_cutoff_date"]
    ).date()
    project_date = pd.to_datetime(args.project_date).date()
    if feature_cutoff < package_cutoff:
        raise ValueError(
            "Feature snapshot predates the package training cutoff: "
            f"{feature_cutoff} < {package_cutoff}"
        )
    if feature_cutoff >= project_date:
        raise ValueError(
            "Feature snapshot must end before the projected slate: "
            f"{feature_cutoff} >= {project_date}"
        )

    probables = modeling.fetch_probable_starters(args.project_date)
    future = modeling.build_future_feature_rows(
        history,
        probables,
        args.project_date,
    )
    if future.empty:
        raise ValueError(
            f"No probable starters with usable history for {args.project_date}."
        )
    future = modeling.add_future_pitcher_tail_history(future, history)
    future = modeling.add_compact_feature_composites(future)

    contract = package.manifest["feature_contract"]
    feature_cols = list(contract["feature_cols"])
    future = ensure_features(future, feature_cols)

    component_models = {
        target: package.load_component(target)
        for target in package.manifest["models"]["components"]
    }
    projected = modeling.predict_components(
        future,
        feature_cols,
        component_models,
        calibration_reference=package.manifest["reference_stats"],
    )
    del component_models
    gc.collect()

    full_model, full_calibrator = package.load_probability_view("full")
    full_bundle = modeling.RegimeProbabilityBundle(
        model=full_model,
        calibrator=full_calibrator,
    )
    projected = modeling.apply_calibrated_regime_classifier(
        full_bundle,
        projected,
        feature_cols,
    )

    scenario_cols = list(contract["scenario_feature_cols"])
    projected = ensure_features(projected, scenario_cols)
    scenario_models = {
        target: package.load_scenario_component(target)
        for target in package.manifest["models"]["scenario_components"]
    }
    projected = modeling.add_regime_component_scenarios(
        projected,
        scenario_models,
        scenario_cols,
    )
    projected = modeling.add_regime_expected_projection(projected)
    del scenario_models
    gc.collect()

    baseline_model, baseline_calibrator = package.load_probability_view(
        "pitcher_only"
    )
    opponent_model, opponent_calibrator = package.load_probability_view(
        "opponent_context"
    )
    baseline_cols = list(contract["probability_views"]["pitcher_only"])
    opponent_cols = list(contract["probability_views"]["opponent_context"])
    projected = ensure_features(projected, baseline_cols + opponent_cols)
    projected = modeling.add_editorial_counterfactuals(
        projected,
        full_bundle,
        feature_cols,
        modeling.RegimeProbabilityBundle(
            model=baseline_model,
            calibrator=baseline_calibrator,
        ),
        baseline_cols,
        modeling.RegimeProbabilityBundle(
            model=opponent_model,
            calibrator=opponent_calibrator,
        ),
        opponent_cols,
    )

    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    projected["model_package_version"] = package.version
    projected["feature_data_through"] = feature_data_through
    projected["prediction_run_id"] = run_id
    projected["generated_at"] = generated_at
    projected = projected.rename(
        columns={
            "component_projected_malli_score": "projected_malli_score",
            "upside_projected_malli_score": "upside_malli_score",
            "calibrated_upside_projected_malli_score": (
                "calibrated_upside_malli_score"
            ),
        }
    )
    slate = projected[projection_columns(projected)].copy()
    slate = slate.sort_values(
        ["regime_expected_malli_score", "regime_p_ace"],
        ascending=False,
    ).reset_index(drop=True)
    latest_path, run_path = write_slate(
        slate,
        Path(args.output_root).expanduser(),
        args.project_date,
        run_id,
    )

    print("E7 DAILY PACKAGE INFERENCE")
    print("=" * 80)
    print(f"Package: {package.version}")
    print(f"Feature data through: {feature_data_through}")
    print(f"Projection date: {args.project_date}")
    print(f"Starters: {len(slate)}")
    print(f"Latest: {latest_path}")
    print(f"Run copy: {run_path}")
    display_cols = [
        "pitcher_name",
        "opponent",
        "regime_expected_malli_score",
        "regime_p_ace",
        "editorial_call",
        "editorial_primary_driver",
    ]
    print(slate[[c for c in display_cols if c in slate]].head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
