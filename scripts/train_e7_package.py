#!/usr/bin/env python3
"""Train one final, versioned E7 package from completed outings.

This is the monthly training path. It deliberately does not run the historical
rolling-origin backtest and does not generate a slate. Daily inference loads
the package produced here.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.study.starter_projection_package import (
    activate_e7_package,
    numeric_reference_stats,
    save_e7_package,
)
from research.study.starter_projection_registry import ACE_CUTOFF
from scripts.run_starter_projection_experiment import (
    FADE_CONTEXT_MIN_BUST_PROBABILITY,
    FADE_MAX_ACE_PROBABILITY,
    FADE_MIN_BUST_PROBABILITY,
    FADE_MIN_CONTEXT_BUST_LIFT,
    MATCHUP_UPSIDE_MAX_BASELINE_ACE_PROBABILITY,
    MATCHUP_UPSIDE_MAX_BUST_PROBABILITY,
    MATCHUP_UPSIDE_MIN_ACE_PROBABILITY,
    MATCHUP_UPSIDE_MIN_CONTEXT_LIFT,
    OUTING_BUST_CUTOFF,
    REGIME_ACE_MAX_BUST_PROBABILITY,
    REGIME_ACE_MIN_PROBABILITY,
    REGIME_BUST_MAX_ACE_PROBABILITY,
    REGIME_BUST_MIN_PROBABILITY,
    UPSIDE_REFERENCE_COLUMNS,
    aggregate_starter_outings,
    build_features,
    editorial_feature_sets,
    load_box_context,
    load_pitch_rows,
    malli_score_from_actual,
    outing_regime,
    selected_features,
    train_calibrated_regime_classifier,
    train_component_models,
    train_regime_component_models,
)


def validate_warehouse_seasons(
    warehouse: Path,
    seasons: list[int],
) -> None:
    """Refuse to train a package that silently omits requested history."""
    missing: list[str] = []
    for season in seasons:
        season_root = warehouse / str(season) / "regular_season"
        pitch_dir = season_root / "pitches_enriched"
        raw_dir = season_root / "raw"
        if not pitch_dir.is_dir() or not next(pitch_dir.glob("*.parquet"), None):
            missing.append(f"{season}: pitches_enriched")
        if not raw_dir.is_dir() or not next(
            raw_dir.glob("game_*_feed_live.json*"),
            None,
        ):
            missing.append(f"{season}: raw feed_live")
    if missing:
        details = ", ".join(missing)
        raise FileNotFoundError(
            "Requested training seasons are incomplete. "
            f"Missing {details}. No package was trained."
        )


def validate_feature_seasons(
    features: pd.DataFrame,
    seasons: list[int],
) -> None:
    observed = set(
        pd.to_numeric(features.get("season"), errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    missing = sorted(set(seasons) - observed)
    if missing:
        raise ValueError(
            "Feature data omitted requested seasons "
            f"{missing}; observed {sorted(observed)}. No package was trained."
        )


def load_historical_seed(
    pitch_path: Path,
    box_path: Path,
    expected_seasons: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the small immutable history seed used by VPS monthly training."""
    if not pitch_path.is_file():
        raise FileNotFoundError(f"Missing historical pitch seed: {pitch_path}")
    if not box_path.is_file():
        raise FileNotFoundError(f"Missing historical box seed: {box_path}")

    pitches = pd.read_parquet(pitch_path)
    boxes = pd.read_parquet(box_path)
    pitches["game_date"] = pd.to_datetime(pitches["game_date"]).dt.date
    validate_feature_seasons(pitches, expected_seasons)
    observed = sorted(
        pd.to_numeric(pitches["season"], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    unexpected = sorted(set(observed) - set(expected_seasons))
    if unexpected:
        raise ValueError(
            f"Historical seed contains unexpected seasons {unexpected}."
        )
    return pitches, boxes


def thresholds() -> dict[str, float]:
    return {
        "regime_ace_min_probability": REGIME_ACE_MIN_PROBABILITY,
        "regime_ace_max_bust_probability": (
            REGIME_ACE_MAX_BUST_PROBABILITY
        ),
        "regime_bust_min_probability": REGIME_BUST_MIN_PROBABILITY,
        "regime_bust_max_ace_probability": (
            REGIME_BUST_MAX_ACE_PROBABILITY
        ),
        "matchup_upside_min_ace_probability": (
            MATCHUP_UPSIDE_MIN_ACE_PROBABILITY
        ),
        "matchup_upside_max_baseline_ace_probability": (
            MATCHUP_UPSIDE_MAX_BASELINE_ACE_PROBABILITY
        ),
        "matchup_upside_min_context_lift": (
            MATCHUP_UPSIDE_MIN_CONTEXT_LIFT
        ),
        "matchup_upside_max_bust_probability": (
            MATCHUP_UPSIDE_MAX_BUST_PROBABILITY
        ),
        "fade_max_ace_probability": FADE_MAX_ACE_PROBABILITY,
        "fade_min_bust_probability": FADE_MIN_BUST_PROBABILITY,
        "fade_context_min_bust_probability": (
            FADE_CONTEXT_MIN_BUST_PROBABILITY
        ),
        "fade_min_context_bust_lift": FADE_MIN_CONTEXT_BUST_LIFT,
        "outing_bust_cutoff": OUTING_BUST_CUTOFF,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--warehouse",
        default=os.environ.get(
            "MLB_WAREHOUSE_DIR",
            str(ROOT / "data" / "warehouse" / "mlb"),
        ),
    )
    parser.add_argument("--seasons", default="2024,2025,2026")
    parser.add_argument("--test-season", type=int, default=2026)
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT / "research" / "study" / ".cache"),
    )
    parser.add_argument(
        "--cache-version",
        default="v5_2024_2025_2026",
    )
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument(
        "--historical-pitch-cache",
        help=(
            "Compact immutable pitch-row seed for seasons before the test "
            "season. This avoids copying historical warehouse trees to VPS."
        ),
    )
    parser.add_argument(
        "--historical-box-cache",
        help="Box/context companion to --historical-pitch-cache.",
    )
    parser.add_argument("--selected-features", type=int, default=120)
    parser.add_argument("--estimators", type=int, default=500)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Maximum concurrent sklearn workers.",
    )
    parser.add_argument(
        "--package-root",
        default=os.environ.get(
            "MLB_MODEL_PACKAGE_ROOT",
            str(
                ROOT
                / "research"
                / "study"
                / "models"
                / "starter_projection"
            ),
        ),
    )
    parser.add_argument("--package-version")
    parser.add_argument(
        "--description",
        default="monthly E7 incumbent package",
    )
    parser.add_argument("--source-run-id")
    parser.add_argument("--activate", action="store_true")
    parser.add_argument(
        "--snapshot-dir",
        help=(
            "Optional directory for compact outing/features snapshots used "
            "by later daily inference."
        ),
    )
    parser.add_argument(
        "--snapshot-only",
        action="store_true",
        help=(
            "Refresh compact feature snapshots and stop before model fitting. "
            "Used by the low-cost daily inference job."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    warehouse = Path(args.warehouse).expanduser()
    cache_dir = Path(args.cache_dir).expanduser()
    seasons = [
        int(value.strip())
        for value in args.seasons.split(",")
        if value.strip()
    ]
    base_train_seasons = [
        season for season in seasons if season < args.test_season
    ]

    print(
        "E7 DAILY FEATURE SNAPSHOT"
        if args.snapshot_only
        else "E7 MONTHLY PACKAGE TRAINING"
    )
    print("=" * 80)
    print(f"Warehouse: {warehouse}")
    print(f"Seasons: {seasons}")
    print(f"Workers: {args.jobs}")
    print(f"Package root: {args.package_root}")

    historical_paths = (
        args.historical_pitch_cache,
        args.historical_box_cache,
    )
    if any(historical_paths) and not all(historical_paths):
        raise ValueError(
            "Historical pitch and box caches must be supplied together."
        )

    if all(historical_paths):
        historical_seasons = [
            season for season in seasons if season < args.test_season
        ]
        live_seasons = [
            season for season in seasons if season >= args.test_season
        ]
        historical_pitches, historical_box = load_historical_seed(
            Path(args.historical_pitch_cache).expanduser(),
            Path(args.historical_box_cache).expanduser(),
            historical_seasons,
        )
        validate_warehouse_seasons(warehouse, live_seasons)
        live_cache_version = f"{args.cache_version}_live"
        live_pitches = load_pitch_rows(
            warehouse,
            live_seasons,
            cache_dir,
            live_cache_version,
            None,
            force_rebuild_cache=args.force_rebuild_cache,
        )
        live_box = load_box_context(
            warehouse,
            live_seasons,
            cache_dir,
            live_cache_version,
            force_rebuild_cache=args.force_rebuild_cache,
        )
        pitches = pd.concat(
            [historical_pitches, live_pitches],
            ignore_index=True,
        )
        box = (
            pd.concat([historical_box, live_box], ignore_index=True)
            .drop_duplicates(["game_pk", "pitcher"], keep="last")
            .reset_index(drop=True)
        )
        print(
            "Combined immutable history seed with live warehouse seasons: "
            f"{historical_seasons} + {live_seasons}"
        )
    else:
        validate_warehouse_seasons(warehouse, seasons)
        pitches = load_pitch_rows(
            warehouse,
            seasons,
            cache_dir,
            args.cache_version,
            None,
            force_rebuild_cache=args.force_rebuild_cache,
        )
        box = load_box_context(
            warehouse,
            seasons,
            cache_dir,
            args.cache_version,
            force_rebuild_cache=args.force_rebuild_cache,
        )
    outings = aggregate_starter_outings(pitches, box)
    del pitches, box
    gc.collect()

    features = build_features(outings)
    features = features.dropna(
        subset=[
            "outs",
            "pitches",
            "hits",
            "walks",
            "home_runs",
            "swstr_pct",
            "called_strike_pct",
            "chase_pct",
            "xwoba_allowed",
        ]
    ).copy()
    validate_feature_seasons(features, seasons)
    features["actual_malli_score"] = features.apply(
        malli_score_from_actual,
        axis=1,
    )
    features["actual_regime"] = features["actual_malli_score"].map(
        outing_regime
    )
    train_cutoff = str(pd.to_datetime(features["game_date"]).max().date())

    if args.snapshot_dir:
        snapshot_dir = Path(args.snapshot_dir).expanduser()
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        outings.to_parquet(
            snapshot_dir / "starter_outings.parquet",
            index=False,
        )
        features.to_parquet(
            snapshot_dir / "starter_features.parquet",
            index=False,
        )
        print(f"Saved feature snapshots: {snapshot_dir}")
    elif args.snapshot_only:
        raise ValueError("--snapshot-only requires --snapshot-dir.")
    if args.snapshot_only:
        elapsed = time.monotonic() - started
        print(f"Snapshot data through: {train_cutoff}")
        print(f"Elapsed: {elapsed / 60:.1f} minutes")
        return 0

    base_train = features[
        features["season"].isin(base_train_seasons)
    ].copy()
    feature_cols, categorical_cols = selected_features(
        base_train,
        args.selected_features,
        editorial_layer=True,
    )
    package_version = args.package_version or (
        f"e7_package_{train_cutoff}"
    )
    source_run_id = args.source_run_id or (
        f"monthly_train_{train_cutoff}"
    )
    del outings, base_train
    gc.collect()

    baseline_features, opponent_features = editorial_feature_sets(
        feature_cols
    )
    baseline_categorical = [
        column
        for column in categorical_cols
        if column in baseline_features
    ]
    opponent_categorical = [
        column
        for column in categorical_cols
        if column in opponent_features
    ]

    with joblib.parallel_backend(
        "threading",
        n_jobs=max(1, args.jobs),
    ):
        print("Training component models...", flush=True)
        component_models = train_component_models(
            features,
            feature_cols,
            categorical_cols,
            args.estimators,
        )
        print("Training full regime probability model...", flush=True)
        full_bundle, _ = train_calibrated_regime_classifier(
            features,
            feature_cols,
            categorical_cols,
            args.estimators,
        )
        print("Training scenario component models...", flush=True)
        scenario_models, scenario_features, _ = (
            train_regime_component_models(
                features,
                feature_cols,
                categorical_cols,
                args.estimators,
            )
        )
        print("Training pitcher-only probability model...", flush=True)
        baseline_bundle, _ = train_calibrated_regime_classifier(
            features,
            baseline_features,
            baseline_categorical,
            args.estimators,
        )
        print("Training opponent-context probability model...", flush=True)
        opponent_bundle, _ = train_calibrated_regime_classifier(
            features,
            opponent_features,
            opponent_categorical,
            args.estimators,
        )

    package = save_e7_package(
        packages_root=Path(args.package_root),
        package_version=package_version,
        source_run_id=source_run_id,
        description=args.description,
        train_cutoff_date=train_cutoff,
        training_rows=len(features),
        training_seasons=sorted(
            pd.to_numeric(features["season"], errors="coerce")
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        ),
        cache_version=args.cache_version,
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        component_models=component_models,
        scenario_models=scenario_models,
        scenario_feature_cols=scenario_features,
        full_probability_model=full_bundle.model,
        full_probability_calibrator=full_bundle.calibrator,
        baseline_probability_model=baseline_bundle.model,
        baseline_probability_calibrator=baseline_bundle.calibrator,
        baseline_feature_cols=baseline_features,
        opponent_probability_model=opponent_bundle.model,
        opponent_probability_calibrator=opponent_bundle.calibrator,
        opponent_feature_cols=opponent_features,
        reference_stats=numeric_reference_stats(
            features,
            UPSIDE_REFERENCE_COLUMNS,
        ),
        thresholds=thresholds(),
        ace_cutoff=ACE_CUTOFF,
    )
    if args.activate:
        activate_e7_package(Path(args.package_root), package.version)

    elapsed = time.monotonic() - started
    print(f"Package: {package.root}")
    print(f"Activated: {args.activate}")
    print(f"Elapsed: {elapsed / 60:.1f} minutes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
