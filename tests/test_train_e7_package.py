from pathlib import Path

import pandas as pd
import pytest

from scripts.train_e7_package import (
    load_historical_seed,
    validate_feature_seasons,
    validate_warehouse_seasons,
)


def test_validate_warehouse_seasons_rejects_missing_history(
    tmp_path: Path,
) -> None:
    season_root = tmp_path / "2026" / "regular_season"
    pitch_dir = season_root / "pitches_enriched"
    raw_dir = season_root / "raw"
    pitch_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    (pitch_dir / "game.parquet").touch()
    (raw_dir / "game_1_feed_live.json").touch()

    with pytest.raises(FileNotFoundError, match="2025: pitches_enriched"):
        validate_warehouse_seasons(tmp_path, [2025, 2026])


def test_validate_feature_seasons_rejects_omitted_season() -> None:
    features = pd.DataFrame({"season": [2025, 2025, 2026]})

    with pytest.raises(ValueError, match=r"\[2024\]"):
        validate_feature_seasons(features, [2024, 2025, 2026])


def test_validate_feature_seasons_accepts_complete_history() -> None:
    features = pd.DataFrame({"season": [2024, 2025, 2026]})

    validate_feature_seasons(features, [2024, 2025, 2026])


def test_load_historical_seed_rejects_current_season(
    tmp_path: Path,
) -> None:
    pitch_path = tmp_path / "pitches.parquet"
    box_path = tmp_path / "box.parquet"
    pd.DataFrame(
        {
            "season": [2024, 2025, 2026],
            "game_date": ["2024-04-01", "2025-04-01", "2026-04-01"],
        }
    ).to_parquet(pitch_path)
    pd.DataFrame({"game_pk": [1], "pitcher": [2]}).to_parquet(box_path)

    with pytest.raises(ValueError, match="unexpected seasons"):
        load_historical_seed(pitch_path, box_path, [2024, 2025])
