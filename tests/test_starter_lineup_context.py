from __future__ import annotations

import pandas as pd
import pytest

from scripts.run_starter_projection_experiment import (
    _asof_previous_date,
    add_pitcher_tail_history,
    add_lineup_pitch_mix_exposure,
    compact_feature_routing,
)


def test_lineup_profile_excludes_same_day_results() -> None:
    lineup = pd.DataFrame(
        {
            "game_date": pd.to_datetime(["2026-07-26"]),
            "batter": [1],
            "p_throws": ["R"],
        }
    )
    profiles = pd.DataFrame(
        {
            "game_date": pd.to_datetime(["2026-07-25", "2026-07-26"]),
            "batter": [1, 1],
            "p_throws": ["R", "R"],
            "cum_pa": [100, 105],
        }
    )

    joined = _asof_previous_date(
        lineup,
        profiles,
        by=["batter", "p_throws"],
    )

    assert joined.loc[0, "cum_pa"] == 100


def test_pitch_mix_exposure_uses_pregame_pitch_weights() -> None:
    features = pd.DataFrame(
        {
            "lineup_whiff_rate_vs_FF": [0.20],
            "lineup_whiff_rate_vs_SL": [0.10],
            "pitcher_pitch_mix_FF_pct_form_blend": [75.0],
            "pitcher_pitch_mix_SL_pct_form_blend": [25.0],
        }
    )

    result = add_lineup_pitch_mix_exposure(features)

    assert result.loc[0, "lineup_pitch_mix_whiff_rate"] == pytest.approx(0.175)
    assert result.loc[0, "lineup_pitch_mix_whiff_edge"] == pytest.approx(0.060)


def test_tail_history_is_shifted_and_shrunk() -> None:
    outings = pd.DataFrame(
        {
            "pitcher": [1, 1, 1],
            "game_date": pd.to_datetime(
                ["2026-04-01", "2026-04-07", "2026-04-13"]
            ),
            "game_pk": [1, 2, 3],
            "season": [2026, 2026, 2026],
            "actual_malli_score": [70.0, 20.0, 50.0],
        }
    )

    result = add_pitcher_tail_history(outings)

    assert result.loc[0, "pitcher_ace_rate_roll10_shrunk"] == pytest.approx(
        0.15
    )
    assert result.loc[1, "pitcher_ace_rate_roll10_shrunk"] == pytest.approx(
        2.5 / 11.0
    )
    assert result.loc[1, "pitcher_bust_rate_roll10_shrunk"] == pytest.approx(
        1.8 / 11.0
    )
    assert result.loc[2, "pitcher_bust_rate_roll10_shrunk"] == pytest.approx(
        2.8 / 12.0
    )


def test_tail_features_are_routed_only_to_regime_model() -> None:
    columns = {
        "p_throws": ["R"],
        "is_home": [True],
        "history_starts": [10.0],
        "season_starts_before": [8.0],
        "recent_form_weight": [0.375],
        "rest_days": [5.0],
        "compact_pitcher_ace_tail": [0.25],
        "compact_pitcher_bust_tail": [0.12],
    }
    for axis in (
        "dominance",
        "command",
        "damage_control",
        "workload",
        "velocity",
    ):
        for window in ("season", "form"):
            columns[f"compact_pitcher_{axis}_{window}"] = [0.0]
    for axis in ("dominance", "damage"):
        for window in ("short", "stable", "matchup"):
            columns[f"compact_opponent_{axis}_{window}"] = [0.0]
    for column in (
        "compact_lineup_dominance",
        "compact_lineup_damage",
        "compact_park_dominance",
        "compact_park_damage",
        "compact_team_leash_short",
        "compact_team_leash_stable",
        "compact_workload_matchup",
    ):
        columns[column] = [0.0]

    regime_features, _, routes, _ = compact_feature_routing(
        pd.DataFrame(columns)
    )

    assert "compact_pitcher_ace_tail" in regime_features
    assert "compact_pitcher_bust_tail" in regime_features
    for route in routes.values():
        assert "compact_pitcher_ace_tail" not in route
        assert "compact_pitcher_bust_tail" not in route
