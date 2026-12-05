#!/usr/bin/env python3
"""Standalone starter projection research runner.

This script replaces notebook execution as the repeatable experiment path.

Goal
----
Build one auditable component-projection run that answers:

1. How good is the current legacy projection baseline?
2. Can projected MalliScore improve by predicting its ingredients directly?
3. Which components are driving the gap between projected and actual outcomes?

The current research direction is deliberately simple: predict the stats that
feed MalliScore, then calculate projected MalliScore from those components. No
new product score is introduced here.

Outputs are written to:

    research/study/outputs/starter_outing_projection/
    research/study/outputs/starter_outing_projection/runs/<RUN_ID>/

The "latest" files are overwritten each run; the run folder is immutable history.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.study.pillar_malli_projection import add_divergence_features, legacy_score_from_row
from research.study.starter_projection_registry import ACE_CUTOFF, ExperimentPaths, save_experiment_bundle
from research.study.starter_projection_package import (
    activate_e7_package,
    numeric_reference_stats,
    save_e7_package,
)
from research.study.starter_outings import (
    CALLED_STRIKE_DESCRIPTIONS,
    HIT_EVENTS,
    OUT_EVENTS,
    PITCH_MIX_TYPES,
    SWING_DESCRIPTIONS,
    WALK_EVENTS,
    WHIFF_DESCRIPTIONS,
    _outs_from_ip,
    add_pitch_flags,
    add_rates,
    add_team_context,
    aggregate_starter_outings,
    box_rows_from_feed,
    dataless,
    first_pitcher_rows,
    malli_score_from_actual,
    print_header,
    season_from_path,
    sort_key,
)
from src.pitching_performances.malli_score import OutingRawMetrics, default_league_norms, malliscore_v2

COUNT_TARGETS = [
    "outs",
    "pitches",
    "strikeouts",
    "walks",
    "hits",
    "home_runs",
    "earned_runs",
    "swstr_pct",
    "called_strike_pct",
    "chase_pct",
    "xwoba_allowed",
]
REGIME_CLASSES = ("bust", "normal", "ace")
REGIME_ACE_MIN_PROBABILITY = 0.32
REGIME_ACE_MAX_BUST_PROBABILITY = 0.15
REGIME_BUST_MIN_PROBABILITY = 0.35
REGIME_BUST_MAX_ACE_PROBABILITY = 0.15
MATCHUP_UPSIDE_MIN_ACE_PROBABILITY = 0.22
MATCHUP_UPSIDE_MAX_BASELINE_ACE_PROBABILITY = 0.22
MATCHUP_UPSIDE_MIN_CONTEXT_LIFT = 0.04
MATCHUP_UPSIDE_MAX_BUST_PROBABILITY = 0.18
FADE_MAX_ACE_PROBABILITY = 0.15
FADE_MIN_BUST_PROBABILITY = 0.30
FADE_CONTEXT_MIN_BUST_PROBABILITY = 0.25
FADE_MIN_CONTEXT_BUST_LIFT = 0.06
OUTING_BUST_CUTOFF = 30.0
UPSIDE_REFERENCE_COLUMNS = [
    "opp_allowed_k_rate_roll30",
    "opp_allowed_swstr_pct_roll30",
    "opp_allowed_chase_pct_roll30",
    "opp_allowed_xwoba_allowed_roll30",
    "opp_allowed_hr_rate_roll30",
    "opp_allowed_hit_rate_roll30",
    "div_pitcher_swstr_roll5_minus_roll10",
    "div_pitcher_k_rate_roll5_minus_roll10",
    "div_pitcher_chase_roll5_minus_roll10",
    "div_pitcher_xwoba_roll5_minus_roll10",
    "pitcher_xwoba_allowed_roll10",
    "pitcher_hr_rate_roll10",
    "pitcher_bb_rate_roll10",
    "pitcher_outs_roll10",
    "team_starter_outs_roll30",
    "div_pitcher_outs_roll5_minus_roll10",
    "div_opp_k_matchup_minus_overall",
    "div_opp_chase_matchup_minus_overall",
    "div_opp_xwoba_matchup_minus_overall",
]
RATE_TARGETS = [
    "k_rate",
    "bb_rate",
    "hit_rate",
    "hr_rate",
    "er_rate",
    "swstr_pct",
    "called_strike_pct",
    "chase_pct",
    "xwoba_allowed",
]
WORKLOAD_TARGETS = ["batters_faced", "outs", "pitches"]
UPSIDE_COMPONENT_QUANTILES = {
    "outs": 0.70,
    "pitches": 0.55,
    "strikeouts": 0.75,
    "walks": 0.30,
    "hits": 0.30,
    "home_runs": 0.25,
    "earned_runs": 0.25,
    "swstr_pct": 0.75,
    "called_strike_pct": 0.65,
    "chase_pct": 0.75,
    "xwoba_allowed": 0.25,
}
PITCHER_TRAITS = [
    "avg_release_speed",
    "max_release_speed",
    "fb_release_speed",
    "primary_pitch_pct",
    *[f"pitch_mix_{pitch_type}_pct" for pitch_type in PITCH_MIX_TYPES],
]
ROLL_WINDOWS = (3, 5, 10)
OPP_WINDOWS = (10, 30, 60)
PARK_WINDOW = 100
RECENT_FORM_PRIOR_STARTS = 5.0
LINEUP_HAND_PRIOR_PA = 50.0
LINEUP_PITCH_TYPE_PRIOR_PITCHES = 75.0
LINEUP_PRIORS = {
    "k_rate": 0.23,
    "bb_rate": 0.085,
    "hit_rate": 0.23,
    "hr_rate": 0.032,
    "xwoba": 0.320,
    "whiff_rate": 0.115,
}
MLB_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
MLB_FEED_LIVE_URL = "https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"
TEAM_ABBR_BY_NAME = {
    "Arizona Diamondbacks": "AZ",
    "Athletics": "ATH",
    "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC",
    "Chicago White Sox": "CWS",
    "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL",
    "Detroit Tigers": "DET",
    "Houston Astros": "HOU",
    "Kansas City Royals": "KC",
    "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN",
    "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SD",
    "San Francisco Giants": "SF",
    "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TB",
    "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSH",
}


@dataclass(frozen=True)
class RunConfig:
    warehouse: str
    seasons: list[int]
    train_seasons: list[int]
    test_season: int
    run_id: str
    description: str
    limit_files: int | None
    cache_version: str
    selected_features: int
    rf_estimators: int
    project_date: str | None
    force_rebuild_cache: bool
    ace_classifier: bool = False
    quantile_components: bool = False
    joint_residual_simulation: bool = False
    rolling_origin: bool = False
    regime_model: bool = False
    editorial_layer: bool = False
    lineup_context: bool = False
    feature_routing: bool = False
    feature_routing_tail_history: bool = True
    export_e7_package: bool = False
    package_root: str | None = None
    package_version: str | None = None
    activate_package: bool = False


@dataclass
class RegimeProbabilityBundle:
    model: Pipeline
    calibrator: LogisticRegression



def slugify(text: str, *, max_len: int = 80) -> str:
    raw = text.strip().lower()
    chars: list[str] = []
    prev_dash = False
    for ch in raw:
        if ch.isalnum():
            chars.append(ch)
            prev_dash = False
        elif not prev_dash:
            chars.append("-")
            prev_dash = True
    slug = "".join(chars).strip("-")
    return (slug or "starter-projection")[:max_len].strip("-")


def make_run_id(description: str) -> str:
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{slugify(description)}"



def latest_cache(cache_dir: Path, prefix: str, seasons: list[int], cache_version: str) -> Path | None:
    season_key = "-".join(str(s) for s in seasons)
    candidates = sorted(cache_dir.glob(f"{prefix}_{cache_version}_{season_key}_full*.parquet"))
    usable = [p for p in candidates if p.is_file() and not dataless(p)]
    return usable[-1] if usable else None


def canonical_cache_path(cache_dir: Path, prefix: str, seasons: list[int], cache_version: str) -> Path:
    season_key = "-".join(str(s) for s in seasons)
    return cache_dir / f"{prefix}_{cache_version}_{season_key}_full.parquet"


def load_pitch_rows(
    warehouse: Path,
    seasons: list[int],
    cache_dir: Path,
    cache_version: str,
    limit_files: int | None,
    *,
    force_rebuild_cache: bool = False,
) -> pd.DataFrame:
    print_header("1. Loading Pitch Rows")
    cache_path = latest_cache(cache_dir, "pitch_rows", seasons, cache_version)
    if cache_path and limit_files is None and not force_rebuild_cache:
        print(f"Using pitch cache: {cache_path}")
        df = pd.read_parquet(cache_path)
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
        print(f"Pitch rows: {len(df):,}")
        return df

    wanted = [
        "game_date",
        "game_pk",
        "game_year",
        "pitcher",
        "pitcher_name",
        "pitcher_team",
        "batter_team",
        "batter",
        "player_name",
        "stand",
        "home_team",
        "away_team",
        "p_throws",
        "pitch_type",
        "release_speed",
        "inning",
        "inning_topbot",
        "at_bat_number",
        "pitch_number",
        "description",
        "events",
        "zone",
        "launch_speed",
        "estimated_woba_using_speedangle",
        "woba_value",
        "woba_denom",
    ]
    paths: list[Path] = []
    for season in seasons:
        pitch_dir = warehouse / str(season) / "regular_season" / "pitches_enriched"
        season_paths = sorted(pitch_dir.glob("*.parquet"), key=sort_key) if pitch_dir.is_dir() else []
        if limit_files:
            season_paths = season_paths[-limit_files:]
        paths.extend(season_paths)
    paths = sorted([p for p in paths if not dataless(p)], key=lambda p: (season_from_path(p) or 0, *sort_key(p)))
    if not paths:
        raise FileNotFoundError(f"No usable pitch parquet files found under {warehouse}")

    frames: list[pd.DataFrame] = []
    print(f"Reading {len(paths):,} parquet files...")
    for i, path in enumerate(paths, start=1):
        try:
            schema_names = set(pq.read_schema(path).names)
            part = pd.read_parquet(path, columns=[c for c in wanted if c in schema_names])
        except Exception:
            part = pd.read_parquet(path)
            part = part[[c for c in wanted if c in part.columns]]
        part["season"] = pd.to_numeric(part.get("game_year"), errors="coerce").fillna(season_from_path(path)).astype(int)
        frames.append(part)
        if i == 1 or i % 250 == 0 or i == len(paths):
            print(f"  loaded {i:,}/{len(paths):,}")
    out = pd.concat(frames, ignore_index=True)
    out["game_date"] = pd.to_datetime(out["game_date"]).dt.date
    print(f"Pitch rows: {len(out):,}")
    if limit_files is None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        rebuilt_cache = canonical_cache_path(cache_dir, "pitch_rows", seasons, cache_version)
        out.to_parquet(rebuilt_cache, index=False)
        print(f"Saved pitch cache: {rebuilt_cache}")
    return out





def load_box_context(
    warehouse: Path,
    seasons: list[int],
    cache_dir: Path,
    cache_version: str,
    *,
    force_rebuild_cache: bool = False,
) -> pd.DataFrame:
    print_header("2. Loading Boxscore Context")
    cache_path = latest_cache(cache_dir, "box_context", seasons, cache_version)
    if cache_path and not force_rebuild_cache:
        print(f"Using box/context cache: {cache_path}")
        df = pd.read_parquet(cache_path)
        print(f"Box rows: {len(df):,}")
        return df
    rows: list[dict[str, object]] = []
    paths: list[Path] = []
    for season in seasons:
        raw_dir = warehouse / str(season) / "regular_season" / "raw"
        if raw_dir.is_dir():
            paths.extend(sorted(raw_dir.glob("game_*_feed_live.json*"), key=sort_key))
    paths = sorted([p for p in paths if not dataless(p)], key=lambda p: (season_from_path(p) or 0, *sort_key(p)))
    print(f"Reading {len(paths):,} raw feed files for boxscore context...")
    for i, path in enumerate(paths, start=1):
        rows.extend(box_rows_from_feed(path))
        if i == 1 or i % 500 == 0 or i == len(paths):
            print(f"  loaded {i:,}/{len(paths):,} raw feeds")
    df = pd.DataFrame(rows)
    print(f"Box rows: {len(df):,}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    rebuilt_cache = canonical_cache_path(cache_dir, "box_context", seasons, cache_version)
    df.to_parquet(rebuilt_cache, index=False)
    print(f"Saved box/context cache: {rebuilt_cache}")
    return df




def _lineup_pa_xwoba(frame: pd.DataFrame) -> pd.Series:
    xwoba = pd.to_numeric(
        frame.get("estimated_woba_using_speedangle"),
        errors="coerce",
    )
    woba = pd.to_numeric(frame.get("woba_value"), errors="coerce")
    denom = pd.to_numeric(frame.get("woba_denom"), errors="coerce").fillna(0)
    return xwoba.where(xwoba.notna(), woba.where(denom > 0))


def _asof_previous_date(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    by: list[str],
) -> pd.DataFrame:
    """Join the latest profile from a strictly earlier date."""
    left_sorted = left.sort_values(["game_date", *by]).reset_index(drop=True)
    right_sorted = right.sort_values(["game_date", *by]).reset_index(drop=True)
    return pd.merge_asof(
        left_sorted,
        right_sorted,
        on="game_date",
        by=by,
        direction="backward",
        allow_exact_matches=False,
    )


def build_historical_lineup_context(
    pitches: pd.DataFrame,
    outings: pd.DataFrame,
) -> pd.DataFrame:
    """Build confirmed-lineup features using only batter history before game day."""
    required = {
        "game_date",
        "game_pk",
        "batter",
        "p_throws",
        "pitch_type",
        "home_team",
        "away_team",
        "inning_topbot",
        "at_bat_number",
        "pitch_number",
        "description",
        "events",
    }
    missing = sorted(required.difference(pitches.columns))
    if missing:
        raise ValueError(
            "Lineup context requires a cache rebuilt with batter columns. "
            f"Missing: {missing}. Run with --force-rebuild-cache."
        )

    print_header("3a. Building Leakage-Safe Lineup Context")
    cols = [
        *required,
        *[
            c
            for c in (
                "batter_team",
                "estimated_woba_using_speedangle",
                "woba_value",
                "woba_denom",
            )
            if c in pitches.columns
        ],
    ]
    data = pitches[cols].copy()
    if "batter_team" not in data.columns:
        top = data["inning_topbot"].astype(str).str.lower().str.startswith("top")
        data["batter_team"] = np.where(
            top,
            data["away_team"],
            data["home_team"],
        )
    data["game_date"] = pd.to_datetime(data["game_date"])
    data["batter"] = pd.to_numeric(data["batter"], errors="coerce")
    data = data.dropna(subset=["batter", "batter_team", "p_throws"])
    data["batter"] = data["batter"].astype("int64")

    ordered = data.sort_values(
        ["game_date", "game_pk", "batter_team", "at_bat_number", "pitch_number"]
    )
    lineup_members = (
        ordered.drop_duplicates(["game_pk", "batter_team", "batter"])
        .groupby(["game_pk", "batter_team"], group_keys=False)
        .head(9)[["game_date", "game_pk", "batter_team", "batter"]]
    )
    starter_keys = outings[
        ["game_date", "game_pk", "pitcher", "opponent", "p_throws"]
    ].copy()
    starter_keys["game_date"] = pd.to_datetime(starter_keys["game_date"])
    members = lineup_members.merge(
        starter_keys,
        left_on=["game_pk", "batter_team"],
        right_on=["game_pk", "opponent"],
        how="inner",
        suffixes=("", "_starter"),
        validate="many_to_one",
    )
    members["game_date"] = pd.to_datetime(members["game_date"])

    events = data["events"].fillna("")
    pa = data[events.ne("")].copy()
    pa["pa"] = 1
    pa["k"] = events[events.ne("")].eq("strikeout").astype(int)
    pa["bb"] = events[events.ne("")].isin(WALK_EVENTS).astype(int)
    pa["hit"] = events[events.ne("")].isin(HIT_EVENTS).astype(int)
    pa["hr"] = events[events.ne("")].eq("home_run").astype(int)
    pa["pa_xwoba"] = _lineup_pa_xwoba(pa)
    pa["xwoba_sum"] = pa["pa_xwoba"].fillna(0.0)
    pa["xwoba_n"] = pa["pa_xwoba"].notna().astype(int)

    hand_daily = (
        pa.groupby(["game_date", "batter", "p_throws"], as_index=False)
        .agg(
            pa=("pa", "sum"),
            k=("k", "sum"),
            bb=("bb", "sum"),
            hit=("hit", "sum"),
            hr=("hr", "sum"),
            xwoba_sum=("xwoba_sum", "sum"),
            xwoba_n=("xwoba_n", "sum"),
        )
        .sort_values(["game_date", "batter", "p_throws"])
    )
    cumulative_cols = ["pa", "k", "bb", "hit", "hr", "xwoba_sum", "xwoba_n"]
    for col in cumulative_cols:
        hand_daily[f"cum_{col}"] = hand_daily.groupby(
            ["batter", "p_throws"]
        )[col].cumsum()
    hand_profiles = hand_daily[
        ["game_date", "batter", "p_throws", *[f"cum_{c}" for c in cumulative_cols]]
    ]
    profiled = _asof_previous_date(
        members,
        hand_profiles,
        by=["batter", "p_throws"],
    )

    pa_denom = profiled["cum_pa"].fillna(0.0) + LINEUP_HAND_PRIOR_PA
    for name, count_col in (
        ("k_rate", "cum_k"),
        ("bb_rate", "cum_bb"),
        ("hit_rate", "cum_hit"),
        ("hr_rate", "cum_hr"),
    ):
        profiled[f"batter_{name}_vs_hand"] = (
            profiled[count_col].fillna(0.0)
            + LINEUP_HAND_PRIOR_PA * LINEUP_PRIORS[name]
        ) / pa_denom
    xwoba_denom = profiled["cum_xwoba_n"].fillna(0.0) + LINEUP_HAND_PRIOR_PA
    profiled["batter_xwoba_vs_hand"] = (
        profiled["cum_xwoba_sum"].fillna(0.0)
        + LINEUP_HAND_PRIOR_PA * LINEUP_PRIORS["xwoba"]
    ) / xwoba_denom
    profiled["batter_known_vs_hand"] = profiled["cum_pa"].fillna(0).gt(0).astype(int)
    profiled["batter_pa_vs_hand"] = profiled["cum_pa"].fillna(0.0)

    group_keys = ["game_pk", "pitcher"]
    lineup = (
        profiled.groupby(group_keys, as_index=False)
        .agg(
            lineup_batters=("batter", "nunique"),
            lineup_known_batters_vs_hand=("batter_known_vs_hand", "sum"),
            lineup_avg_pa_vs_hand=("batter_pa_vs_hand", "mean"),
            lineup_k_rate_vs_hand=("batter_k_rate_vs_hand", "mean"),
            lineup_bb_rate_vs_hand=("batter_bb_rate_vs_hand", "mean"),
            lineup_hit_rate_vs_hand=("batter_hit_rate_vs_hand", "mean"),
            lineup_hr_rate_vs_hand=("batter_hr_rate_vs_hand", "mean"),
            lineup_xwoba_vs_hand=("batter_xwoba_vs_hand", "mean"),
        )
    )

    pitch_daily = (
        data.assign(
            is_whiff=data["description"].fillna("").isin(WHIFF_DESCRIPTIONS).astype(int),
            pitch=1,
        )
        .groupby(["game_date", "batter", "pitch_type"], as_index=False)
        .agg(pitches=("pitch", "sum"), whiffs=("is_whiff", "sum"))
        .sort_values(["game_date", "batter", "pitch_type"])
    )
    pitch_daily["cum_pitches"] = pitch_daily.groupby(
        ["batter", "pitch_type"]
    )["pitches"].cumsum()
    pitch_daily["cum_whiffs"] = pitch_daily.groupby(
        ["batter", "pitch_type"]
    )["whiffs"].cumsum()

    member_base = members[["game_date", "game_pk", "pitcher", "batter"]]
    for pitch_type in PITCH_MIX_TYPES:
        pitch_profiles = pitch_daily[pitch_daily["pitch_type"].eq(pitch_type)][
            ["game_date", "batter", "cum_pitches", "cum_whiffs"]
        ]
        pitch_members = _asof_previous_date(
            member_base,
            pitch_profiles,
            by=["batter"],
        )
        denom = (
            pitch_members["cum_pitches"].fillna(0.0)
            + LINEUP_PITCH_TYPE_PRIOR_PITCHES
        )
        pitch_members["batter_pitch_whiff_rate"] = (
            pitch_members["cum_whiffs"].fillna(0.0)
            + LINEUP_PITCH_TYPE_PRIOR_PITCHES * LINEUP_PRIORS["whiff_rate"]
        ) / denom
        pitch_summary = (
            pitch_members.groupby(group_keys, as_index=False)
            .agg(
                **{
                    f"lineup_whiff_rate_vs_{pitch_type}": (
                        "batter_pitch_whiff_rate",
                        "mean",
                    )
                }
            )
        )
        lineup = lineup.merge(
            pitch_summary,
            on=group_keys,
            how="left",
            validate="one_to_one",
        )

    print(
        f"Lineup rows: {len(lineup):,}; "
        f"mean identified batters: {lineup['lineup_batters'].mean():.2f}; "
        f"mean known vs hand: {lineup['lineup_known_batters_vs_hand'].mean():.2f}"
    )
    return lineup


def add_lineup_pitch_mix_exposure(features: pd.DataFrame) -> pd.DataFrame:
    """Weight lineup pitch-type whiff history by the starter's pregame pitch mix."""
    out = features.copy()
    numerator = pd.Series(0.0, index=out.index)
    denominator = pd.Series(0.0, index=out.index)
    for pitch_type in PITCH_MIX_TYPES:
        lineup_col = f"lineup_whiff_rate_vs_{pitch_type}"
        mix_candidates = (
            f"pitcher_pitch_mix_{pitch_type}_pct_form_blend",
            f"pitcher_pitch_mix_{pitch_type}_pct_roll10",
        )
        mix_col = next((c for c in mix_candidates if c in out.columns), None)
        if lineup_col not in out.columns or mix_col is None:
            continue
        weight = pd.to_numeric(out[mix_col], errors="coerce").fillna(0.0)
        vulnerability = pd.to_numeric(out[lineup_col], errors="coerce")
        numerator += weight * vulnerability.fillna(LINEUP_PRIORS["whiff_rate"])
        denominator += weight
    out["lineup_pitch_mix_whiff_rate"] = numerator / denominator.replace(0, np.nan)
    out["lineup_pitch_mix_whiff_edge"] = (
        out["lineup_pitch_mix_whiff_rate"] - LINEUP_PRIORS["whiff_rate"]
    )
    return out


TAIL_HISTORY_PRIOR_STARTS = 10.0
TAIL_HISTORY_ACE_PRIOR = 0.15
TAIL_HISTORY_BUST_PRIOR = 0.18


def _fixed_z(
    frame: pd.DataFrame,
    column: str,
    center: float,
    scale: float,
    *,
    invert: bool = False,
) -> pd.Series:
    """Stable baseball-scale standardization without test-frame moments."""
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    values = (pd.to_numeric(frame[column], errors="coerce") - center) / scale
    return -values if invert else values


def _weighted_available(parts: list[tuple[pd.Series, float]]) -> pd.Series:
    """Weighted row mean that ignores unavailable source metrics."""
    if not parts:
        raise ValueError("At least one compact feature source is required.")
    numerator = pd.Series(0.0, index=parts[0][0].index)
    denominator = pd.Series(0.0, index=parts[0][0].index)
    for values, weight in parts:
        valid = values.notna()
        numerator += values.fillna(0.0) * weight
        denominator += valid.astype(float) * weight
    return numerator / denominator.replace(0.0, np.nan)


def _pitcher_axis(
    frame: pd.DataFrame,
    suffix: str,
    axis: str,
) -> pd.Series:
    prefix = "pitcher_"
    if axis == "dominance":
        return _weighted_available(
            [
                (_fixed_z(frame, f"{prefix}k_rate{suffix}", 0.22, 0.05), 0.30),
                (_fixed_z(frame, f"{prefix}swstr_pct{suffix}", 11.5, 4.0), 0.30),
                (_fixed_z(frame, f"{prefix}chase_pct{suffix}", 28.5, 8.0), 0.20),
                (_fixed_z(frame, f"{prefix}xwoba_allowed{suffix}", 0.320, 0.080, invert=True), 0.20),
            ]
        )
    if axis == "command":
        return _weighted_available(
            [
                (_fixed_z(frame, f"{prefix}called_strike_pct{suffix}", 16.3, 4.0), 0.45),
                (_fixed_z(frame, f"{prefix}bb_rate{suffix}", 0.08, 0.03, invert=True), 0.55),
            ]
        )
    if axis == "damage_control":
        return _weighted_available(
            [
                (_fixed_z(frame, f"{prefix}xwoba_allowed{suffix}", 0.320, 0.080, invert=True), 0.35),
                (_fixed_z(frame, f"{prefix}hit_rate{suffix}", 0.23, 0.05, invert=True), 0.20),
                (_fixed_z(frame, f"{prefix}hr_rate{suffix}", 0.035, 0.020, invert=True), 0.20),
                (_fixed_z(frame, f"{prefix}er_rate{suffix}", 0.15, 0.08, invert=True), 0.25),
            ]
        )
    if axis == "workload":
        return _weighted_available(
            [
                (_fixed_z(frame, f"{prefix}outs{suffix}", 16.0, 4.0), 0.50),
                (_fixed_z(frame, f"{prefix}pitches{suffix}", 86.0, 15.0), 0.30),
                (_fixed_z(frame, f"{prefix}batters_faced{suffix}", 22.0, 5.0), 0.20),
            ]
        )
    if axis == "velocity":
        return _weighted_available(
            [
                (_fixed_z(frame, f"{prefix}fb_release_speed{suffix}", 93.0, 3.0), 0.75),
                (_fixed_z(frame, f"{prefix}primary_pitch_pct{suffix}", 50.0, 15.0), 0.25),
            ]
        )
    raise ValueError(f"Unknown pitcher compact axis: {axis}")


def _opponent_axis(
    frame: pd.DataFrame,
    suffix: str,
    axis: str,
) -> pd.Series:
    prefix = "opp_allowed_"
    if axis == "dominance":
        return _weighted_available(
            [
                (_fixed_z(frame, f"{prefix}k_rate{suffix}", 0.22, 0.05), 0.45),
                (_fixed_z(frame, f"{prefix}swstr_pct{suffix}", 11.5, 4.0), 0.30),
                (_fixed_z(frame, f"{prefix}chase_pct{suffix}", 28.5, 8.0), 0.25),
            ]
        )
    if axis == "damage":
        return _weighted_available(
            [
                (_fixed_z(frame, f"{prefix}xwoba_allowed{suffix}", 0.320, 0.080, invert=True), 0.35),
                (_fixed_z(frame, f"{prefix}hit_rate{suffix}", 0.23, 0.05, invert=True), 0.20),
                (_fixed_z(frame, f"{prefix}hr_rate{suffix}", 0.035, 0.020, invert=True), 0.20),
                (_fixed_z(frame, f"{prefix}er_rate{suffix}", 0.15, 0.08, invert=True), 0.25),
            ]
        )
    raise ValueError(f"Unknown opponent compact axis: {axis}")


def add_compact_feature_composites(frame: pd.DataFrame) -> pd.DataFrame:
    """E9: compress correlated raw windows into interpretable baseball axes."""
    out = frame.copy()
    for label, suffix in {
        "season": "_season_to_date",
        "form": "_form_blend",
    }.items():
        for axis in ("dominance", "command", "damage_control", "workload", "velocity"):
            out[f"compact_pitcher_{axis}_{label}"] = _pitcher_axis(
                out,
                suffix,
                axis,
            )

    for label, suffix in {
        "short": "_roll10",
        "stable": "_roll30",
        "matchup": "_roll30_matchup",
    }.items():
        out[f"compact_opponent_dominance_{label}"] = _opponent_axis(
            out,
            suffix,
            "dominance",
        )
        out[f"compact_opponent_damage_{label}"] = _opponent_axis(
            out,
            suffix,
            "damage",
        )

    out["compact_lineup_dominance"] = _weighted_available(
        [
            (_fixed_z(out, "lineup_k_rate_vs_hand", 0.22, 0.05), 0.50),
            (_fixed_z(out, "lineup_pitch_mix_whiff_rate", 0.115, 0.035), 0.50),
        ]
    )
    out["compact_lineup_damage"] = _weighted_available(
        [
            (_fixed_z(out, "lineup_xwoba_vs_hand", 0.320, 0.080, invert=True), 0.40),
            (_fixed_z(out, "lineup_hit_rate_vs_hand", 0.23, 0.05, invert=True), 0.20),
            (_fixed_z(out, "lineup_hr_rate_vs_hand", 0.035, 0.020, invert=True), 0.20),
            (_fixed_z(out, "lineup_bb_rate_vs_hand", 0.08, 0.03, invert=True), 0.20),
        ]
    )
    out["compact_park_dominance"] = _weighted_available(
        [
            (_fixed_z(out, "park_k_rate_roll100", 0.22, 0.05), 0.45),
            (_fixed_z(out, "park_swstr_pct_roll100", 11.5, 4.0), 0.30),
            (_fixed_z(out, "park_chase_pct_roll100", 28.5, 8.0), 0.25),
        ]
    )
    out["compact_park_damage"] = _weighted_available(
        [
            (_fixed_z(out, "park_xwoba_allowed_roll100", 0.320, 0.080, invert=True), 0.35),
            (_fixed_z(out, "park_hit_rate_roll100", 0.23, 0.05, invert=True), 0.20),
            (_fixed_z(out, "park_hr_rate_roll100", 0.035, 0.020, invert=True), 0.20),
            (_fixed_z(out, "park_er_rate_roll100", 0.15, 0.08, invert=True), 0.25),
        ]
    )
    for label, suffix in {"short": "_roll10", "stable": "_roll30"}.items():
        out[f"compact_team_leash_{label}"] = _weighted_available(
            [
                (_fixed_z(out, f"team_starter_outs{suffix}", 16.0, 4.0), 0.65),
                (_fixed_z(out, f"team_starter_pitches{suffix}", 86.0, 15.0), 0.35),
            ]
        )
    out["compact_workload_matchup"] = (
        out["compact_pitcher_workload_form"]
        * out["compact_opponent_damage_short"].clip(-2.0, 2.0)
    )
    return out


def add_pitcher_tail_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Leakage-safe, shrunk ace/bust frequencies from completed prior starts."""
    out = frame.sort_values(["pitcher", "game_date", "game_pk"]).copy()
    ace = out["actual_malli_score"].ge(ACE_CUTOFF).astype(float)
    bust = out["actual_malli_score"].lt(30.0).astype(float)
    prior_starts = out.groupby("pitcher").cumcount().astype(float)
    roll_starts = prior_starts.clip(upper=10.0)

    for label, outcome, prior_rate in (
        ("ace", ace, TAIL_HISTORY_ACE_PRIOR),
        ("bust", bust, TAIL_HISTORY_BUST_PRIOR),
    ):
        rolling_count = (
            outcome.groupby(out["pitcher"])
            .transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
            .fillna(0.0)
        )
        season_count = (
            outcome.groupby([out["pitcher"], out["season"]])
            .transform(lambda s: s.shift(1).expanding(min_periods=1).sum())
            .fillna(0.0)
        )
        season_starts = out.groupby(["pitcher", "season"]).cumcount().astype(float)
        roll_rate = (
            rolling_count + TAIL_HISTORY_PRIOR_STARTS * prior_rate
        ) / (roll_starts + TAIL_HISTORY_PRIOR_STARTS)
        season_rate = (
            season_count + TAIL_HISTORY_PRIOR_STARTS * prior_rate
        ) / (season_starts + TAIL_HISTORY_PRIOR_STARTS)
        out[f"pitcher_{label}_rate_roll10_shrunk"] = roll_rate
        out[f"pitcher_{label}_rate_season_shrunk"] = season_rate
        out[f"compact_pitcher_{label}_tail"] = 0.60 * roll_rate + 0.40 * season_rate

    return out.sort_index()


def add_future_pitcher_tail_history(
    future: pd.DataFrame,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Attach the same shrunk tail features to prospective starter rows."""
    out = future.copy()
    for idx, row in out.iterrows():
        pitcher_history = history[history["pitcher"].eq(row["pitcher"])].sort_values(
            ["game_date", "game_pk"]
        )
        season_history = pitcher_history[
            pitcher_history["season"].eq(int(pd.to_datetime(row["game_date"]).year))
        ]
        for label, cutoff, prior_rate in (
            ("ace", ACE_CUTOFF, TAIL_HISTORY_ACE_PRIOR),
            ("bust", 30.0, TAIL_HISTORY_BUST_PRIOR),
        ):
            if label == "ace":
                roll_count = pitcher_history.tail(10)["actual_malli_score"].ge(cutoff).sum()
                season_count = season_history["actual_malli_score"].ge(cutoff).sum()
            else:
                roll_count = pitcher_history.tail(10)["actual_malli_score"].lt(cutoff).sum()
                season_count = season_history["actual_malli_score"].lt(cutoff).sum()
            roll_n = min(len(pitcher_history), 10)
            season_n = len(season_history)
            roll_rate = (
                roll_count + TAIL_HISTORY_PRIOR_STARTS * prior_rate
            ) / (roll_n + TAIL_HISTORY_PRIOR_STARTS)
            season_rate = (
                season_count + TAIL_HISTORY_PRIOR_STARTS * prior_rate
            ) / (season_n + TAIL_HISTORY_PRIOR_STARTS)
            out.at[idx, f"pitcher_{label}_rate_roll10_shrunk"] = roll_rate
            out.at[idx, f"pitcher_{label}_rate_season_shrunk"] = season_rate
            out.at[idx, f"compact_pitcher_{label}_tail"] = (
                0.60 * roll_rate + 0.40 * season_rate
            )
    return out




def shifted_roll(group: pd.DataFrame, cols: Iterable[str], windows: Iterable[int], min_periods: int = 1) -> pd.DataFrame:
    pieces = []
    shifted = group[list(cols)].shift(1)
    for window in windows:
        rolled = shifted.rolling(window=window, min_periods=min_periods).mean()
        rolled = rolled.rename(columns={c: f"{c}_roll{window}" for c in cols})
        pieces.append(rolled)
    return pd.concat(pieces, axis=1)


def shifted_expanding(group: pd.DataFrame, cols: Iterable[str], min_periods: int = 1) -> pd.DataFrame:
    """Season-to-date means using only outings completed before the row."""
    shifted = group[list(cols)].shift(1)
    return shifted.expanding(min_periods=min_periods).mean()


def build_features(outings: pd.DataFrame) -> pd.DataFrame:
    print_header("4. Building Pregame Features")
    df = outings.sort_values(["game_date", "game_pk", "pitcher_team"]).reset_index(drop=True).copy()

    pitcher_cols = [c for c in [*WORKLOAD_TARGETS, *RATE_TARGETS, *PITCHER_TRAITS] if c in df.columns]
    pitcher_roll = (
        df.groupby("pitcher", group_keys=False)
        .apply(lambda g: shifted_roll(g, pitcher_cols, ROLL_WINDOWS))
        .reset_index(drop=True)
    )
    pitcher_roll = pitcher_roll.add_prefix("pitcher_")

    history = df.groupby("pitcher").cumcount()
    season_history = df.groupby(["pitcher", "season"]).cumcount()
    pitcher_season = (
        df.groupby(["pitcher", "season"], group_keys=False)
        .apply(lambda g: shifted_expanding(g, pitcher_cols))
        .reset_index(drop=True)
        .add_prefix("pitcher_")
        .add_suffix("_season_to_date")
    )
    last_date = df.groupby("pitcher")["game_date"].shift(1)
    rest_days = (pd.to_datetime(df["game_date"]) - pd.to_datetime(last_date)).dt.days

    opp_cols = [c for c in RATE_TARGETS if c in df.columns]
    opp_roll = (
        df.groupby("opponent", group_keys=False)
        .apply(lambda g: shifted_roll(g, opp_cols, OPP_WINDOWS))
        .reset_index(drop=True)
    )
    opp_roll = opp_roll.add_prefix("opp_allowed_")

    hand_roll = (
        df.groupby(["opponent", "p_throws"], group_keys=False)
        .apply(lambda g: shifted_roll(g, opp_cols, (30,), min_periods=3))
        .reset_index(drop=True)
    )
    hand_roll = hand_roll.add_prefix("opp_allowed_").add_suffix("_matchup")

    team_cols = [c for c in ["outs", "pitches", "batters_faced"] if c in df.columns]
    team_roll = (
        df.groupby("pitcher_team", group_keys=False)
        .apply(lambda g: shifted_roll(g, team_cols, (10, 30)))
        .reset_index(drop=True)
    )
    team_roll = team_roll.add_prefix("team_starter_")

    park_cols = [c for c in RATE_TARGETS if c in df.columns]
    park_roll = (
        df.groupby("venue_name", group_keys=False, dropna=False)
        .apply(lambda g: shifted_roll(g, park_cols, (PARK_WINDOW,), min_periods=10))
        .reset_index(drop=True)
        .add_prefix("park_")
    )

    features = pd.concat(
        [df, pitcher_roll, pitcher_season, opp_roll, hand_roll, team_roll, park_roll],
        axis=1,
    )
    features["history_starts"] = history
    features["season_starts_before"] = season_history
    features["rest_days"] = rest_days.fillna(5).clip(lower=0, upper=30)
    features["is_home"] = features["pitcher_team"].eq(features.get("home_team", features["pitcher_team"]))

    recent_starts = np.minimum(season_history.astype(float), 3.0)
    recent_weight = recent_starts / (recent_starts + RECENT_FORM_PRIOR_STARTS)
    features["recent_form_weight"] = recent_weight
    for col in pitcher_cols:
        recent_col = f"pitcher_{col}_roll3"
        season_col = f"pitcher_{col}_season_to_date"
        blend_col = f"pitcher_{col}_form_blend"
        recent = pd.to_numeric(features.get(recent_col), errors="coerce")
        season_form = pd.to_numeric(features.get(season_col), errors="coerce")
        features[blend_col] = (
            recent_weight * recent.fillna(season_form)
            + (1.0 - recent_weight) * season_form.fillna(recent)
        )
    add_divergence_features(features)

    print(f"Feature rows: {len(features):,}")
    print(f"Feature columns: {len(features.columns):,}")
    return features




def outing_regime(score: float) -> str:
    if score >= ACE_CUTOFF:
        return "ace"
    if score < 30.0:
        return "bust"
    return "normal"


def ranking_metrics(frame: pd.DataFrame, score_col: str, actual_col: str = "actual_malli_score") -> dict[str, float | int]:
    data = frame.dropna(subset=[score_col, actual_col]).copy()
    data["actual_ace_level"] = data[actual_col].ge(ACE_CUTOFF).astype(int)
    top_n = max(10, int(round(len(data) * 0.10)))
    top = data.sort_values(score_col, ascending=False).head(top_n)
    actual_top_decile_cut = data[actual_col].quantile(0.90)
    actual_top_quartile_cut = data[actual_col].quantile(0.75)
    n_aces = max(1, int(data["actual_ace_level"].sum()))
    return {
        "rows": int(len(data)),
        "score_col": score_col,
        "spearman": float(data[[score_col, actual_col]].corr(method="spearman").iloc[0, 1]),
        "top_n": int(top_n),
        "top10_ace_rate": float(top["actual_ace_level"].mean()),
        "top10_actual_top_decile_rate": float(top[actual_col].ge(actual_top_decile_cut).mean()),
        "top10_actual_top_quartile_rate": float(top[actual_col].ge(actual_top_quartile_cut).mean()),
        "ace_recall_top10": float(top["actual_ace_level"].sum() / n_aces),
        "top10_actual_mean": float(top[actual_col].mean()),
        "all_actual_mean": float(data[actual_col].mean()),
        "score_mean": float(data[score_col].mean()),
        "score_std": float(data[score_col].std()),
        "score_min": float(data[score_col].min()),
        "score_max": float(data[score_col].max()),
        "mae_if_score": float((data[score_col] - data[actual_col]).abs().mean()) if data[score_col].max() > 1 else np.nan,
    }


def selected_features(
    frame: pd.DataFrame,
    selected_n: int,
    *,
    editorial_layer: bool = False,
) -> tuple[list[str], list[str]]:
    categorical = [c for c in ["p_throws", "is_home"] if c in frame.columns]
    numeric = [
        c
        for c in frame.columns
        if (c.startswith("pitcher_") and "_roll" in c)
        or (c.startswith("pitcher_") and c.endswith("_season_to_date"))
        or (c.startswith("pitcher_") and c.endswith("_form_blend"))
        or c.startswith("opp_allowed_")
        or c.startswith("lineup_")
        or c.startswith("team_starter_")
        or c.startswith("park_")
        or c.startswith("div_")
        or c.startswith("edge_")
        or c in {"rest_days", "history_starts", "season_starts_before", "recent_form_weight"}
    ]
    numeric = [c for c in numeric if c not in COUNT_TARGETS and c not in categorical]
    numeric = [c for c in numeric if pd.to_numeric(frame[c], errors="coerce").notna().any()]
    mandatory: list[str] = []
    if editorial_layer:
        form_stems = {
            *WORKLOAD_TARGETS,
            *RATE_TARGETS,
            "fb_release_speed",
            "primary_pitch_pct",
        }

        def is_core_form_feature(col: str) -> bool:
            if not col.startswith("pitcher_"):
                return False
            for suffix in ("_season_to_date", "_form_blend"):
                if col.endswith(suffix):
                    stem = col.removeprefix("pitcher_").removesuffix(suffix)
                    return stem in form_stems
            return False

        mandatory = [
            c
            for c in numeric
            if c.startswith("park_")
            or c.startswith("opp_allowed_")
            or c.startswith("lineup_")
            or is_core_form_feature(c)
            or c in {"season_starts_before", "recent_form_weight"}
        ]
    remaining = [c for c in numeric if c not in mandatory]
    keep = list(dict.fromkeys([*categorical, *mandatory, *remaining]))
    selected = keep[:selected_n]
    return selected, [c for c in categorical if c in selected]


def compact_feature_routing(
    frame: pd.DataFrame,
    *,
    include_tail_history: bool = True,
) -> tuple[list[str], list[str], dict[str, list[str]], pd.DataFrame]:
    """E9 compact shared context plus target-specific component contracts."""
    categorical = [c for c in ("p_throws", "is_home") if c in frame.columns]
    common = [
        *categorical,
        "history_starts",
        "season_starts_before",
        "recent_form_weight",
        "rest_days",
    ]
    pitcher_axes = [
        f"compact_pitcher_{axis}_{window}"
        for axis in ("dominance", "command", "damage_control", "workload", "velocity")
        for window in ("season", "form")
    ]
    opponent_axes = [
        f"compact_opponent_{axis}_{window}"
        for axis in ("dominance", "damage")
        for window in ("short", "stable", "matchup")
    ]
    context_axes = [
        "compact_lineup_dominance",
        "compact_lineup_damage",
        "compact_park_dominance",
        "compact_park_damage",
        "compact_team_leash_short",
        "compact_team_leash_stable",
        "compact_workload_matchup",
    ]
    tail_axes = [
        "compact_pitcher_ace_tail",
        "compact_pitcher_bust_tail",
    ]

    def available(columns: Iterable[str]) -> list[str]:
        return list(
            dict.fromkeys(
                c
                for c in columns
                if c in frame.columns
                and (
                    c in categorical
                    or pd.to_numeric(frame[c], errors="coerce").notna().any()
                )
            )
        )

    shared = available([*common, *pitcher_axes, *opponent_axes, *context_axes])
    regime_features = available(
        [*shared, *tail_axes] if include_tail_history else shared
    )

    workload = [
        *common,
        "compact_pitcher_workload_season",
        "compact_pitcher_workload_form",
        "compact_team_leash_short",
        "compact_team_leash_stable",
        "compact_opponent_damage_short",
        "compact_opponent_damage_stable",
        "compact_lineup_damage",
        "compact_park_damage",
        "compact_workload_matchup",
    ]
    dominance = [
        *common,
        "compact_pitcher_dominance_season",
        "compact_pitcher_dominance_form",
        "compact_pitcher_velocity_season",
        "compact_pitcher_velocity_form",
        "compact_pitcher_workload_form",
        "compact_opponent_dominance_short",
        "compact_opponent_dominance_stable",
        "compact_opponent_dominance_matchup",
        "compact_lineup_dominance",
        "compact_park_dominance",
    ]
    damage = [
        *common,
        "compact_pitcher_damage_control_season",
        "compact_pitcher_damage_control_form",
        "compact_pitcher_command_form",
        "compact_pitcher_dominance_form",
        "compact_opponent_damage_short",
        "compact_opponent_damage_stable",
        "compact_opponent_damage_matchup",
        "compact_lineup_damage",
        "compact_park_damage",
    ]
    routes = {
        "outs": [
            *workload,
            "pitcher_outs_season_to_date",
            "pitcher_outs_form_blend",
            "pitcher_outs_roll5",
            "team_starter_outs_roll10",
            "team_starter_outs_roll30",
        ],
        "pitches": [
            *workload,
            "pitcher_pitches_season_to_date",
            "pitcher_pitches_form_blend",
            "pitcher_pitches_roll5",
            "team_starter_pitches_roll10",
            "team_starter_pitches_roll30",
        ],
        "strikeouts": [
            *dominance,
            "pitcher_k_rate_season_to_date",
            "pitcher_k_rate_form_blend",
            "pitcher_k_rate_roll5",
            "pitcher_swstr_pct_season_to_date",
            "pitcher_swstr_pct_form_blend",
            "opp_allowed_k_rate_roll10",
            "opp_allowed_k_rate_roll30",
            "opp_allowed_k_rate_roll30_matchup",
            "lineup_k_rate_vs_hand",
        ],
        "walks": [
            *common,
            "compact_pitcher_command_season",
            "compact_pitcher_command_form",
            "pitcher_bb_rate_season_to_date",
            "pitcher_bb_rate_form_blend",
            "opp_allowed_bb_rate_roll10",
            "opp_allowed_bb_rate_roll30",
            "opp_allowed_bb_rate_roll30_matchup",
            "lineup_bb_rate_vs_hand",
            "park_bb_rate_roll100",
        ],
        "hits": [
            *damage,
            "pitcher_hit_rate_season_to_date",
            "pitcher_hit_rate_form_blend",
            "opp_allowed_hit_rate_roll10",
            "opp_allowed_hit_rate_roll30",
            "opp_allowed_hit_rate_roll30_matchup",
            "lineup_hit_rate_vs_hand",
            "park_hit_rate_roll100",
        ],
        "home_runs": [
            *damage,
            "pitcher_hr_rate_season_to_date",
            "pitcher_hr_rate_form_blend",
            "opp_allowed_hr_rate_roll10",
            "lineup_hr_rate_vs_hand",
            "park_hr_rate_roll100",
        ],
        "earned_runs": [
            *damage,
            "pitcher_er_rate_season_to_date",
            "pitcher_er_rate_form_blend",
            "opp_allowed_er_rate_roll10",
            "opp_allowed_er_rate_roll30",
            "opp_allowed_er_rate_roll30_matchup",
            "park_er_rate_roll100",
        ],
        "swstr_pct": [
            *dominance,
            "pitcher_swstr_pct_season_to_date",
            "pitcher_swstr_pct_form_blend",
            "pitcher_swstr_pct_roll5",
            "opp_allowed_swstr_pct_roll10",
            "opp_allowed_swstr_pct_roll30",
            "opp_allowed_swstr_pct_roll30_matchup",
            "lineup_pitch_mix_whiff_rate",
            "park_swstr_pct_roll100",
        ],
        "called_strike_pct": [
            *common,
            "compact_pitcher_command_season",
            "compact_pitcher_command_form",
            "pitcher_called_strike_pct_season_to_date",
            "pitcher_called_strike_pct_form_blend",
            "opp_allowed_called_strike_pct_roll10",
            "opp_allowed_called_strike_pct_roll30",
            "opp_allowed_called_strike_pct_roll30_matchup",
            "park_called_strike_pct_roll100",
        ],
        "chase_pct": [
            *dominance,
            "pitcher_chase_pct_season_to_date",
            "pitcher_chase_pct_form_blend",
            "opp_allowed_chase_pct_roll10",
            "opp_allowed_chase_pct_roll30",
            "opp_allowed_chase_pct_roll30_matchup",
            "park_chase_pct_roll100",
        ],
        "xwoba_allowed": [
            *damage,
            "pitcher_xwoba_allowed_season_to_date",
            "pitcher_xwoba_allowed_form_blend",
            "opp_allowed_xwoba_allowed_roll10",
            "opp_allowed_xwoba_allowed_roll30",
            "opp_allowed_xwoba_allowed_roll30_matchup",
            "lineup_xwoba_vs_hand",
            "park_xwoba_allowed_roll100",
        ],
    }
    routes = {target: available(columns) for target, columns in routes.items()}

    family_lookup = {
        "compact_pitcher_ace_tail": "pitcher_tail",
        "compact_pitcher_bust_tail": "pitcher_tail",
    }

    def family(feature: str) -> str:
        if feature in family_lookup:
            return family_lookup[feature]
        if feature.startswith("compact_pitcher_") or feature.startswith("pitcher_"):
            return "pitcher_skill"
        if feature.startswith("compact_opponent_") or feature.startswith("opp_allowed_"):
            return "opponent"
        if feature.startswith("compact_lineup_") or feature.startswith("lineup_"):
            return "lineup"
        if feature.startswith("compact_park_") or feature.startswith("park_"):
            return "park"
        if feature.startswith("compact_team_"):
            return "team_leash"
        if feature == "compact_workload_matchup":
            return "interaction"
        return "context"

    manifest_rows = [
        {
            "model_scope": "regime",
            "target": "ace_normal_bust",
            "feature": feature,
            "family": family(feature),
        }
        for feature in regime_features
    ]
    for target, columns in routes.items():
        manifest_rows.extend(
            {
                "model_scope": "component",
                "target": target,
                "feature": feature,
                "family": family(feature),
            }
            for feature in columns
        )
    return (
        regime_features,
        [c for c in categorical if c in regime_features],
        routes,
        pd.DataFrame(manifest_rows),
    )


def make_preprocessor(feature_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("stringify", FunctionTransformer(stringify_categoricals, validate=False)),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )


def stringify_categoricals(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype(str).fillna("__missing__")


def percentile_rank(series: pd.Series, ascending: bool = True) -> pd.Series:
    return series.rank(pct=True, ascending=ascending).fillna(0.5)


def build_matchup_scores(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Create interpretable matchup-upside scores.

    This is deliberately not a black-box model. It is a scanner for the exact
    thesis the user described:

    - pitcher has bat-missing skill;
    - opponent strikes out / whiffs / chases;
    - opponent contact quality is vulnerable;
    - pitcher form is improving;
    - legacy score is not already screaming elite.
    """

    out = test.copy()

    def z(col: str, invert: bool = False) -> pd.Series:
        if col not in train.columns or col not in out.columns:
            return pd.Series(0.0, index=out.index)
        mu = pd.to_numeric(train[col], errors="coerce").mean()
        sd = pd.to_numeric(train[col], errors="coerce").std()
        if not math.isfinite(sd) or sd <= 1e-9:
            return pd.Series(0.0, index=out.index)
        vals = (pd.to_numeric(out[col], errors="coerce") - mu) / sd
        vals = vals.fillna(0.0).clip(-3, 3)
        return -vals if invert else vals

    out["signal_pitcher_whiff"] = 0.55 * z("pitcher_swstr_pct_roll10") + 0.45 * z("pitcher_k_rate_roll10")
    out["signal_opp_k_weakness"] = 0.60 * z("opp_allowed_k_rate_roll30") + 0.40 * z("opp_allowed_swstr_pct_roll30")
    out["signal_opp_contact_weakness"] = (
        0.45 * z("opp_allowed_xwoba_allowed_roll30", invert=True)
        + 0.30 * z("opp_allowed_hit_rate_roll30", invert=True)
        + 0.25 * z("opp_allowed_hr_rate_roll30", invert=True)
    )
    out["signal_pitcher_form"] = (
        0.35 * z("div_pitcher_swstr_roll5_minus_roll10")
        + 0.25 * z("div_pitcher_k_rate_roll5_minus_roll10")
        + 0.25 * z("div_pitcher_chase_roll5_minus_roll10")
        + 0.15 * z("div_pitcher_xwoba_roll5_minus_roll10", invert=True)
    )
    out["signal_matchup_split"] = (
        0.55 * z("div_opp_k_matchup_minus_overall")
        + 0.25 * z("div_opp_chase_matchup_minus_overall")
        + 0.20 * z("div_opp_xwoba_matchup_minus_overall", invert=True)
    )
    out["signal_walk_risk"] = 0.55 * z("pitcher_bb_rate_roll10") + 0.45 * z("opp_allowed_bb_rate_roll30", invert=True)
    out["signal_volume"] = 0.65 * z("pitcher_outs_roll10") + 0.35 * z("team_starter_outs_roll30")

    out["matchup_edge_score"] = (
        12.0
        + 4.0 * out["signal_pitcher_whiff"]
        + 3.5 * out["signal_opp_k_weakness"]
        + 2.5 * out["signal_opp_contact_weakness"]
        + 2.5 * out["signal_pitcher_form"]
        + 2.0 * out["signal_matchup_split"]
        + 1.5 * out["signal_volume"]
        - 2.0 * out["signal_walk_risk"]
    ).clip(0, 40)

    out["legacy_rank_pct"] = percentile_rank(out["legacy_score"], ascending=True)
    out["matchup_rank_pct"] = percentile_rank(out["matchup_edge_score"], ascending=True)
    out["underdog_gap"] = out["matchup_rank_pct"] - out["legacy_rank_pct"]
    out["sleeper_matchup_score"] = (
        100.0
        * (
            0.45 * out["matchup_rank_pct"]
            + 0.25 * percentile_rank(out["signal_pitcher_whiff"], ascending=True)
            + 0.20 * percentile_rank(out["signal_opp_k_weakness"], ascending=True)
            + 0.10 * percentile_rank(out["underdog_gap"], ascending=True)
        )
    )
    return out


def fit_ace_classifier(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str], categorical_cols: list[str], estimators: int) -> pd.DataFrame:
    pre = make_preprocessor(feature_cols, categorical_cols)
    model = Pipeline(
        [
            ("preprocess", pre),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=estimators,
                    min_samples_leaf=8,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    y = train["actual_malli_score"].ge(ACE_CUTOFF).astype(int)
    model.fit(train[feature_cols], y)
    out = test.copy()
    out["ace_probability"] = model.predict_proba(test[feature_cols])[:, 1]
    try:
        importances = model.named_steps["model"].feature_importances_
        names = model.named_steps["preprocess"].get_feature_names_out()
        out.attrs["feature_importance"] = pd.DataFrame({"feature": names, "importance": importances}).sort_values(
            "importance", ascending=False
        )
    except Exception:
        out.attrs["feature_importance"] = pd.DataFrame()
    return out


def fit_calibrated_ace_classifier(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    estimators: int,
) -> pd.DataFrame:
    """E1: direct P(actual MalliScore >= ACE_CUTOFF) with isotonic calibration.

    Temporal split inside train: fit on the earliest 80% of outings, calibrate
    isotonic on the most recent 20%. The test season never touches fitting or
    calibration, so test-set reliability/Brier are honest.
    """
    ordered = train.sort_values("game_date").reset_index(drop=True)
    split = int(len(ordered) * 0.80)
    fit_slice = ordered.iloc[:split]
    calib_slice = ordered.iloc[split:]

    pre = make_preprocessor(feature_cols, categorical_cols)
    model = Pipeline(
        [
            ("preprocess", pre),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=estimators,
                    min_samples_leaf=8,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    y_fit = fit_slice["actual_malli_score"].ge(ACE_CUTOFF).astype(int)
    model.fit(fit_slice[feature_cols], y_fit)

    calib_raw = model.predict_proba(calib_slice[feature_cols])[:, 1]
    y_calib = calib_slice["actual_malli_score"].ge(ACE_CUTOFF).astype(int)
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(calib_raw, y_calib)

    out = test.copy()
    raw = model.predict_proba(test[feature_cols])[:, 1]
    out["p_ace_raw"] = raw
    out["p_ace"] = calibrator.predict(raw)
    out.attrs["ace_classifier_meta"] = {
        "fit_rows": int(len(fit_slice)),
        "calib_rows": int(len(calib_slice)),
        "fit_ace_rate": float(y_fit.mean()),
        "calib_ace_rate": float(y_calib.mean()),
    }
    return out


def _aligned_class_probabilities(
    probabilities: np.ndarray,
    model_classes: Iterable[object],
    desired_classes: Iterable[str] = REGIME_CLASSES,
) -> np.ndarray:
    positions = {str(label): i for i, label in enumerate(model_classes)}
    return np.column_stack(
        [
            probabilities[:, positions[label]]
            if label in positions
            else np.zeros(len(probabilities), dtype=float)
            for label in desired_classes
        ]
    )


def train_calibrated_regime_classifier(
    train: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    estimators: int,
) -> tuple[RegimeProbabilityBundle, dict[str, float | int]]:
    """Fit a leakage-safe multiclass model and temporal probability calibrator."""
    ordered = train.sort_values("game_date").reset_index(drop=True)
    split = int(len(ordered) * 0.80)
    fit_slice = ordered.iloc[:split].copy()
    calibration_slice = ordered.iloc[split:].copy()

    model = Pipeline(
        [
            ("preprocess", make_preprocessor(feature_cols, categorical_cols)),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=estimators,
                    min_samples_leaf=8,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(fit_slice[feature_cols], fit_slice["actual_regime"])

    calibration_raw = model.predict_proba(calibration_slice[feature_cols])
    calibration_raw = _aligned_class_probabilities(
        calibration_raw,
        model.named_steps["model"].classes_,
    )
    probability_calibrator = LogisticRegression(
        max_iter=1_000,
        random_state=42,
    )
    probability_calibrator.fit(
        np.log(np.clip(calibration_raw, 1e-6, 1.0)),
        calibration_slice["actual_regime"],
    )

    metadata: dict[str, float | int] = {
        "fit_rows": int(len(fit_slice)),
        "calibration_rows": int(len(calibration_slice)),
        **{
            f"fit_{regime}_rate": float(fit_slice["actual_regime"].eq(regime).mean())
            for regime in REGIME_CLASSES
        },
        **{
            f"calibration_{regime}_rate": float(calibration_slice["actual_regime"].eq(regime).mean())
            for regime in REGIME_CLASSES
        },
    }
    return RegimeProbabilityBundle(model=model, calibrator=probability_calibrator), metadata


def apply_calibrated_regime_classifier(
    bundle: RegimeProbabilityBundle,
    frame: pd.DataFrame,
    feature_cols: list[str],
    *,
    prefix: str = "regime",
) -> pd.DataFrame:
    test_raw = bundle.model.predict_proba(frame[feature_cols])
    test_raw = _aligned_class_probabilities(
        test_raw,
        bundle.model.named_steps["model"].classes_,
    )
    calibrated = bundle.calibrator.predict_proba(
        np.log(np.clip(test_raw, 1e-6, 1.0))
    )
    calibrated = _aligned_class_probabilities(
        calibrated,
        bundle.calibrator.classes_,
    )

    out = frame.copy()
    for i, regime in enumerate(REGIME_CLASSES):
        out[f"{prefix}_p_{regime}_raw"] = test_raw[:, i]
        out[f"{prefix}_p_{regime}"] = calibrated[:, i]
    return out


def fit_calibrated_regime_classifier(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    estimators: int,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Predict calibrated bust/normal/ace probabilities from pregame data."""
    bundle, metadata = train_calibrated_regime_classifier(
        train,
        feature_cols,
        categorical_cols,
        estimators,
    )
    out = apply_calibrated_regime_classifier(bundle, test, feature_cols)
    return out, metadata


def binary_reliability_table(
    frame: pd.DataFrame,
    probability_col: str,
    positive_regime: str,
    *,
    bins: int = 8,
) -> pd.DataFrame:
    data = frame.dropna(subset=[probability_col, "actual_regime"]).copy()
    if data.empty:
        return pd.DataFrame()
    data["positive"] = data["actual_regime"].eq(positive_regime).astype(int)
    data["bin"] = pd.cut(
        data[probability_col],
        bins=np.linspace(0.0, 1.0, bins + 1),
        include_lowest=True,
    )
    return (
        data.groupby("bin", observed=True)
        .agg(
            n=("positive", "size"),
            mean_predicted=(probability_col, "mean"),
            observed_rate=("positive", "mean"),
        )
        .reset_index()
    )


def regime_classifier_diagnostics(frame: pd.DataFrame) -> dict[str, float | int]:
    data = frame.dropna(
        subset=["actual_regime", *[f"regime_p_{regime}" for regime in REGIME_CLASSES]]
    ).copy()
    probabilities = data[[f"regime_p_{regime}" for regime in REGIME_CLASSES]].to_numpy(dtype=float)
    actual = data["actual_regime"].astype(str)
    one_hot = np.column_stack([actual.eq(regime).astype(float) for regime in REGIME_CLASSES])
    base_probabilities = one_hot.mean(axis=0)
    predicted = np.asarray(REGIME_CLASSES)[np.argmax(probabilities, axis=1)]

    diagnostics: dict[str, float | int] = {
        "test_rows": int(len(data)),
        "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "base_rate_multiclass_brier": float(
            np.mean(np.sum((base_probabilities - one_hot) ** 2, axis=1))
        ),
        # Keep the probability columns in REGIME_CLASSES order. sklearn's
        # string-label handling sorts labels alphabetically, which can silently
        # misalign these columns and report a false log-loss.
        "multiclass_log_loss": float(
            -np.mean(
                np.sum(
                    one_hot * np.log(np.clip(probabilities, 1e-15, 1.0)),
                    axis=1,
                )
            )
        ),
        "argmax_accuracy": float(np.mean(predicted == actual.to_numpy())),
    }
    for regime in REGIME_CLASSES:
        binary_actual = actual.eq(regime).astype(int)
        probability = data[f"regime_p_{regime}"]
        diagnostics[f"actual_{regime}_rate"] = float(binary_actual.mean())
        diagnostics[f"brier_{regime}"] = float(brier_score_loss(binary_actual, probability))
        diagnostics[f"average_precision_{regime}"] = float(
            average_precision_score(binary_actual, probability)
        )
    return diagnostics


def conviction_call_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for regime in REGIME_CLASSES:
        calls = frame[frame["conviction_regime"].eq(regime)].copy()
        rows.append(
            {
                "conviction_regime": regime,
                "calls": int(len(calls)),
                "coverage": float(len(calls) / len(frame)) if len(frame) else np.nan,
                "actual_regime_hit_rate": float(calls["actual_regime"].eq(regime).mean()) if len(calls) else np.nan,
                "actual_ace_rate": float(calls["actual_regime"].eq("ace").mean()) if len(calls) else np.nan,
                "actual_bust_rate": float(calls["actual_regime"].eq("bust").mean()) if len(calls) else np.nan,
                "actual_malli_mean": float(calls["actual_malli_score"].mean()) if len(calls) else np.nan,
                "projected_malli_mean": float(calls["conviction_projected_malli_score"].mean()) if len(calls) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def regime_monthly_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Audit regime probabilities and conviction calls by calendar month."""
    data = frame.dropna(
        subset=[
            "game_date",
            "actual_regime",
            "regime_p_ace",
            "regime_p_bust",
            "conviction_regime",
        ]
    ).copy()
    data["month"] = pd.to_datetime(data["game_date"]).dt.to_period("M").astype(str)
    rows: list[dict[str, object]] = []
    for month, group in data.groupby("month", sort=True):
        ace_calls = group[group["conviction_regime"].eq("ace")]
        bust_calls = group[group["conviction_regime"].eq("bust")]
        rows.append(
            {
                "month": month,
                "rows": int(len(group)),
                "actual_ace_rate": float(group["actual_regime"].eq("ace").mean()),
                "mean_p_ace": float(group["regime_p_ace"].mean()),
                "ace_calls": int(len(ace_calls)),
                "ace_call_coverage": float(len(ace_calls) / len(group)),
                "ace_call_hit_rate": float(
                    ace_calls["actual_regime"].eq("ace").mean()
                )
                if len(ace_calls)
                else np.nan,
                "ace_call_bust_rate": float(
                    ace_calls["actual_regime"].eq("bust").mean()
                )
                if len(ace_calls)
                else np.nan,
                "ace_call_actual_malli_mean": float(
                    ace_calls["actual_malli_score"].mean()
                )
                if len(ace_calls)
                else np.nan,
                "actual_bust_rate": float(group["actual_regime"].eq("bust").mean()),
                "mean_p_bust": float(group["regime_p_bust"].mean()),
                "bust_calls": int(len(bust_calls)),
                "bust_call_hit_rate": float(
                    bust_calls["actual_regime"].eq("bust").mean()
                )
                if len(bust_calls)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def regime_scenario_component_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Describe the coherent component line learned for each outcome regime."""
    rows: list[dict[str, object]] = []
    for regime in REGIME_CLASSES:
        row: dict[str, object] = {
            "scenario_regime": regime,
            "projected_malli_score": float(
                frame[f"regime_{regime}_malli_score"].mean()
            ),
        }
        for target in COUNT_TARGETS:
            row[target] = float(frame[f"regime_{regime}_pred_{target}"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def editorial_call_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for call in ("ace", "matchup_upside", "fade", "none"):
        group = frame[frame["editorial_call"].eq(call)]
        rows.append(
            {
                "editorial_call": call,
                "calls": int(len(group)),
                "coverage": float(len(group) / len(frame)) if len(frame) else np.nan,
                "actual_malli_mean": float(group["actual_malli_score"].mean()) if len(group) else np.nan,
                "actual_ace_rate": float(group["actual_regime"].eq("ace").mean()) if len(group) else np.nan,
                "actual_bust_rate": float(group["actual_regime"].eq("bust").mean()) if len(group) else np.nan,
                "mean_p_ace": float(group["regime_p_ace"].mean()) if len(group) else np.nan,
                "mean_p_bust": float(group["regime_p_bust"].mean()) if len(group) else np.nan,
                "mean_context_ace_lift": float(group["context_ace_lift"].mean()) if len(group) else np.nan,
                "mean_context_bust_lift": float(group["context_bust_lift"].mean()) if len(group) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def editorial_policy_table() -> pd.DataFrame:
    """Persist the decision thresholds so each research run is reproducible."""
    return pd.DataFrame(
        [
            {
                "editorial_call": "ace",
                "rule": (
                    f"p_ace >= {REGIME_ACE_MIN_PROBABILITY:.2f} and "
                    f"p_bust <= {REGIME_ACE_MAX_BUST_PROBABILITY:.2f}"
                ),
            },
            {
                "editorial_call": "matchup_upside",
                "rule": (
                    f"p_ace >= {MATCHUP_UPSIDE_MIN_ACE_PROBABILITY:.2f}, "
                    f"pitcher-only p_ace < "
                    f"{MATCHUP_UPSIDE_MAX_BASELINE_ACE_PROBABILITY:.2f}, "
                    f"context ace lift >= {MATCHUP_UPSIDE_MIN_CONTEXT_LIFT:.2f}, "
                    f"and p_bust <= {MATCHUP_UPSIDE_MAX_BUST_PROBABILITY:.2f}"
                ),
            },
            {
                "editorial_call": "fade",
                "rule": (
                    "not ace or matchup_upside, "
                    f"p_ace <= {FADE_MAX_ACE_PROBABILITY:.2f}, and "
                    f"(p_bust >= {FADE_MIN_BUST_PROBABILITY:.2f} or "
                    f"(p_bust >= {FADE_CONTEXT_MIN_BUST_PROBABILITY:.2f} "
                    "and context bust lift >= "
                    f"{FADE_MIN_CONTEXT_BUST_LIFT:.2f}))"
                ),
            },
        ]
    )


def editorial_monthly_summary(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["month"] = pd.to_datetime(data["game_date"]).dt.to_period("M").astype(str)
    rows: list[dict[str, object]] = []
    for (month, call), group in data.groupby(
        ["month", "editorial_call"],
        observed=True,
    ):
        if call == "none":
            continue
        rows.append(
            {
                "month": month,
                "editorial_call": call,
                "calls": int(len(group)),
                "actual_malli_mean": float(group["actual_malli_score"].mean()),
                "actual_ace_rate": float(group["actual_regime"].eq("ace").mean()),
                "actual_bust_rate": float(group["actual_regime"].eq("bust").mean()),
                "mean_p_ace": float(group["regime_p_ace"].mean()),
                "mean_p_bust": float(group["regime_p_bust"].mean()),
            }
        )
    return pd.DataFrame(rows)


def editorial_lift_validation(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.dropna(
        subset=["context_ace_lift", "actual_regime", "regime_p_ace"]
    ).copy()
    data["lift_bucket"] = pd.qcut(
        data["context_ace_lift"],
        q=10,
        duplicates="drop",
    )
    data["actual_ace"] = data["actual_regime"].eq("ace").astype(int)
    return (
        data.groupby("lift_bucket", observed=True)
        .agg(
            rows=("actual_ace", "size"),
            mean_context_ace_lift=("context_ace_lift", "mean"),
            mean_p_ace=("regime_p_ace", "mean"),
            actual_ace_rate=("actual_ace", "mean"),
            actual_malli_mean=("actual_malli_score", "mean"),
        )
        .reset_index()
    )


def regime_bravery_curve(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for ace_min in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        for bust_max in (0.10, 0.15, 0.20, 0.25):
            calls = frame[
                frame["regime_p_ace"].ge(ace_min)
                & frame["regime_p_bust"].le(bust_max)
            ]
            rows.append(
                {
                    "ace_min_probability": ace_min,
                    "bust_max_probability": bust_max,
                    "calls": int(len(calls)),
                    "coverage": float(len(calls) / len(frame)) if len(frame) else np.nan,
                    "actual_ace_rate": float(calls["actual_regime"].eq("ace").mean()) if len(calls) else np.nan,
                    "actual_bust_rate": float(calls["actual_regime"].eq("bust").mean()) if len(calls) else np.nan,
                    "actual_malli_mean": float(calls["actual_malli_score"].mean()) if len(calls) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def reliability_table(frame: pd.DataFrame, prob_col: str, actual_col: str = "actual_malli_score", bins: int = 10) -> pd.DataFrame:
    data = frame.dropna(subset=[prob_col, actual_col]).copy()
    data["is_ace"] = data[actual_col].ge(ACE_CUTOFF).astype(int)
    data["bin"] = pd.cut(data[prob_col], bins=np.linspace(0, data[prob_col].max() + 1e-9, bins + 1), include_lowest=True)
    rows = []
    for interval, grp in data.groupby("bin", observed=True):
        if grp.empty:
            continue
        rows.append(
            {
                "bin": str(interval),
                "n": int(len(grp)),
                "mean_predicted": float(grp[prob_col].mean()),
                "observed_ace_rate": float(grp["is_ace"].mean()),
            }
        )
    return pd.DataFrame(rows)


def daily_topk_metrics(frame: pd.DataFrame, score_cols: list[str], *, k: int = 3, bust_cutoff: float = 30.0) -> pd.DataFrame:
    """E3 protocol: per-day top-k picks per ranker, vs an oracle that picks the
    best-actual k. missed_ace_rate = share of actual aces outside the ranker's
    top 30% that day. regret_vs_oracle = oracle top-k actual mean minus the
    ranker's, averaged per day.
    """
    base = frame.dropna(subset=["actual_malli_score"])
    oracle = base.sort_values("actual_malli_score", ascending=False).groupby("game_date", sort=False).head(k)
    oracle_day_mean = oracle.groupby("game_date")["actual_malli_score"].mean()
    rows = [
        {
            "score_col": "oracle_best_actual",
            "days": int(oracle["game_date"].nunique()),
            "picks": int(len(oracle)),
            f"top{k}_ace_rate": float(oracle["actual_malli_score"].ge(ACE_CUTOFF).mean()),
            f"top{k}_actual_mean": float(oracle["actual_malli_score"].mean()),
            f"top{k}_bust_rate": float(oracle["actual_malli_score"].lt(bust_cutoff).mean()),
            "missed_ace_rate": 0.0,
            "regret_vs_oracle": 0.0,
        }
    ]
    for col in score_cols:
        if col not in frame.columns:
            continue
        data = frame.dropna(subset=[col, "actual_malli_score"]).copy()
        picks = data.sort_values(col, ascending=False).groupby("game_date", sort=False).head(k)
        pick_day_mean = picks.groupby("game_date")["actual_malli_score"].mean()
        regret = float((oracle_day_mean - pick_day_mean).dropna().mean())
        data["day_rank_pct"] = data.groupby("game_date")[col].rank(pct=True, ascending=False)
        aces = data[data["actual_malli_score"].ge(ACE_CUTOFF)]
        missed = float(aces["day_rank_pct"].gt(0.30).mean()) if len(aces) else np.nan
        rows.append(
            {
                "score_col": col,
                "days": int(picks["game_date"].nunique()),
                "picks": int(len(picks)),
                f"top{k}_ace_rate": float(picks["actual_malli_score"].ge(ACE_CUTOFF).mean()),
                f"top{k}_actual_mean": float(picks["actual_malli_score"].mean()),
                f"top{k}_bust_rate": float(picks["actual_malli_score"].lt(bust_cutoff).mean()),
                "missed_ace_rate": missed,
                "regret_vs_oracle": regret,
            }
        )
    return pd.DataFrame(rows)


QR_ALPHAS = (0.2, 0.5, 0.8)
QR_COMPONENT_TARGETS = list(UPSIDE_COMPONENT_QUANTILES.keys())


def train_quantile_component_models(
    train: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
) -> dict[tuple[str, float], Pipeline]:
    """E2: true quantile-loss models per component at alpha 0.2 / 0.5 / 0.8."""
    models: dict[tuple[str, float], Pipeline] = {}
    pre = make_preprocessor(feature_cols, categorical_cols)
    for target in QR_COMPONENT_TARGETS:
        clean = train.dropna(subset=[target]).copy()
        for alpha in QR_ALPHAS:
            model = Pipeline(
                [
                    ("preprocess", pre),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            loss="quantile",
                            quantile=alpha,
                            max_iter=300,
                            min_samples_leaf=40,
                            learning_rate=0.06,
                            random_state=42,
                        ),
                    ),
                ]
            )
            model.fit(clean[feature_cols], clean[target])
            models[(target, alpha)] = model
    return models


def predict_quantile_components(
    frame: pd.DataFrame,
    feature_cols: list[str],
    models: dict[tuple[str, float], Pipeline],
) -> pd.DataFrame:
    """Adds q20/q50/q80 component predictions (crossing-fixed) plus composed scores.

    - `qr_median_projected_malli_score`: MalliScore from q50 components.
    - `qr_upside_projected_malli_score`: q80 for favorable components
      (UPSIDE_COMPONENT_QUANTILES > 0.5), q20 for damage components.
    """
    out = frame.copy()
    for target in QR_COMPONENT_TARGETS:
        preds = np.sort(
            np.vstack([models[(target, alpha)].predict(frame[feature_cols]) for alpha in QR_ALPHAS]),
            axis=0,
        )
        for i, alpha in enumerate(QR_ALPHAS):
            out[f"q{int(alpha * 100)}_pred_{target}"] = _clean_projected_component(target, preds[i])
        favorable = UPSIDE_COMPONENT_QUANTILES.get(target, 0.5) > 0.5
        out[f"qr_upside_pred_{target}"] = out[f"q80_pred_{target}"] if favorable else out[f"q20_pred_{target}"]
        out[f"qr_median_pred_{target}"] = out[f"q50_pred_{target}"]
    median_scores = []
    upside_scores = []
    for _, row in out.iterrows():
        median_scores.append(_score_projected_components(row, "qr_median_pred")[0])
        upside_scores.append(_score_projected_components(row, "qr_upside_pred")[0])
    out["qr_median_projected_malli_score"] = median_scores
    out["qr_upside_projected_malli_score"] = upside_scores
    return out


def quantile_coverage_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Empirical coverage per component: fraction of actuals <= predicted quantile.

    Gate: coverage within +/- 5 points of nominal (0.2 / 0.5 / 0.8).
    """
    rows = []
    for target in QR_COMPONENT_TARGETS:
        data = frame.dropna(subset=[target])
        if data.empty:
            continue
        row: dict[str, object] = {"target": target, "n": int(len(data))}
        worst_gap = 0.0
        for alpha in QR_ALPHAS:
            col = f"q{int(alpha * 100)}_pred_{target}"
            coverage = float(data[target].le(data[col]).mean())
            row[f"coverage_q{int(alpha * 100)}"] = coverage
            worst_gap = max(worst_gap, abs(coverage - alpha))
        row["worst_gap"] = worst_gap
        row["pass"] = worst_gap <= 0.05
        rows.append(row)
    return pd.DataFrame(rows)


def fit_component_model(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str], categorical_cols: list[str], estimators: int) -> pd.DataFrame:
    models = train_component_models(train, feature_cols, categorical_cols, estimators)
    return predict_components(test, feature_cols, models, calibration_reference=train)


def train_component_models(
    train: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    estimators: int,
    feature_routes: dict[str, list[str]] | None = None,
) -> dict[str, Pipeline]:
    models: dict[str, Pipeline] = {}
    for target in ["outs", "pitches", "strikeouts", "walks", "hits", "home_runs", "earned_runs", "swstr_pct", "called_strike_pct", "chase_pct", "xwoba_allowed"]:
        target_features = (
            feature_routes.get(target, feature_cols)
            if feature_routes is not None
            else feature_cols
        )
        target_categorical = [
            c for c in categorical_cols if c in target_features
        ]
        pre = make_preprocessor(target_features, target_categorical)
        clean = train.dropna(subset=[target]).copy()
        model = Pipeline(
            [
                ("preprocess", pre),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=max(100, estimators // 2),
                        min_samples_leaf=10,
                        max_features="sqrt",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        model.fit(clean[target_features], clean[target])
        model._malli_feature_cols = target_features
        model._malli_categorical_cols = target_categorical
        models[target] = model
    return models


def train_regime_component_models(
    train: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    estimators: int,
    feature_routes: dict[str, list[str]] | None = None,
) -> tuple[dict[str, Pipeline], list[str], list[str]]:
    """Train component models conditioned on a hypothetical outing regime."""
    scenario_feature_cols = [*feature_cols, "scenario_regime"]
    scenario_categorical_cols = [*categorical_cols, "scenario_regime"]
    scenario_train = train.copy()
    scenario_train["scenario_regime"] = scenario_train["actual_regime"]
    scenario_routes = None
    if feature_routes is not None:
        scenario_routes = {
            target: [*columns, "scenario_regime"]
            for target, columns in feature_routes.items()
        }
    models = train_component_models(
        scenario_train,
        scenario_feature_cols,
        scenario_categorical_cols,
        estimators,
        scenario_routes,
    )
    return models, scenario_feature_cols, scenario_categorical_cols


def add_regime_component_scenarios(
    test: pd.DataFrame,
    models: dict[str, Pipeline],
    scenario_feature_cols: list[str],
) -> pd.DataFrame:
    out = test.copy()
    scenario_scores: dict[str, list[float]] = {}

    for regime in REGIME_CLASSES:
        scenario_rows = out.copy()
        scenario_rows["scenario_regime"] = regime
        matrix = np.column_stack(
            [
                models[target].predict(
                    scenario_rows[
                        getattr(
                            models[target],
                            "_malli_feature_cols",
                            scenario_feature_cols,
                        )
                    ]
                )
                for target in COUNT_TARGETS
            ]
        )
        matrix = _clean_joint_component_scenarios(matrix)
        for target_index, target in enumerate(COUNT_TARGETS):
            out[f"regime_{regime}_pred_{target}"] = matrix[:, target_index]
        scenario_scores[regime] = _score_joint_component_scenarios(matrix).tolist()
        out[f"regime_{regime}_malli_score"] = scenario_scores[regime]

    ace_call = (
        out["regime_p_ace"].ge(REGIME_ACE_MIN_PROBABILITY)
        & out["regime_p_bust"].le(REGIME_ACE_MAX_BUST_PROBABILITY)
    )
    bust_call = (
        out["regime_p_bust"].ge(REGIME_BUST_MIN_PROBABILITY)
        & out["regime_p_ace"].le(REGIME_BUST_MAX_ACE_PROBABILITY)
    )
    out["conviction_regime"] = np.select(
        [ace_call, bust_call],
        ["ace", "bust"],
        default="normal",
    )
    out["conviction_reason"] = np.select(
        [ace_call, bust_call],
        [
            "ace probability clears threshold with controlled bust risk",
            "bust probability clears threshold with limited ace upside",
        ],
        default="normal outcome remains the responsible call",
    )
    out["conviction_projected_malli_score"] = np.select(
        [
            out["conviction_regime"].eq("ace"),
            out["conviction_regime"].eq("bust"),
        ],
        [
            out["regime_ace_malli_score"],
            out["regime_bust_malli_score"],
        ],
        default=out["regime_normal_malli_score"],
    )
    # These are conditional scenario lines, not unconditional expected values.
    # Keep the legacy research names above for run-to-run compatibility.
    out["conviction_scenario_malli_score"] = out[
        "conviction_projected_malli_score"
    ]
    for target in COUNT_TARGETS:
        out[f"conviction_pred_{target}"] = np.select(
            [
                out["conviction_regime"].eq("ace"),
                out["conviction_regime"].eq("bust"),
            ],
            [
                out[f"regime_ace_pred_{target}"],
                out[f"regime_bust_pred_{target}"],
            ],
            default=out[f"regime_normal_pred_{target}"],
        )
        out[f"conviction_scenario_{target}"] = out[f"conviction_pred_{target}"]
    return out


def add_regime_expected_projection(frame: pd.DataFrame) -> pd.DataFrame:
    """Combine conditional scenarios without pretending one tail is certain."""
    out = frame.copy()
    for target in COUNT_TARGETS:
        values = sum(
            out[f"regime_p_{regime}"] * out[f"regime_{regime}_pred_{target}"]
            for regime in REGIME_CLASSES
        )
        out[f"regime_expected_pred_{target}"] = _clean_projected_component(
            target,
            values.to_numpy(),
        )

    out["regime_expected_malli_score"] = sum(
        out[f"regime_p_{regime}"] * out[f"regime_{regime}_malli_score"]
        for regime in REGIME_CLASSES
    )
    out["regime_weighted_line_malli_score"] = [
        _score_projected_components(row, "regime_expected_pred")[0]
        for _, row in out.iterrows()
    ]
    return out


def _neutralize_numeric_features(
    frame: pd.DataFrame,
    reference: pd.DataFrame,
    columns: Iterable[str],
) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        if col not in out.columns or col not in reference.columns:
            continue
        median = pd.to_numeric(reference[col], errors="coerce").median()
        if pd.notna(median):
            out[col] = float(median)
    return out


def _neutral_opponent_frame(
    frame: pd.DataFrame,
    reference: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    raw_opponent = [c for c in feature_cols if c.startswith("opp_allowed_")]
    out = _neutralize_numeric_features(frame, reference, raw_opponent)
    add_divergence_features(out)
    remaining = [
        c
        for c in feature_cols
        if c.startswith("div_opp_") or c.startswith("edge_")
    ]
    return _neutralize_numeric_features(out, reference, remaining)


def _neutral_park_frame(
    frame: pd.DataFrame,
    reference: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    return _neutralize_numeric_features(
        frame,
        reference,
        [c for c in feature_cols if c.startswith("park_")],
    )


def _season_form_frame(frame: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Remove the short-form overlay while retaining the pitcher's season skill."""
    out = frame.copy()
    for col in feature_cols:
        if not col.startswith("pitcher_"):
            continue
        if col.endswith("_roll3") or col.endswith("_roll5"):
            stem = col.rsplit("_roll", 1)[0]
            season_col = f"{stem}_season_to_date"
            if season_col in out.columns:
                out[col] = out[season_col]
        elif col.endswith("_form_blend"):
            season_col = col.removesuffix("_form_blend") + "_season_to_date"
            if season_col in out.columns:
                out[col] = out[season_col]
    if "recent_form_weight" in out.columns:
        out["recent_form_weight"] = 0.0
    for axis in ("dominance", "command", "damage_control", "workload", "velocity"):
        form_col = f"compact_pitcher_{axis}_form"
        season_col = f"compact_pitcher_{axis}_season"
        if form_col in out.columns and season_col in out.columns:
            out[form_col] = out[season_col]
    add_divergence_features(out)
    return out


def editorial_feature_sets(feature_cols: list[str]) -> tuple[list[str], list[str]]:
    """Nested feature sets: pitcher baseline -> opponent context -> full park context."""
    park_features = {
        c
        for c in feature_cols
        if c.startswith("park_") or c.startswith("compact_park_")
    }
    opponent_features = {
        c
        for c in feature_cols
        if c.startswith("opp_allowed_")
        or c.startswith("lineup_")
        or c.startswith("compact_opponent_")
        or c.startswith("compact_lineup_")
        or c == "compact_workload_matchup"
        or c.startswith("div_opp_")
        or c.startswith("edge_")
    }
    pitcher_baseline = [
        c for c in feature_cols if c not in park_features and c not in opponent_features
    ]
    opponent_context = [c for c in feature_cols if c not in park_features]
    return pitcher_baseline, opponent_context


def add_editorial_counterfactuals(
    frame: pd.DataFrame,
    full_bundle: RegimeProbabilityBundle,
    full_feature_cols: list[str],
    baseline_bundle: RegimeProbabilityBundle,
    baseline_feature_cols: list[str],
    opponent_bundle: RegimeProbabilityBundle,
    opponent_feature_cols: list[str],
) -> pd.DataFrame:
    """Measure opponent, park, and recent-form effects in probability points.

    Matchup and park effects come from nested models rather than mutating tree
    inputs to synthetic median values:

    pitcher baseline -> add opponent -> add park.
    """
    out = frame.copy()
    pitcher_baseline = apply_calibrated_regime_classifier(
        baseline_bundle,
        out,
        baseline_feature_cols,
        prefix="pitcher_baseline",
    )
    opponent_context = apply_calibrated_regime_classifier(
        opponent_bundle,
        out,
        opponent_feature_cols,
        prefix="opponent_context",
    )
    season_form = apply_calibrated_regime_classifier(
        full_bundle,
        _season_form_frame(out, full_feature_cols),
        full_feature_cols,
        prefix="season_form",
    )
    for prefix, predicted in {
        "pitcher_baseline": pitcher_baseline,
        "opponent_context": opponent_context,
        "season_form": season_form,
    }.items():
        for regime in REGIME_CLASSES:
            out[f"{prefix}_p_{regime}"] = predicted[f"{prefix}_p_{regime}"].to_numpy()

    for regime in ("ace", "bust"):
        out[f"matchup_{regime}_lift"] = (
            out[f"opponent_context_p_{regime}"]
            - out[f"pitcher_baseline_p_{regime}"]
        )
        out[f"park_{regime}_lift"] = (
            out[f"regime_p_{regime}"] - out[f"opponent_context_p_{regime}"]
        )
        out[f"recent_form_{regime}_lift"] = (
            out[f"regime_p_{regime}"] - out[f"season_form_p_{regime}"]
        )
        out[f"context_{regime}_lift"] = (
            out[f"regime_p_{regime}"] - out[f"pitcher_baseline_p_{regime}"]
        )

    ace_call = (
        out["regime_p_ace"].ge(REGIME_ACE_MIN_PROBABILITY)
        & out["regime_p_bust"].le(REGIME_ACE_MAX_BUST_PROBABILITY)
    )
    matchup_upside_call = (
        ~ace_call
        & out["regime_p_ace"].ge(MATCHUP_UPSIDE_MIN_ACE_PROBABILITY)
        & out["context_ace_lift"].ge(MATCHUP_UPSIDE_MIN_CONTEXT_LIFT)
        & out["regime_p_bust"].le(MATCHUP_UPSIDE_MAX_BUST_PROBABILITY)
        & out["pitcher_baseline_p_ace"].lt(
            MATCHUP_UPSIDE_MAX_BASELINE_ACE_PROBABILITY
        )
    )
    fade_call = (
        ~ace_call
        & ~matchup_upside_call
        & out["regime_p_ace"].le(FADE_MAX_ACE_PROBABILITY)
        & (
            out["regime_p_bust"].ge(FADE_MIN_BUST_PROBABILITY)
            | (
                out["regime_p_bust"].ge(
                    FADE_CONTEXT_MIN_BUST_PROBABILITY
                )
                & out["context_bust_lift"].ge(
                    FADE_MIN_CONTEXT_BUST_LIFT
                )
            )
        )
    )
    out["editorial_call"] = np.select(
        [ace_call, matchup_upside_call, fade_call],
        ["ace", "matchup_upside", "fade"],
        default="none",
    )

    ace_driver_cols = {
        "matchup": "matchup_ace_lift",
        "park": "park_ace_lift",
        "recent_form": "recent_form_ace_lift",
    }
    bust_driver_cols = {
        "matchup": "matchup_bust_lift",
        "park": "park_bust_lift",
        "recent_form": "recent_form_bust_lift",
    }

    def primary_driver(row: pd.Series) -> str:
        drivers = bust_driver_cols if row["editorial_call"] == "fade" else ace_driver_cols
        return max(drivers, key=lambda label: float(row.get(drivers[label], 0.0)))

    out["editorial_primary_driver"] = out.apply(primary_driver, axis=1)
    out["editorial_reason"] = out.apply(
        lambda row: (
            f"{row['editorial_call']} call led by {row['editorial_primary_driver']} "
            f"(ace {row['regime_p_ace']:.1%}, bust {row['regime_p_bust']:.1%})"
            if row["editorial_call"] != "none"
            else "no controlled editorial edge"
        ),
        axis=1,
    )
    return out


def predict_regimes_rolling_origin(
    historical_train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    estimators: int,
    *,
    editorial_layer: bool = False,
    component_feature_routes: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_dates = pd.to_datetime(test["game_date"])
    periods = sorted(test_dates.dt.to_period("M").unique())
    outputs: list[pd.DataFrame] = []
    fold_rows: list[dict[str, object]] = []
    baseline_feature_cols, opponent_feature_cols = editorial_feature_sets(feature_cols)
    baseline_categorical_cols = [
        c for c in categorical_cols if c in baseline_feature_cols
    ]
    opponent_categorical_cols = [
        c for c in categorical_cols if c in opponent_feature_cols
    ]

    for period in periods:
        month_start = period.start_time
        fold_mask = test_dates.dt.to_period("M").eq(period)
        prior_mask = test_dates.lt(month_start)
        fold_test = test.loc[fold_mask].copy()
        fold_train = pd.concat(
            [historical_train, test.loc[prior_mask]],
            ignore_index=True,
        ).sort_values("game_date")

        print(
            f"  regime fold {period}: train={len(fold_train):,}, "
            f"test={len(fold_test):,}, prior_2026={int(prior_mask.sum()):,}",
            flush=True,
        )
        bundle, metadata = train_calibrated_regime_classifier(
            fold_train,
            feature_cols,
            categorical_cols,
            estimators,
        )
        classified = apply_calibrated_regime_classifier(
            bundle,
            fold_test,
            feature_cols,
        )
        scenario_models, scenario_feature_cols, _ = train_regime_component_models(
            fold_train,
            feature_cols,
            categorical_cols,
            estimators,
            component_feature_routes,
        )
        fold_out = add_regime_component_scenarios(
            classified,
            scenario_models,
            scenario_feature_cols,
        )
        fold_out = add_regime_expected_projection(fold_out)
        if editorial_layer:
            baseline_bundle, _ = train_calibrated_regime_classifier(
                fold_train,
                baseline_feature_cols,
                baseline_categorical_cols,
                estimators,
            )
            opponent_bundle, _ = train_calibrated_regime_classifier(
                fold_train,
                opponent_feature_cols,
                opponent_categorical_cols,
                estimators,
            )
            fold_out = add_editorial_counterfactuals(
                fold_out,
                bundle,
                feature_cols,
                baseline_bundle,
                baseline_feature_cols,
                opponent_bundle,
                opponent_feature_cols,
            )
        outputs.append(fold_out)
        fold_rows.append(
            {
                "test_month": str(period),
                "train_rows": int(len(fold_train)),
                "prior_test_season_rows": int(prior_mask.sum()),
                "test_rows": int(len(fold_test)),
                "train_last_date": str(pd.to_datetime(fold_train["game_date"]).max().date()),
                **metadata,
            }
        )

    combined = pd.concat(outputs, ignore_index=True)
    combined = combined.sort_values(["game_date", "game_pk", "pitcher"]).reset_index(drop=True)
    return combined, pd.DataFrame(fold_rows)


def predict_components_rolling_origin(
    historical_train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    estimators: int,
    *,
    ace_classifier: bool,
    feature_routes: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Pipeline], pd.DataFrame]:
    """Refit monthly using only outings completed before each test month."""
    test_dates = pd.to_datetime(test["game_date"])
    periods = sorted(test_dates.dt.to_period("M").unique())
    fold_predictions: list[pd.DataFrame] = []
    fold_rows: list[dict[str, object]] = []
    last_models: dict[str, Pipeline] = {}

    for period in periods:
        month_start = period.start_time
        fold_mask = test_dates.dt.to_period("M").eq(period)
        prior_mask = test_dates.lt(month_start)
        fold_test = test.loc[fold_mask].copy()
        fold_train = pd.concat(
            [historical_train, test.loc[prior_mask]],
            ignore_index=True,
        ).sort_values("game_date")

        print(
            f"  rolling fold {period}: train={len(fold_train):,}, "
            f"test={len(fold_test):,}, prior_2026={int(prior_mask.sum()):,}",
            flush=True,
        )
        last_models = train_component_models(
            fold_train,
            feature_cols,
            categorical_cols,
            estimators,
            feature_routes,
        )
        fold_out = predict_components(
            fold_test,
            feature_cols,
            last_models,
            calibration_reference=fold_train,
        )
        if ace_classifier:
            fold_out = fit_calibrated_ace_classifier(
                fold_train,
                fold_out,
                feature_cols,
                categorical_cols,
                estimators,
            )
        fold_predictions.append(fold_out)
        fold_rows.append(
            {
                "test_month": str(period),
                "train_rows": int(len(fold_train)),
                "prior_test_season_rows": int(prior_mask.sum()),
                "test_rows": int(len(fold_test)),
                "train_last_date": str(pd.to_datetime(fold_train["game_date"]).max().date()),
            }
        )

    combined = pd.concat(fold_predictions, ignore_index=True)
    combined = combined.sort_values(["game_date", "game_pk", "pitcher"]).reset_index(drop=True)
    return combined, last_models, pd.DataFrame(fold_rows)


def _component_ensemble_quantile(model: Pipeline, rows: pd.DataFrame, quantile: float) -> np.ndarray:
    transformed = model.named_steps["preprocess"].transform(rows)
    forest = model.named_steps["model"]
    tree_predictions = np.vstack([tree.predict(transformed) for tree in forest.estimators_])
    return np.quantile(tree_predictions, quantile, axis=0)


def _clean_projected_component(target: str, values: np.ndarray) -> np.ndarray:
    clean = np.asarray(values, dtype=float)
    if target in {"outs", "pitches"}:
        return np.maximum(clean, 1.0)
    if target in {"strikeouts", "walks", "hits", "home_runs", "earned_runs"}:
        return np.maximum(clean, 0.0)
    if target in {"swstr_pct", "called_strike_pct", "chase_pct"}:
        return np.clip(clean, 0.0, 100.0)
    if target == "xwoba_allowed":
        return np.clip(clean, 0.0, 1.0)
    return clean


def _reference_z(
    reference: pd.DataFrame | Mapping[str, Mapping[str, float | None]],
    frame: pd.DataFrame,
    col: str,
    invert: bool = False,
) -> pd.Series:
    if col not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    if isinstance(reference, pd.DataFrame):
        if col not in reference.columns:
            return pd.Series(0.0, index=frame.index)
        ref = pd.to_numeric(reference[col], errors="coerce")
        mu = ref.mean()
        sd = ref.std()
    else:
        stats = reference.get(col, {})
        mu = stats.get("mean")
        sd = stats.get("std")
        if mu is None or sd is None:
            return pd.Series(0.0, index=frame.index)
    if not math.isfinite(sd) or sd <= 1e-9:
        return pd.Series(0.0, index=frame.index)
    vals = (pd.to_numeric(frame[col], errors="coerce") - mu) / sd
    vals = vals.fillna(0.0).clip(-3.0, 3.0)
    return -vals if invert else vals


def add_upside_recalibration_signals(
    reference: pd.DataFrame | Mapping[str, Mapping[str, float | None]],
    frame: pd.DataFrame,
) -> pd.DataFrame:
    out = frame.copy()

    def z(col: str, invert: bool = False) -> pd.Series:
        return _reference_z(reference, out, col, invert=invert)

    out["opponent_whiff_boost"] = (
        0.45 * z("opp_allowed_k_rate_roll30")
        + 0.30 * z("opp_allowed_swstr_pct_roll30")
        + 0.25 * z("opp_allowed_chase_pct_roll30")
    ).clip(-3.0, 3.0)
    out["opponent_damage_risk"] = (
        0.45 * z("opp_allowed_xwoba_allowed_roll30")
        + 0.30 * z("opp_allowed_hr_rate_roll30")
        + 0.25 * z("opp_allowed_hit_rate_roll30")
    ).clip(-3.0, 3.0)
    out["pitcher_recent_form"] = (
        0.35 * z("div_pitcher_swstr_roll5_minus_roll10")
        + 0.25 * z("div_pitcher_k_rate_roll5_minus_roll10")
        + 0.20 * z("div_pitcher_chase_roll5_minus_roll10")
        + 0.20 * z("div_pitcher_xwoba_roll5_minus_roll10", invert=True)
    ).clip(-3.0, 3.0)
    out["pitcher_damage_risk"] = (
        0.40 * z("pitcher_xwoba_allowed_roll10")
        + 0.30 * z("pitcher_hr_rate_roll10")
        + 0.30 * z("pitcher_bb_rate_roll10")
    ).clip(-3.0, 3.0)
    out["workload_risk"] = (
        0.40 * z("pitcher_outs_roll10", invert=True)
        + 0.30 * z("team_starter_outs_roll30", invert=True)
        + 0.30 * z("div_pitcher_outs_roll5_minus_roll10", invert=True)
    ).clip(-3.0, 3.0)
    out["matchup_split_boost"] = (
        0.50 * z("div_opp_k_matchup_minus_overall")
        + 0.30 * z("div_opp_chase_matchup_minus_overall")
        + 0.20 * z("div_opp_xwoba_matchup_minus_overall", invert=True)
    ).clip(-3.0, 3.0)

    out["upside_support_signal"] = (
        0.35 * out["opponent_whiff_boost"]
        + 0.30 * out["pitcher_recent_form"]
        + 0.20 * out["matchup_split_boost"]
        - 0.15 * out["workload_risk"]
    ).clip(-3.0, 3.0)
    out["upside_risk_signal"] = (
        0.45 * out["opponent_damage_risk"]
        + 0.35 * out["pitcher_damage_risk"]
        + 0.20 * out["workload_risk"]
    ).clip(-3.0, 3.0)
    support_pos = out["upside_support_signal"].clip(lower=0.0)
    risk_pos = out["upside_risk_signal"].clip(lower=0.0)
    low_risk_helper = (-out["upside_risk_signal"]).clip(lower=0.0, upper=2.0)
    out["upside_trust"] = (
        0.45
        + 0.35 * support_pos
        + 0.10 * low_risk_helper
        - 0.25 * risk_pos
    ).clip(0.15, 1.0)
    out["good_upside_shot"] = (
        out["upside_trust"].ge(0.55)
        & out["upside_support_signal"].ge(0.15)
        & out["upside_risk_signal"].le(0.25)
    )
    out["reckless_upside_shot"] = (
        out["upside_trust"].le(0.38)
        | (out["upside_risk_signal"].ge(0.75) & out["upside_support_signal"].lt(0.35))
    )
    return out


def _score_projected_components(row: pd.Series, prefix: str = "pred") -> tuple[float, dict[str, float]]:
    projected = pd.Series(
        {
            "outs": row[f"{prefix}_outs"],
            "pitches": row[f"{prefix}_pitches"],
            "strikeouts": row[f"{prefix}_strikeouts"],
            "walks": row[f"{prefix}_walks"],
            "hits": row[f"{prefix}_hits"],
            "home_runs": row[f"{prefix}_home_runs"],
            "earned_runs": row[f"{prefix}_earned_runs"],
            "swstr_pct": row[f"{prefix}_swstr_pct"],
            "called_strike_pct": row[f"{prefix}_called_strike_pct"],
            "chase_pct": row[f"{prefix}_chase_pct"],
            "xwoba_allowed": row[f"{prefix}_xwoba_allowed"],
            "pred_outs": row[f"{prefix}_outs"],
            "pred_pitches": row[f"{prefix}_pitches"],
            "pred_strikeouts": row[f"{prefix}_strikeouts"],
            "pred_walks": row[f"{prefix}_walks"],
            "pred_hits": row[f"{prefix}_hits"],
            "pred_home_runs": row[f"{prefix}_home_runs"],
            "pred_earned_runs": row[f"{prefix}_earned_runs"],
            "pred_swstr_pct": row[f"{prefix}_swstr_pct"],
            "pred_called_strike_pct": row[f"{prefix}_called_strike_pct"],
            "pred_chase_pct": row[f"{prefix}_chase_pct"],
            "pred_xwoba_allowed": row[f"{prefix}_xwoba_allowed"],
        }
    )
    return malli_score_from_actual(projected), malliscore_v2(raw_metrics_from_projected_components(projected), default_league_norms())


def predict_components(
    test: pd.DataFrame,
    feature_cols: list[str],
    models: dict[str, Pipeline],
    calibration_reference: (
        pd.DataFrame
        | Mapping[str, Mapping[str, float | None]]
        | None
    ) = None,
) -> pd.DataFrame:
    out = test.copy()
    for target, model in models.items():
        target_features = getattr(model, "_malli_feature_cols", feature_cols)
        target_rows = test[target_features]
        base_values = model.predict(target_rows)
        upside_values = _component_ensemble_quantile(
            model,
            target_rows,
            UPSIDE_COMPONENT_QUANTILES.get(target, 0.5),
        )
        out[f"pred_{target}"] = _clean_projected_component(target, base_values)
        out[f"upside_pred_{target}"] = _clean_projected_component(target, upside_values)
    out = add_upside_recalibration_signals(calibration_reference if calibration_reference is not None else test, out)
    for target in COUNT_TARGETS:
        if f"pred_{target}" in out.columns and f"upside_pred_{target}" in out.columns:
            values = out[f"pred_{target}"] + out["upside_trust"] * (out[f"upside_pred_{target}"] - out[f"pred_{target}"])
            out[f"calibrated_upside_pred_{target}"] = _clean_projected_component(target, values.to_numpy())
    scores = []
    pillars = []
    upside_scores = []
    upside_pillars = []
    calibrated_upside_scores = []
    calibrated_upside_pillars = []
    for _, row in out.iterrows():
        score, pillar = _score_projected_components(row, "pred")
        upside_score, upside_pillar = _score_projected_components(row, "upside_pred")
        calibrated_upside_score, calibrated_upside_pillar = _score_projected_components(row, "calibrated_upside_pred")
        scores.append(score)
        pillars.append(pillar)
        upside_scores.append(upside_score)
        upside_pillars.append(upside_pillar)
        calibrated_upside_scores.append(calibrated_upside_score)
        calibrated_upside_pillars.append(calibrated_upside_pillar)
    out["component_projected_malli_score"] = scores
    out["upside_projected_malli_score"] = upside_scores
    out["calibrated_upside_projected_malli_score"] = calibrated_upside_scores
    for key, col in [
        ("dominance_score", "projected_dominance_score"),
        ("run_prevention_score", "projected_run_prevention_score"),
        ("core_score", "projected_core_score"),
        ("workload", "projected_workload"),
    ]:
        out[col] = [p[key] for p in pillars]
    for key, col in [
        ("dominance_score", "upside_dominance_score"),
        ("run_prevention_score", "upside_run_prevention_score"),
        ("core_score", "upside_core_score"),
        ("workload", "upside_workload"),
    ]:
        out[col] = [p[key] for p in upside_pillars]
    for key, col in [
        ("dominance_score", "calibrated_upside_dominance_score"),
        ("run_prevention_score", "calibrated_upside_run_prevention_score"),
        ("core_score", "calibrated_upside_core_score"),
        ("workload", "calibrated_upside_workload"),
    ]:
        out[col] = [p[key] for p in calibrated_upside_pillars]
    out["projected_whip"] = [
        (max(0, r["pred_hits"]) + max(0, r["pred_walks"])) / max(1, r["pred_outs"] / 3.0)
        for _, r in out.iterrows()
    ]
    out["upside_whip"] = [
        (max(0, r["upside_pred_hits"]) + max(0, r["upside_pred_walks"])) / max(1, r["upside_pred_outs"] / 3.0)
        for _, r in out.iterrows()
    ]
    out["calibrated_upside_whip"] = [
        (max(0, r["calibrated_upside_pred_hits"]) + max(0, r["calibrated_upside_pred_walks"])) / max(1, r["calibrated_upside_pred_outs"] / 3.0)
        for _, r in out.iterrows()
    ]
    return out


def _clean_joint_component_scenarios(values: np.ndarray) -> np.ndarray:
    """Keep simulated component lines physically plausible."""
    out = np.asarray(values, dtype=float).copy()
    positions = {target: i for i, target in enumerate(COUNT_TARGETS)}

    bounds = {
        "outs": (1.0, 27.0),
        "pitches": (30.0, 140.0),
        "strikeouts": (0.0, 20.0),
        "walks": (0.0, 10.0),
        "hits": (0.0, 20.0),
        "home_runs": (0.0, 8.0),
        "earned_runs": (0.0, 15.0),
        "swstr_pct": (0.0, 50.0),
        "called_strike_pct": (0.0, 45.0),
        "chase_pct": (0.0, 100.0),
        "xwoba_allowed": (0.0, 1.0),
    }
    for target, (low, high) in bounds.items():
        out[:, positions[target]] = np.clip(out[:, positions[target]], low, high)

    out[:, positions["strikeouts"]] = np.minimum(
        out[:, positions["strikeouts"]],
        out[:, positions["outs"]],
    )
    out[:, positions["home_runs"]] = np.minimum(
        out[:, positions["home_runs"]],
        out[:, positions["hits"]],
    )
    return out


def _score_joint_component_scenarios(values: np.ndarray) -> np.ndarray:
    scores = np.empty(len(values), dtype=float)
    for i, scenario in enumerate(values):
        row = pd.Series(dict(zip(COUNT_TARGETS, scenario, strict=True)))
        scores[i] = malli_score_from_actual(row)
    return scores


def fit_joint_residual_simulation(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    estimators: int,
    *,
    neighbors: int = 75,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """E4: attach honest, whole-outing residuals to projected component lines.

    Component quantiles failed because each stat was moved independently. This
    experiment keeps historical residual vectors intact, so strikeouts, damage,
    workload, and run prevention vary together as they did in real outings.
    """
    ordered = train.sort_values("game_date").reset_index(drop=True)
    split = int(len(ordered) * 0.80)
    fit_slice = ordered.iloc[:split].copy()
    residual_slice = ordered.iloc[split:].copy()

    residual_models = train_component_models(
        fit_slice,
        feature_cols,
        categorical_cols,
        min(estimators, 300),
    )
    residual_pred = residual_slice.copy()
    for target, model in residual_models.items():
        target_features = getattr(model, "_malli_feature_cols", feature_cols)
        residual_pred[f"pred_{target}"] = _clean_projected_component(
            target,
            model.predict(residual_slice[target_features]),
        )

    required = [*COUNT_TARGETS, *[f"pred_{target}" for target in COUNT_TARGETS]]
    residual_pred = residual_pred.dropna(subset=required).copy()
    if len(residual_pred) < 100:
        raise ValueError(f"Joint residual simulation needs at least 100 complete residual outings; found {len(residual_pred)}.")

    predicted_cols = [f"pred_{target}" for target in COUNT_TARGETS]
    residuals = (
        residual_pred[COUNT_TARGETS].to_numpy(dtype=float)
        - residual_pred[predicted_cols].to_numpy(dtype=float)
    )
    analog_matrix = residual_pred[predicted_cols].to_numpy(dtype=float)
    center = np.nanmean(analog_matrix, axis=0)
    scale = np.nanstd(analog_matrix, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, 1.0)
    analog_scaled = (analog_matrix - center) / scale

    n_neighbors = min(neighbors, len(residual_pred))
    neighbor_model = NearestNeighbors(n_neighbors=n_neighbors)
    neighbor_model.fit(analog_scaled)

    out = test.copy()
    test_base = out[predicted_cols].to_numpy(dtype=float)
    distances, indices = neighbor_model.kneighbors((test_base - center) / scale)

    score_p50: list[float] = []
    score_p80: list[float] = []
    score_p90: list[float] = []
    p_ace: list[float] = []
    p_bust: list[float] = []
    component_quantiles = {
        f"joint_residual_q{quantile}_{target}": []
        for quantile in (20, 50, 80)
        for target in COUNT_TARGETS
    }

    for row_index, neighbor_indices in enumerate(indices):
        scenarios = test_base[row_index] + residuals[neighbor_indices]
        scenarios = _clean_joint_component_scenarios(scenarios)
        scores = _score_joint_component_scenarios(scenarios)
        score_p50.append(float(np.quantile(scores, 0.50)))
        score_p80.append(float(np.quantile(scores, 0.80)))
        score_p90.append(float(np.quantile(scores, 0.90)))
        p_ace.append(float(np.mean(scores >= ACE_CUTOFF)))
        p_bust.append(float(np.mean(scores < 30.0)))
        for target_index, target in enumerate(COUNT_TARGETS):
            for quantile in (20, 50, 80):
                component_quantiles[f"joint_residual_q{quantile}_{target}"].append(
                    float(np.quantile(scenarios[:, target_index], quantile / 100.0))
                )

    out["joint_residual_malli_p50"] = score_p50
    out["joint_residual_malli_p80"] = score_p80
    out["joint_residual_malli_p90"] = score_p90
    out["joint_residual_p_ace"] = p_ace
    out["joint_residual_p_bust"] = p_bust
    out["joint_residual_neighbor_distance"] = distances.mean(axis=1)
    for col, values in component_quantiles.items():
        out[col] = values

    metadata: dict[str, float | int] = {
        "fit_rows": int(len(fit_slice)),
        "residual_slice_rows": int(len(residual_slice)),
        "complete_residual_rows": int(len(residual_pred)),
        "neighbors_per_projection": int(n_neighbors),
        "mean_neighbor_distance": float(distances.mean()),
    }
    return out, metadata


def raw_metrics_from_projected_components(row: pd.Series) -> OutingRawMetrics:
    outs = max(1, int(round(float(row["outs"] if "outs" in row and not str(row.name).startswith("pred_") else row.get("pred_outs", row.get("outs", 15))))))
    if "pred_outs" in row:
        outs = max(1, int(round(float(row["pred_outs"]))))
    ip = outs / 3.0
    hits = max(0.0, float(row.get("pred_hits", row.get("hits", 5.0))))
    walks = max(0.0, float(row.get("pred_walks", row.get("walks", 2.0))))
    whip = (hits + walks) / ip if ip > 0 else 1.3
    return OutingRawMetrics(
        swstr_pct=float(row.get("pred_swstr_pct", row.get("swstr_pct", 11.0))),
        called_strike_pct=float(row.get("pred_called_strike_pct", row.get("called_strike_pct", 18.0))),
        chase_pct=float(row.get("pred_chase_pct", row.get("chase_pct", 28.0))),
        xwoba_allowed=float(row.get("pred_xwoba_allowed", row.get("xwoba_allowed", 0.320))),
        game_whip=float(whip),
        earned_runs=max(0, int(round(float(row.get("pred_earned_runs", row.get("earned_runs", 2.0)))))),
        home_runs=max(0, int(round(float(row.get("pred_home_runs", row.get("home_runs", 1.0)))))),
        pitches=max(1, int(round(float(row.get("pred_pitches", row.get("pitches", 85)))))),
        outs=outs,
    )


def fetch_probable_starters(project_date: str) -> pd.DataFrame:
    resp = requests.get(
        MLB_SCHEDULE_URL,
        params={"sportId": 1, "date": project_date, "hydrate": "team,venue,probablePitcher"},
        timeout=15,
    )
    resp.raise_for_status()
    rows: list[dict[str, object]] = []
    for day in resp.json().get("dates", []):
        for game in day.get("games", []):
            teams = game.get("teams") or {}
            venue = (game.get("venue") or {}).get("name")
            official_date = game.get("officialDate") or project_date
            game_pk = game.get("gamePk")
            for side, other_side, is_home in [("away", "home", False), ("home", "away", True)]:
                team = ((teams.get(side) or {}).get("team") or {})
                opp = ((teams.get(other_side) or {}).get("team") or {})
                probable = (teams.get(side) or {}).get("probablePitcher") or {}
                if not probable.get("id"):
                    continue
                rows.append(
                    {
                        "season": int(project_date[:4]),
                        "game_date": pd.to_datetime(official_date).date(),
                        "game_pk": game_pk,
                        "pitcher": int(probable["id"]),
                        "pitcher_name": probable.get("fullName") or str(probable["id"]),
                        "pitcher_team": TEAM_ABBR_BY_NAME.get(team.get("name"), team.get("abbreviation") or team.get("teamCode") or team.get("name")),
                        "opponent": TEAM_ABBR_BY_NAME.get(opp.get("name"), opp.get("abbreviation") or opp.get("teamCode") or opp.get("name")),
                        "team_name": team.get("name"),
                        "opponent_name": opp.get("name"),
                        "venue_name": venue,
                        "is_home": is_home,
                    }
                )
    return pd.DataFrame(rows)


def attach_confirmed_lineups(probables: pd.DataFrame) -> pd.DataFrame:
    """Attach MLB feed/live batting orders when they have been posted."""
    out = probables.copy()
    out["lineup_status"] = "not_posted"
    out["opponent_lineup_batters"] = pd.Series(
        [[] for _ in range(len(out))],
        index=out.index,
        dtype="object",
    )
    out["opponent_lineup_names"] = pd.Series(
        [[] for _ in range(len(out))],
        index=out.index,
        dtype="object",
    )
    for game_pk in out["game_pk"].dropna().astype(int).unique():
        try:
            response = requests.get(
                MLB_FEED_LIVE_URL.format(game_pk=game_pk),
                timeout=15,
            )
            response.raise_for_status()
            teams = (
                ((response.json().get("liveData") or {}).get("boxscore") or {})
                .get("teams")
                or {}
            )
        except Exception:
            continue
        game_mask = out["game_pk"].eq(game_pk)
        for idx, probable in out[game_mask].iterrows():
            opponent_side = "away" if bool(probable["is_home"]) else "home"
            opponent_box = teams.get(opponent_side) or {}
            raw_order = opponent_box.get("battingOrder") or []
            players = opponent_box.get("players") or {}
            batter_ids: list[int] = []
            for value in raw_order:
                text = str(value)
                digits = "".join(ch for ch in text if ch.isdigit())
                if not digits:
                    continue
                batter_ids.append(int(digits))
            batter_ids = list(dict.fromkeys(batter_ids))[:9]
            if len(batter_ids) >= 9:
                batter_names = []
                for batter_id in batter_ids:
                    player = players.get(f"ID{batter_id}") or {}
                    person = player.get("person") or {}
                    batter_names.append(
                        person.get("fullName") or str(batter_id)
                    )
                out.at[idx, "lineup_status"] = "confirmed"
                out.at[idx, "opponent_lineup_batters"] = batter_ids
                out.at[idx, "opponent_lineup_names"] = batter_names
    return out


def build_future_confirmed_lineup_context(
    pitches: pd.DataFrame,
    future_features: pd.DataFrame,
    project_date: str,
) -> pd.DataFrame:
    """Score posted lineups from hitter history strictly before project_date."""
    target_date = pd.to_datetime(project_date)
    history = pitches[pd.to_datetime(pitches["game_date"]).lt(target_date)].copy()
    if history.empty:
        return pd.DataFrame(columns=["game_pk", "pitcher"])
    events = history["events"].fillna("")
    pa = history[events.ne("")].copy()
    pa["batter"] = pd.to_numeric(pa["batter"], errors="coerce")
    pa = pa.dropna(subset=["batter", "p_throws"])
    pa["batter"] = pa["batter"].astype("int64")
    pa["pa"] = 1
    pa["k"] = pa["events"].eq("strikeout").astype(int)
    pa["bb"] = pa["events"].isin(WALK_EVENTS).astype(int)
    pa["hit"] = pa["events"].isin(HIT_EVENTS).astype(int)
    pa["hr"] = pa["events"].eq("home_run").astype(int)
    pa["pa_xwoba"] = _lineup_pa_xwoba(pa)
    pa["xwoba_sum"] = pa["pa_xwoba"].fillna(0.0)
    pa["xwoba_n"] = pa["pa_xwoba"].notna().astype(int)
    hand_stats = (
        pa.groupby(["batter", "p_throws"], as_index=False)
        .agg(
            pa=("pa", "sum"),
            k=("k", "sum"),
            bb=("bb", "sum"),
            hit=("hit", "sum"),
            hr=("hr", "sum"),
            xwoba_sum=("xwoba_sum", "sum"),
            xwoba_n=("xwoba_n", "sum"),
        )
    )

    pitch_history = history.copy()
    pitch_history["batter"] = pd.to_numeric(
        pitch_history["batter"],
        errors="coerce",
    )
    pitch_history = pitch_history.dropna(subset=["batter", "pitch_type"])
    pitch_history["batter"] = pitch_history["batter"].astype("int64")
    pitch_history["is_whiff"] = (
        pitch_history["description"].fillna("").isin(WHIFF_DESCRIPTIONS).astype(int)
    )
    pitch_history["pitch"] = 1
    pitch_stats = (
        pitch_history.groupby(["batter", "pitch_type"], as_index=False)
        .agg(pitches=("pitch", "sum"), whiffs=("is_whiff", "sum"))
    )

    rows: list[dict[str, object]] = []
    for _, probable in future_features.iterrows():
        batter_ids = probable.get("opponent_lineup_batters") or []
        if len(batter_ids) < 9:
            continue
        hand = probable.get("p_throws")
        hand_line = hand_stats[
            hand_stats["batter"].isin(batter_ids)
            & hand_stats["p_throws"].eq(hand)
        ].set_index("batter")
        batter_rows: list[dict[str, float]] = []
        for batter in batter_ids:
            stats = hand_line.loc[batter] if batter in hand_line.index else None
            pa_count = float(stats["pa"]) if stats is not None else 0.0
            denom = pa_count + LINEUP_HAND_PRIOR_PA
            batter_rows.append(
                {
                    "known": float(pa_count > 0),
                    "pa": pa_count,
                    "k_rate": (
                        (float(stats["k"]) if stats is not None else 0.0)
                        + LINEUP_HAND_PRIOR_PA * LINEUP_PRIORS["k_rate"]
                    )
                    / denom,
                    "bb_rate": (
                        (float(stats["bb"]) if stats is not None else 0.0)
                        + LINEUP_HAND_PRIOR_PA * LINEUP_PRIORS["bb_rate"]
                    )
                    / denom,
                    "hit_rate": (
                        (float(stats["hit"]) if stats is not None else 0.0)
                        + LINEUP_HAND_PRIOR_PA * LINEUP_PRIORS["hit_rate"]
                    )
                    / denom,
                    "hr_rate": (
                        (float(stats["hr"]) if stats is not None else 0.0)
                        + LINEUP_HAND_PRIOR_PA * LINEUP_PRIORS["hr_rate"]
                    )
                    / denom,
                    "xwoba": (
                        (float(stats["xwoba_sum"]) if stats is not None else 0.0)
                        + LINEUP_HAND_PRIOR_PA * LINEUP_PRIORS["xwoba"]
                    )
                    / (
                        (float(stats["xwoba_n"]) if stats is not None else 0.0)
                        + LINEUP_HAND_PRIOR_PA
                    ),
                }
            )
        batter_frame = pd.DataFrame(batter_rows)
        row: dict[str, object] = {
            "game_pk": probable["game_pk"],
            "pitcher": probable["pitcher"],
            "lineup_batters": len(batter_ids),
            "lineup_known_batters_vs_hand": batter_frame["known"].sum(),
            "lineup_avg_pa_vs_hand": batter_frame["pa"].mean(),
            "lineup_k_rate_vs_hand": batter_frame["k_rate"].mean(),
            "lineup_bb_rate_vs_hand": batter_frame["bb_rate"].mean(),
            "lineup_hit_rate_vs_hand": batter_frame["hit_rate"].mean(),
            "lineup_hr_rate_vs_hand": batter_frame["hr_rate"].mean(),
            "lineup_xwoba_vs_hand": batter_frame["xwoba"].mean(),
        }
        for pitch_type in PITCH_MIX_TYPES:
            type_stats = pitch_stats[
                pitch_stats["batter"].isin(batter_ids)
                & pitch_stats["pitch_type"].eq(pitch_type)
            ].set_index("batter")
            vulnerabilities = []
            for batter in batter_ids:
                stats = type_stats.loc[batter] if batter in type_stats.index else None
                pitches_seen = float(stats["pitches"]) if stats is not None else 0.0
                vulnerabilities.append(
                    (
                        (float(stats["whiffs"]) if stats is not None else 0.0)
                        + LINEUP_PITCH_TYPE_PRIOR_PITCHES
                        * LINEUP_PRIORS["whiff_rate"]
                    )
                    / (pitches_seen + LINEUP_PITCH_TYPE_PRIOR_PITCHES)
                )
            row[f"lineup_whiff_rate_vs_{pitch_type}"] = float(
                np.mean(vulnerabilities)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _mean_tail(df: pd.DataFrame, cols: list[str], window: int) -> dict[str, float]:
    if df.empty:
        return {c: np.nan for c in cols}
    tail = df.tail(window)
    return {c: float(pd.to_numeric(tail[c], errors="coerce").mean()) if c in tail.columns else np.nan for c in cols}


def build_future_feature_rows(history: pd.DataFrame, probables: pd.DataFrame, project_date: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    hist = history.sort_values(["game_date", "game_pk"]).copy()
    pitcher_cols = [c for c in [*WORKLOAD_TARGETS, *RATE_TARGETS, *PITCHER_TRAITS] if c in hist.columns]
    opp_cols = [c for c in RATE_TARGETS if c in hist.columns]
    team_cols = [c for c in ["outs", "pitches", "batters_faced"] if c in hist.columns]
    target_date = pd.to_datetime(project_date).date()

    for _, probable in probables.iterrows():
        pid = int(probable["pitcher"])
        pitcher_hist = hist[hist["pitcher"].eq(pid)]
        if pitcher_hist.empty:
            continue
        last = pitcher_hist.iloc[-1]
        row = probable.to_dict()
        row["p_throws"] = last.get("p_throws", "R")
        row["history_starts"] = len(pitcher_hist)
        row["rest_days"] = (target_date - pd.to_datetime(last["game_date"]).date()).days
        for window in ROLL_WINDOWS:
            means = _mean_tail(pitcher_hist, pitcher_cols, window)
            for col, value in means.items():
                row[f"pitcher_{col}_roll{window}"] = value
        season_pitcher_hist = pitcher_hist[pitcher_hist["season"].eq(int(project_date[:4]))]
        row["season_starts_before"] = len(season_pitcher_hist)
        season_means = _mean_tail(
            season_pitcher_hist,
            pitcher_cols,
            max(1, len(season_pitcher_hist)),
        )
        recent_starts = min(float(len(season_pitcher_hist)), 3.0)
        recent_weight = recent_starts / (recent_starts + RECENT_FORM_PRIOR_STARTS)
        row["recent_form_weight"] = recent_weight
        for col, season_value in season_means.items():
            row[f"pitcher_{col}_season_to_date"] = season_value
            recent_value = row.get(f"pitcher_{col}_roll3")
            if pd.isna(season_value):
                blended = recent_value
            elif pd.isna(recent_value):
                blended = season_value
            else:
                blended = recent_weight * float(recent_value) + (1.0 - recent_weight) * float(season_value)
            row[f"pitcher_{col}_form_blend"] = blended
        opp_hist = hist[hist["opponent"].eq(probable["opponent"])]
        for window in OPP_WINDOWS:
            means = _mean_tail(opp_hist, opp_cols, window)
            for col, value in means.items():
                row[f"opp_allowed_{col}_roll{window}"] = value
        hand_opp_hist = opp_hist[opp_hist["p_throws"].eq(row["p_throws"])]
        means = _mean_tail(hand_opp_hist, opp_cols, 30)
        for col, value in means.items():
            row[f"opp_allowed_{col}_roll30_matchup"] = value
        team_hist = hist[hist["pitcher_team"].eq(probable["pitcher_team"])]
        for window in (10, 30):
            means = _mean_tail(team_hist, team_cols, window)
            for col, value in means.items():
                row[f"team_starter_{col}_roll{window}"] = value
        park_hist = hist[hist["venue_name"].eq(probable.get("venue_name"))]
        means = _mean_tail(park_hist, opp_cols, PARK_WINDOW)
        for col, value in means.items():
            row[f"park_{col}_roll{PARK_WINDOW}"] = value
        rows.append(row)

    future = pd.DataFrame(rows)
    if future.empty:
        return future
    add_divergence_features(future)
    return future


def write_csv(df: pd.DataFrame, latest_dir: Path, run_dir: Path, name: str) -> None:
    latest_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(latest_dir / name, index=False)
    df.to_csv(run_dir / name, index=False)
    print(f"Saved {name}")


def write_run_readme(config: RunConfig, latest_dir: Path, run_dir: Path, summary: pd.DataFrame) -> None:
    lines = [
        f"# Starter Projection Run: {config.run_id}",
        "",
        f"- Run ID: `{config.run_id}`",
        f"- Description: {config.description}",
        f"- Created: {datetime.now().isoformat(timespec='seconds')}",
        f"- Train seasons: {', '.join(map(str, config.train_seasons))}",
        f"- Test season: {config.test_season}",
        f"- Cache version: `{config.cache_version}`",
        (
            "- Feature mode: E9 target-specific compact routing"
            if config.feature_routing
            else f"- Selected features: {config.selected_features}"
        ),
        f"- RF estimators: {config.rf_estimators}",
        "",
        "## What This Run Tests",
        "",
        "This run compares the legacy projected-line baseline against a component model that predicts MalliScore ingredients.",
        "",
        "The component model predicts: outs, pitches, strikeouts, walks, hits, home runs, earned runs, SwStr%, Called%, Chase%, and xwOBA. Those predicted components are then converted into `component_projected_malli_score` through the MalliScore formula.",
        "",
        "No extra product score is introduced here. The beta target is projected MalliScore from projected components.",
        "",
        "## Summary",
        "",
        "```text",
        summary.to_string(index=False),
        "```",
        "",
        "## Files To Inspect First",
        "",
        "- `script_summary.csv`",
        "- `script_component_predictions.csv`",
        "- `script_top_projected_malliscore.csv`",
        "- `script_false_positives.csv`",
        "- `script_missed_aces.csv`",
    ]
    text = "\n".join(lines) + "\n"
    (run_dir / "README.md").write_text(text)
    (latest_dir / "script_latest_run_readme.md").write_text(text)


def diversified_pick_list(
    frame: pd.DataFrame,
    *,
    score_col: str,
    top_n: int = 40,
    max_per_pitcher: int = 2,
) -> pd.DataFrame:
    counts: dict[int, int] = {}
    picks = []
    for _, row in frame.sort_values(score_col, ascending=False).iterrows():
        pitcher = int(row["pitcher"])
        if counts.get(pitcher, 0) >= max_per_pitcher:
            continue
        picks.append(row)
        counts[pitcher] = counts.get(pitcher, 0) + 1
        if len(picks) >= top_n:
            break
    out = pd.DataFrame(picks).reset_index(drop=True)
    if not out.empty:
        out["diversified_rank"] = np.arange(1, len(out) + 1)
    return out


def daily_top_list(frame: pd.DataFrame, *, score_col: str, per_date: int = 5) -> pd.DataFrame:
    return (
        frame.sort_values(["game_date", score_col], ascending=[True, False])
        .groupby("game_date", as_index=False, group_keys=False)
        .head(per_date)
        .reset_index(drop=True)
    )


def append_run_log(latest_dir: Path, rows: list[dict[str, object]]) -> None:
    path = latest_dir / "script_runs_log.csv"
    log = pd.DataFrame(rows)
    if path.exists():
        prev = pd.read_csv(path)
        log = pd.concat([prev, log], ignore_index=True)
    log.to_csv(path, index=False)


def save_component_models(
    models: dict[str, Pipeline],
    feature_cols: list[str],
    categorical_cols: list[str],
    config: RunConfig,
    run_dir: Path,
) -> None:
    model_dir = run_dir / "component_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for target, model in models.items():
        joblib.dump(model, model_dir / f"{target}.joblib")
    metadata = {
        "run_id": config.run_id,
        "description": config.description,
        "train_seasons": config.train_seasons,
        "test_season": config.test_season,
        "targets": list(models.keys()),
        "feature_cols": feature_cols,
        "categorical_cols": categorical_cols,
        "target_feature_cols": {
            target: getattr(model, "_malli_feature_cols", feature_cols)
            for target, model in models.items()
        },
        "upside_component_quantiles": UPSIDE_COMPONENT_QUANTILES,
        "model_type": "ExtraTreesRegressor per component",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def component_feature_diagnostics(
    train: pd.DataFrame,
    test: pd.DataFrame,
    models: dict[str, Pipeline],
    feature_routes: dict[str, list[str]],
    routing_manifest: pd.DataFrame,
) -> pd.DataFrame:
    """Validate E9 contracts with train-only MI and holdout permutation loss."""
    family_map = (
        routing_manifest[
            routing_manifest["model_scope"].eq("component")
        ]
        .drop_duplicates(["target", "feature"])
        .set_index(["target", "feature"])["family"]
        .to_dict()
    )
    rows: list[dict[str, object]] = []
    sample = test.sort_values("game_date").tail(min(len(test), 1500))
    for target, model in models.items():
        route = feature_routes[target]
        numeric = [c for c in route if c not in {"p_throws", "is_home"}]
        clean_train = train.dropna(subset=[target]).copy()
        mi_values: dict[str, float] = {}
        if numeric:
            matrix = clean_train[numeric].apply(
                pd.to_numeric,
                errors="coerce",
            )
            matrix = matrix.fillna(matrix.median()).fillna(0.0)
            mi = mutual_info_regression(
                matrix,
                clean_train[target],
                random_state=42,
            )
            mi_values = dict(zip(numeric, mi, strict=True))

        clean_test = sample.dropna(subset=[target]).copy()
        perm = permutation_importance(
            model,
            clean_test[route],
            clean_test[target],
            scoring="neg_mean_absolute_error",
            n_repeats=3,
            random_state=42,
            n_jobs=1,
        )
        for index, feature in enumerate(route):
            rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "family": family_map.get((target, feature), "context"),
                    "mutual_information_train": mi_values.get(feature, np.nan),
                    "permutation_mae_increase_holdout": float(
                        perm.importances_mean[index]
                    ),
                    "permutation_std": float(perm.importances_std[index]),
                    "holdout_rows": int(len(clean_test)),
                }
            )
    out = pd.DataFrame(rows)
    out["permutation_rank_within_target"] = (
        out.groupby("target")["permutation_mae_increase_holdout"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    return out.sort_values(
        ["target", "permutation_rank_within_target", "feature"]
    ).reset_index(drop=True)


def run(config: RunConfig) -> None:
    if config.rolling_origin and (config.quantile_components or config.joint_residual_simulation):
        raise ValueError("Rolling-origin does not currently support quantile components or joint residual simulation.")
    if config.editorial_layer and not config.regime_model:
        raise ValueError("E7 editorial layer requires --regime-model.")
    if config.export_e7_package and not (
        config.project_date
        and config.rolling_origin
        and config.regime_model
        and config.editorial_layer
    ):
        raise ValueError(
            "E7 package export requires --project-date, --rolling-origin, "
            "--regime-model, and --editorial-layer."
        )
    if config.activate_package and not config.export_e7_package:
        raise ValueError("--activate-package requires --export-e7-package.")

    warehouse = Path(config.warehouse).expanduser()
    latest_dir = ROOT / "research" / "study" / "outputs" / "starter_outing_projection"
    run_dir = latest_dir / "runs" / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = ExperimentPaths(latest_dir=latest_dir, run_dir=run_dir)
    cache_dir = ROOT / "research" / "study" / ".cache"

    print_header("Starter Projection Script Run")
    print(json.dumps(asdict(config), indent=2))

    pitches = load_pitch_rows(
        warehouse,
        config.seasons,
        cache_dir,
        config.cache_version,
        config.limit_files,
        force_rebuild_cache=config.force_rebuild_cache,
    )
    box = load_box_context(
        warehouse,
        config.seasons,
        cache_dir,
        config.cache_version,
        force_rebuild_cache=config.force_rebuild_cache,
    )
    outings = aggregate_starter_outings(pitches, box)
    if config.lineup_context:
        lineup_context = build_historical_lineup_context(pitches, outings)
        outings = outings.merge(
            lineup_context,
            on=["game_pk", "pitcher"],
            how="left",
            validate="one_to_one",
        )
    features = build_features(outings)
    if config.lineup_context:
        features = add_lineup_pitch_mix_exposure(features)
    features = features.dropna(subset=["outs", "pitches", "hits", "walks", "home_runs", "swstr_pct", "called_strike_pct", "chase_pct", "xwoba_allowed"]).copy()
    features["actual_malli_score"] = features.apply(malli_score_from_actual, axis=1)
    features["actual_ace_level"] = features["actual_malli_score"].ge(ACE_CUTOFF).astype(int)
    features["actual_regime"] = features["actual_malli_score"].map(outing_regime)
    if config.feature_routing:
        features = add_pitcher_tail_history(features)
        features = add_compact_feature_composites(features)
    features["legacy_score"] = features.apply(legacy_score_from_row, axis=1)

    train = features[features["season"].isin(config.train_seasons)].copy()
    test = features[features["season"].eq(config.test_season)].copy()
    if train.empty or test.empty:
        raise ValueError("Empty train/test split. Check seasons and warehouse availability.")

    component_feature_routes: dict[str, list[str]] | None = None
    routing_manifest = pd.DataFrame()
    if config.feature_routing:
        (
            feature_cols,
            categorical_cols,
            component_feature_routes,
            routing_manifest,
        ) = compact_feature_routing(
            train,
            include_tail_history=config.feature_routing_tail_history,
        )
    else:
        feature_cols, categorical_cols = selected_features(
            train,
            config.selected_features,
            editorial_layer=config.editorial_layer,
        )
    print_header("5. Modeling Frame")
    print(f"Train rows: {len(train):,} | Test rows: {len(test):,}")
    print(f"Train seasons: {config.train_seasons} | Test season: {config.test_season}")
    print(f"Selected features: {len(feature_cols):,}")
    print(f"Categorical features: {categorical_cols}")
    write_csv(pd.DataFrame({"feature": feature_cols}), latest_dir, run_dir, "script_selected_features.csv")
    if config.feature_routing:
        route_counts = (
            routing_manifest.groupby(["model_scope", "target"], as_index=False)
            .agg(features=("feature", "nunique"))
            .sort_values(["model_scope", "target"])
        )
        print("\nE9 feature contracts:")
        print(route_counts.to_string(index=False))
        write_csv(
            routing_manifest,
            latest_dir,
            run_dir,
            "script_feature_routing_manifest.csv",
        )
        write_csv(
            route_counts,
            latest_dir,
            run_dir,
            "script_feature_routing_counts.csv",
        )

    if config.rolling_origin:
        print_header("5a. E5 Monthly Rolling-Origin Components")
        component_test, component_models, rolling_folds = predict_components_rolling_origin(
            train,
            test,
            feature_cols,
            categorical_cols,
            config.rf_estimators,
            ace_classifier=config.ace_classifier,
            feature_routes=component_feature_routes,
        )
        write_csv(
            rolling_folds,
            latest_dir,
            run_dir,
            "script_rolling_origin_folds.csv",
        )
    else:
        component_models = train_component_models(
            train,
            feature_cols,
            categorical_cols,
            config.rf_estimators,
            component_feature_routes,
        )
        component_test = predict_components(test, feature_cols, component_models, calibration_reference=train)
        if config.ace_classifier:
            print_header("5b. E1 Calibrated Ace Classifier")
            component_test = fit_calibrated_ace_classifier(
                train,
                component_test,
                feature_cols,
                categorical_cols,
                config.rf_estimators,
            )
            print(json.dumps(component_test.attrs.get("ace_classifier_meta", {}), indent=2))
    save_component_models(component_models, feature_cols, categorical_cols, config, run_dir)
    if config.feature_routing and component_feature_routes is not None:
        diagnostic_train = train
        diagnostic_test = test
        if config.rolling_origin:
            final_month = pd.to_datetime(test["game_date"]).dt.to_period("M").max()
            final_month_start = final_month.start_time
            prior_mask = pd.to_datetime(test["game_date"]).lt(final_month_start)
            diagnostic_train = pd.concat(
                [train, test.loc[prior_mask]],
                ignore_index=True,
            ).sort_values("game_date")
            diagnostic_test = test.loc[~prior_mask].copy()
        feature_diagnostics = component_feature_diagnostics(
            diagnostic_train,
            diagnostic_test,
            component_models,
            component_feature_routes,
            routing_manifest,
        )
        write_csv(
            feature_diagnostics,
            latest_dir,
            run_dir,
            "script_feature_routing_diagnostics.csv",
        )

    if config.quantile_components:
        print_header("5c. E2 Quantile Component Models")
        qr_models = train_quantile_component_models(train, feature_cols, categorical_cols)
        component_test = predict_quantile_components(component_test, feature_cols, qr_models)
        coverage = quantile_coverage_table(component_test)
        print(coverage.to_string(index=False))
        write_csv(coverage, latest_dir, run_dir, "script_quantile_coverage.csv")
        n_fail = int((~coverage["pass"]).sum()) if not coverage.empty else 0
        if n_fail:
            print(f"WARNING: {n_fail} component(s) failed the +/-5pt coverage gate. Treat qr scores as unverified.")

    joint_residual_meta: dict[str, float | int] = {}
    if config.joint_residual_simulation:
        print_header("5d. E4 Joint Residual Component Simulation")
        component_test, joint_residual_meta = fit_joint_residual_simulation(
            train,
            component_test,
            feature_cols,
            categorical_cols,
            config.rf_estimators,
        )
        print(json.dumps(joint_residual_meta, indent=2))
        write_csv(
            pd.DataFrame([joint_residual_meta]),
            latest_dir,
            run_dir,
            "script_joint_residual_metadata.csv",
        )

    if config.regime_model:
        print_header("5e. E6 Ace/Normal/Bust Regime Model")
        if config.rolling_origin:
            regime_test, regime_folds = predict_regimes_rolling_origin(
                train,
                test,
                feature_cols,
                categorical_cols,
                config.rf_estimators,
                editorial_layer=config.editorial_layer,
                component_feature_routes=component_feature_routes,
            )
            write_csv(
                regime_folds,
                latest_dir,
                run_dir,
                "script_regime_rolling_folds.csv",
            )
        else:
            regime_bundle, regime_meta = train_calibrated_regime_classifier(
                train,
                feature_cols,
                categorical_cols,
                config.rf_estimators,
            )
            regime_test = apply_calibrated_regime_classifier(
                regime_bundle,
                test,
                feature_cols,
            )
            scenario_models, scenario_feature_cols, _ = train_regime_component_models(
                train,
                feature_cols,
                categorical_cols,
                config.rf_estimators,
                component_feature_routes,
            )
            regime_test = add_regime_component_scenarios(
                regime_test,
                scenario_models,
                scenario_feature_cols,
            )
            regime_test = add_regime_expected_projection(regime_test)
            if config.editorial_layer:
                baseline_feature_cols, opponent_feature_cols = editorial_feature_sets(
                    feature_cols
                )
                baseline_bundle, _ = train_calibrated_regime_classifier(
                    train,
                    baseline_feature_cols,
                    [c for c in categorical_cols if c in baseline_feature_cols],
                    config.rf_estimators,
                )
                opponent_bundle, _ = train_calibrated_regime_classifier(
                    train,
                    opponent_feature_cols,
                    [c for c in categorical_cols if c in opponent_feature_cols],
                    config.rf_estimators,
                )
                regime_test = add_editorial_counterfactuals(
                    regime_test,
                    regime_bundle,
                    feature_cols,
                    baseline_bundle,
                    baseline_feature_cols,
                    opponent_bundle,
                    opponent_feature_cols,
                )
            write_csv(
                pd.DataFrame([regime_meta]),
                latest_dir,
                run_dir,
                "script_regime_model_metadata.csv",
            )

        regime_keys = ["game_pk", "pitcher"]
        regime_output_cols = [
            c
            for c in regime_test.columns
            if c.startswith("regime_")
            or c.startswith("conviction_")
            or c.startswith("neutral_")
            or c.startswith("pitcher_baseline_")
            or c.startswith("opponent_context_")
            or c.startswith("season_form_")
            or c.startswith("matchup_")
            or c.startswith("park_")
            or c.startswith("recent_form_")
            or c.startswith("context_")
            or c.startswith("editorial_")
        ]
        component_test = component_test.merge(
            regime_test[[*regime_keys, *regime_output_cols]],
            on=regime_keys,
            how="left",
            validate="one_to_one",
        )

    identity = [
        "season",
        "game_date",
        "game_pk",
        "pitcher",
        "pitcher_name",
        "pitcher_team",
        "opponent",
        "p_throws",
        "actual_malli_score",
        "actual_ace_level",
        "legacy_score",
        "component_projected_malli_score",
        "upside_projected_malli_score",
        "calibrated_upside_projected_malli_score",
        "projected_dominance_score",
        "projected_run_prevention_score",
        "projected_core_score",
        "projected_workload",
        "projected_whip",
        "upside_dominance_score",
        "upside_run_prevention_score",
        "upside_core_score",
        "upside_workload",
        "upside_whip",
        "calibrated_upside_dominance_score",
        "calibrated_upside_run_prevention_score",
        "calibrated_upside_core_score",
        "calibrated_upside_workload",
        "calibrated_upside_whip",
        "opponent_whiff_boost",
        "opponent_damage_risk",
        "pitcher_recent_form",
        "pitcher_damage_risk",
        "workload_risk",
        "matchup_split_boost",
        "upside_support_signal",
        "upside_risk_signal",
        "upside_trust",
        "good_upside_shot",
        "reckless_upside_shot",
        "p_ace",
        "p_ace_raw",
        "qr_median_projected_malli_score",
        "qr_upside_projected_malli_score",
        "q80_pred_earned_runs",
        "joint_residual_malli_p50",
        "joint_residual_malli_p80",
        "joint_residual_malli_p90",
        "joint_residual_p_ace",
        "joint_residual_p_bust",
        "joint_residual_neighbor_distance",
        "actual_regime",
    ]
    identity.extend(
        [
            c
            for c in component_test.columns
            if c.startswith("regime_")
            or c.startswith("conviction_")
            or c.startswith("neutral_")
            or c.startswith("pitcher_baseline_")
            or c.startswith("opponent_context_")
            or c.startswith("season_form_")
            or c.startswith("matchup_")
            or c.startswith("park_")
            or c.startswith("recent_form_")
            or c.startswith("context_")
            or c.startswith("editorial_")
            or c.startswith("lineup_")
        ]
    )
    predictions = component_test[[c for c in identity if c in component_test.columns]].copy()
    predictions = predictions.sort_values("component_projected_malli_score", ascending=False).reset_index(drop=True)
    component_cols = [
        "season",
        "game_date",
        "game_pk",
        "pitcher",
        "pitcher_name",
        "pitcher_team",
        "opponent",
        "actual_malli_score",
        "actual_regime",
        "component_projected_malli_score",
        "upside_projected_malli_score",
        "calibrated_upside_projected_malli_score",
        *[f"pred_{target}" for target in COUNT_TARGETS if f"pred_{target}" in component_test.columns],
        *[f"upside_pred_{target}" for target in COUNT_TARGETS if f"upside_pred_{target}" in component_test.columns],
        *[f"calibrated_upside_pred_{target}" for target in COUNT_TARGETS if f"calibrated_upside_pred_{target}" in component_test.columns],
        *[
            f"joint_residual_q{quantile}_{target}"
            for quantile in (20, 50, 80)
            for target in COUNT_TARGETS
            if f"joint_residual_q{quantile}_{target}" in component_test.columns
        ],
        *[
            c
            for c in component_test.columns
            if c.startswith("regime_")
            or c.startswith("conviction_")
            or c.startswith("neutral_")
            or c.startswith("pitcher_baseline_")
            or c.startswith("opponent_context_")
            or c.startswith("season_form_")
            or c.startswith("matchup_")
            or c.startswith("park_")
            or c.startswith("recent_form_")
            or c.startswith("context_")
            or c.startswith("editorial_")
            or c.startswith("lineup_")
        ],
        *[target for target in COUNT_TARGETS if target in component_test.columns],
        "opponent_whiff_boost",
        "opponent_damage_risk",
        "pitcher_recent_form",
        "pitcher_damage_risk",
        "workload_risk",
        "matchup_split_boost",
        "upside_support_signal",
        "upside_risk_signal",
        "upside_trust",
        "good_upside_shot",
        "reckless_upside_shot",
    ]
    component_predictions = component_test[[c for c in component_cols if c in component_test.columns]].copy()

    print_header("6. Results")
    model_prefix = "rolling_origin_" if config.rolling_origin else ""
    model_cols = [
        ("legacy_project_line", "legacy_score"),
        (f"{model_prefix}component_model", "component_projected_malli_score"),
        (f"{model_prefix}upside_component_model", "upside_projected_malli_score"),
        (f"{model_prefix}calibrated_upside_component_model", "calibrated_upside_projected_malli_score"),
    ]
    if config.ace_classifier:
        model_cols.append((f"{model_prefix}ace_classifier_p_ace", "p_ace"))
        # E3: break isotonic step-function ties with the raw classifier score.
        predictions["p_ace_tiebreak"] = predictions["p_ace"] + 0.001 * predictions["p_ace_raw"]
        model_cols.append((f"{model_prefix}ace_classifier_p_ace_tiebreak", "p_ace_tiebreak"))
    if config.quantile_components:
        model_cols.append(("qr_median_component_model", "qr_median_projected_malli_score"))
        model_cols.append(("qr_upside_component_model", "qr_upside_projected_malli_score"))
    if config.joint_residual_simulation:
        model_cols.extend(
            [
                ("joint_residual_malli_p50", "joint_residual_malli_p50"),
                ("joint_residual_malli_p80", "joint_residual_malli_p80"),
                ("joint_residual_p_ace", "joint_residual_p_ace"),
            ]
        )
    if config.regime_model:
        model_cols.extend(
            [
                (f"{model_prefix}regime_p_ace", "regime_p_ace"),
                (
                    f"{model_prefix}regime_conviction_projection",
                    "conviction_projected_malli_score",
                ),
            ]
        )
    if config.editorial_layer:
        model_cols.extend(
            [
                (
                    f"{model_prefix}regime_expected_malli_score",
                    "regime_expected_malli_score",
                ),
                (
                    f"{model_prefix}regime_weighted_line_malli_score",
                    "regime_weighted_line_malli_score",
                ),
            ]
        )
    if config.ace_classifier and config.quantile_components:
        # E3: p_ace ranking with a damage filter — demote the worst-quintile
        # P80 earned-run risk (coverage for ER failed the gate, so this is an
        # empirical filter test, not a calibrated quantile claim).
        er_risk_cut = predictions["q80_pred_earned_runs"].quantile(0.80)
        predictions["p_ace_er_filtered"] = predictions["p_ace_tiebreak"].where(
            predictions["q80_pred_earned_runs"].le(er_risk_cut), predictions["p_ace_tiebreak"] - 1.0
        )
        model_cols.append(("ace_classifier_p_ace_er_filtered", "p_ace_er_filtered"))
    metric_rows = []
    for name, col in model_cols:
        row = ranking_metrics(predictions, col)
        row["model"] = name
        metric_rows.append(row)
    summary = pd.DataFrame(metric_rows)
    print(summary[["model", "spearman", "top10_ace_rate", "ace_recall_top10", "top10_actual_mean", "score_std"]].to_string(index=False))

    if config.ace_classifier:
        print_header("6b. E1 Ace Classifier Diagnostics")
        e1 = predictions.dropna(subset=["p_ace", "actual_malli_score"]).copy()
        y_true = e1["actual_malli_score"].ge(ACE_CUTOFF).astype(int)
        e1_diag = {
            "test_rows": int(len(e1)),
            "test_ace_rate": float(y_true.mean()),
            "brier_p_ace": float(brier_score_loss(y_true, e1["p_ace"])),
            "brier_p_ace_raw": float(brier_score_loss(y_true, e1["p_ace_raw"])),
            "brier_base_rate": float(brier_score_loss(y_true, np.full(len(e1), y_true.mean()))),
            "roc_auc": float(roc_auc_score(y_true, e1["p_ace"])) if y_true.nunique() > 1 else np.nan,
            "avg_precision": float(average_precision_score(y_true, e1["p_ace"])) if y_true.nunique() > 1 else np.nan,
        }
        print(json.dumps(e1_diag, indent=2))
        reliability = reliability_table(e1, "p_ace")
        print(reliability.to_string(index=False))
        write_csv(reliability, latest_dir, run_dir, "script_ace_classifier_reliability.csv")
        write_csv(pd.DataFrame([e1_diag]), latest_dir, run_dir, "script_ace_classifier_diagnostics.csv")
        write_csv(
            predictions.sort_values("p_ace", ascending=False).head(40),
            latest_dir,
            run_dir,
            "script_top_p_ace.csv",
        )
        write_csv(daily_top_list(predictions, score_col="p_ace", per_date=5), latest_dir, run_dir, "script_daily_top_p_ace.csv")

    if config.joint_residual_simulation:
        print_header("6c. E4 Joint Residual Diagnostics")
        e4 = predictions.dropna(subset=["joint_residual_p_ace", "actual_malli_score"]).copy()
        y_true = e4["actual_malli_score"].ge(ACE_CUTOFF).astype(int)
        e4_diag = {
            **joint_residual_meta,
            "test_rows": int(len(e4)),
            "test_ace_rate": float(y_true.mean()),
            "brier_joint_residual_p_ace": float(brier_score_loss(y_true, e4["joint_residual_p_ace"])),
            "brier_base_rate": float(brier_score_loss(y_true, np.full(len(e4), y_true.mean()))),
            "roc_auc": float(roc_auc_score(y_true, e4["joint_residual_p_ace"])) if y_true.nunique() > 1 else np.nan,
            "avg_precision": float(average_precision_score(y_true, e4["joint_residual_p_ace"])) if y_true.nunique() > 1 else np.nan,
        }
        print(json.dumps(e4_diag, indent=2))
        e4_reliability = reliability_table(e4, "joint_residual_p_ace")
        print(e4_reliability.to_string(index=False))
        write_csv(
            pd.DataFrame([e4_diag]),
            latest_dir,
            run_dir,
            "script_joint_residual_diagnostics.csv",
        )
        write_csv(
            e4_reliability,
            latest_dir,
            run_dir,
            "script_joint_residual_reliability.csv",
        )

    if config.regime_model:
        print_header("6d. E6 Regime Diagnostics")
        regime_diagnostics = regime_classifier_diagnostics(predictions)
        regime_calls = conviction_call_summary(predictions)
        regime_monthly = regime_monthly_summary(predictions)
        regime_scenarios = regime_scenario_component_summary(predictions)
        bravery_curve = regime_bravery_curve(predictions)
        ace_reliability = binary_reliability_table(
            predictions,
            "regime_p_ace",
            "ace",
        )
        bust_reliability = binary_reliability_table(
            predictions,
            "regime_p_bust",
            "bust",
        )
        print(json.dumps(regime_diagnostics, indent=2))
        print("\nConviction calls:")
        print(regime_calls.to_string(index=False))
        print("\nMonthly stability:")
        print(regime_monthly.to_string(index=False))
        print("\nAverage conditional scenario lines:")
        print(regime_scenarios.to_string(index=False))
        print("\nBravery curve:")
        print(bravery_curve.to_string(index=False))
        write_csv(
            pd.DataFrame([regime_diagnostics]),
            latest_dir,
            run_dir,
            "script_regime_diagnostics.csv",
        )
        write_csv(
            regime_calls,
            latest_dir,
            run_dir,
            "script_regime_conviction_calls.csv",
        )
        write_csv(
            regime_monthly,
            latest_dir,
            run_dir,
            "script_regime_monthly_summary.csv",
        )
        write_csv(
            regime_scenarios,
            latest_dir,
            run_dir,
            "script_regime_scenario_components.csv",
        )
        write_csv(
            bravery_curve,
            latest_dir,
            run_dir,
            "script_regime_bravery_curve.csv",
        )
        write_csv(
            ace_reliability,
            latest_dir,
            run_dir,
            "script_regime_ace_reliability.csv",
        )
        write_csv(
            bust_reliability,
            latest_dir,
            run_dir,
            "script_regime_bust_reliability.csv",
        )

    if config.editorial_layer:
        print_header("6e. E7 Editorial Decision Layer")
        editorial_policy = editorial_policy_table()
        call_summary = editorial_call_summary(predictions)
        call_monthly = editorial_monthly_summary(predictions)
        lift_validation = editorial_lift_validation(predictions)
        editorial_calls = predictions[
            predictions["editorial_call"].ne("none")
        ].copy()
        editorial_calls["call_priority"] = editorial_calls["editorial_call"].map(
            {"ace": 0, "matchup_upside": 1, "fade": 2}
        )
        editorial_calls = editorial_calls.sort_values(
            ["game_date", "call_priority", "regime_p_ace"],
            ascending=[True, True, False],
        )
        print("Call performance:")
        print(call_summary.to_string(index=False))
        print("\nMonthly call performance:")
        print(call_monthly.to_string(index=False))
        print("\nContext-lift validation:")
        print(lift_validation.to_string(index=False))
        write_csv(
            editorial_policy,
            latest_dir,
            run_dir,
            "script_editorial_policy.csv",
        )
        write_csv(
            call_summary,
            latest_dir,
            run_dir,
            "script_editorial_call_summary.csv",
        )
        write_csv(
            call_monthly,
            latest_dir,
            run_dir,
            "script_editorial_call_monthly_summary.csv",
        )
        write_csv(
            lift_validation,
            latest_dir,
            run_dir,
            "script_editorial_lift_validation.csv",
        )
        write_csv(
            editorial_calls,
            latest_dir,
            run_dir,
            "script_editorial_calls.csv",
        )

    # E3: standard daily top-K evaluation protocol — always reported.
    topk = daily_topk_metrics(
        predictions,
        [col for _, col in model_cols],
        k=3,
    )
    print_header("6c. Daily Top-3 Comparison (E3 protocol)")
    print(topk.to_string(index=False))
    write_csv(topk, latest_dir, run_dir, "script_daily_top3_comparison.csv")

    write_csv(summary, latest_dir, run_dir, "script_summary.csv")
    write_csv(predictions, latest_dir, run_dir, "script_predictions.csv")
    write_csv(component_predictions, latest_dir, run_dir, "script_component_predictions.csv")
    write_csv(predictions.head(40), latest_dir, run_dir, "script_top_projected_malliscore.csv")
    write_csv(
        predictions.sort_values("upside_projected_malli_score", ascending=False).head(40),
        latest_dir,
        run_dir,
        "script_top_upside_projected_malliscore.csv",
    )
    write_csv(
        predictions.sort_values("calibrated_upside_projected_malli_score", ascending=False).head(40),
        latest_dir,
        run_dir,
        "script_top_calibrated_upside_projected_malliscore.csv",
    )
    write_csv(daily_top_list(predictions, score_col="component_projected_malli_score", per_date=5), latest_dir, run_dir, "script_daily_top_projected_malliscore.csv")
    write_csv(daily_top_list(predictions, score_col="upside_projected_malli_score", per_date=5), latest_dir, run_dir, "script_daily_top_upside_projected_malliscore.csv")
    write_csv(daily_top_list(predictions, score_col="calibrated_upside_projected_malli_score", per_date=5), latest_dir, run_dir, "script_daily_top_calibrated_upside_projected_malliscore.csv")
    write_csv(predictions.query("actual_ace_level == 0").head(40), latest_dir, run_dir, "script_false_positives.csv")
    write_csv(predictions.query("actual_ace_level == 1").sort_values("component_projected_malli_score").head(40), latest_dir, run_dir, "script_missed_aces.csv")

    save_experiment_bundle(
        predictions,
        experiment_name="script_component_projected_malliscore",
        score_col="component_projected_malli_score",
        paths=paths,
        actual_col="actual_malli_score",
        ace_col="actual_ace_level",
    )
    save_experiment_bundle(
        predictions,
        experiment_name="script_upside_projected_malliscore",
        score_col="upside_projected_malli_score",
        paths=paths,
        actual_col="actual_malli_score",
        ace_col="actual_ace_level",
    )
    save_experiment_bundle(
        predictions,
        experiment_name="script_calibrated_upside_projected_malliscore",
        score_col="calibrated_upside_projected_malli_score",
        paths=paths,
        actual_col="actual_malli_score",
        ace_col="actual_ace_level",
    )
    if config.regime_model:
        save_experiment_bundle(
            predictions,
            experiment_name="script_regime_conviction_projection",
            score_col="conviction_projected_malli_score",
            paths=paths,
            actual_col="actual_malli_score",
            ace_col="actual_ace_level",
        )
    if config.editorial_layer:
        save_experiment_bundle(
            predictions,
            experiment_name="script_regime_expected_malliscore",
            score_col="regime_expected_malli_score",
            paths=paths,
            actual_col="actual_malli_score",
            ace_col="actual_ace_level",
        )

    if config.project_date:
        print_header(f"7. Future Projection: {config.project_date}")
        model_package_version = f"unpackaged_run:{config.run_id}"
        probables = fetch_probable_starters(config.project_date)
        if config.lineup_context:
            probables = attach_confirmed_lineups(probables)
            confirmed = int(probables["lineup_status"].eq("confirmed").sum())
            print(
                f"Confirmed opponent lineups: {confirmed:,}/{len(probables):,}"
            )
        print(f"Probable starters fetched: {len(probables):,}")
        future_features = build_future_feature_rows(features, probables, config.project_date)
        if config.lineup_context:
            future_lineups = build_future_confirmed_lineup_context(
                pitches,
                future_features,
                config.project_date,
            )
            if not future_lineups.empty:
                future_features = future_features.merge(
                    future_lineups,
                    on=["game_pk", "pitcher"],
                    how="left",
                    validate="one_to_one",
                )
            future_features = add_lineup_pitch_mix_exposure(future_features)
        if config.feature_routing:
            future_features = add_future_pitcher_tail_history(
                future_features,
                features,
            )
            future_features = add_compact_feature_composites(future_features)
        missing_feature_cols = [c for c in feature_cols if c not in future_features.columns]
        for col in missing_feature_cols:
            future_features[col] = np.nan
        future_reference = train
        future_models = component_models
        if config.rolling_origin:
            future_reference = pd.concat([train, test], ignore_index=True).sort_values("game_date")
            print(f"Refitting future models on all {len(future_reference):,} completed historical outings.")
            future_models = train_component_models(
                future_reference,
                feature_cols,
                categorical_cols,
                config.rf_estimators,
                component_feature_routes,
            )
        future_projected = predict_components(
            future_features,
            feature_cols,
            future_models,
            calibration_reference=future_reference,
        )
        if config.ace_classifier:
            future_projected = fit_calibrated_ace_classifier(
                future_reference,
                future_projected,
                feature_cols,
                categorical_cols,
                config.rf_estimators,
            )
        if config.regime_model:
            future_regime_bundle, _ = train_calibrated_regime_classifier(
                future_reference,
                feature_cols,
                categorical_cols,
                config.rf_estimators,
            )
            future_projected = apply_calibrated_regime_classifier(
                future_regime_bundle,
                future_projected,
                feature_cols,
            )
            future_regime_models, future_regime_features, _ = train_regime_component_models(
                future_reference,
                feature_cols,
                categorical_cols,
                config.rf_estimators,
                component_feature_routes,
            )
            future_projected = add_regime_component_scenarios(
                future_projected,
                future_regime_models,
                future_regime_features,
            )
            future_projected = add_regime_expected_projection(future_projected)
            if config.editorial_layer:
                baseline_feature_cols, opponent_feature_cols = editorial_feature_sets(
                    feature_cols
                )
                future_baseline_bundle, _ = train_calibrated_regime_classifier(
                    future_reference,
                    baseline_feature_cols,
                    [c for c in categorical_cols if c in baseline_feature_cols],
                    config.rf_estimators,
                )
                future_opponent_bundle, _ = train_calibrated_regime_classifier(
                    future_reference,
                    opponent_feature_cols,
                    [c for c in categorical_cols if c in opponent_feature_cols],
                    config.rf_estimators,
                )
                future_projected = add_editorial_counterfactuals(
                    future_projected,
                    future_regime_bundle,
                    feature_cols,
                    future_baseline_bundle,
                    baseline_feature_cols,
                    future_opponent_bundle,
                    opponent_feature_cols,
                )
                if config.export_e7_package:
                    train_cutoff = str(
                        pd.to_datetime(
                            future_reference["game_date"]
                        ).max().date()
                    )
                    package_version = config.package_version or (
                        f"e7_package_{train_cutoff}_"
                        f"{config.run_id[:15]}"
                    )
                    package = save_e7_package(
                        packages_root=Path(config.package_root),
                        package_version=package_version,
                        source_run_id=config.run_id,
                        description=config.description,
                        train_cutoff_date=train_cutoff,
                        training_rows=len(future_reference),
                        training_seasons=sorted(
                            pd.to_numeric(
                                future_reference["season"],
                                errors="coerce",
                            )
                            .dropna()
                            .astype(int)
                            .unique()
                            .tolist()
                        ),
                        cache_version=config.cache_version,
                        feature_cols=feature_cols,
                        categorical_cols=categorical_cols,
                        component_models=future_models,
                        scenario_models=future_regime_models,
                        scenario_feature_cols=future_regime_features,
                        full_probability_model=(
                            future_regime_bundle.model
                        ),
                        full_probability_calibrator=(
                            future_regime_bundle.calibrator
                        ),
                        baseline_probability_model=(
                            future_baseline_bundle.model
                        ),
                        baseline_probability_calibrator=(
                            future_baseline_bundle.calibrator
                        ),
                        baseline_feature_cols=baseline_feature_cols,
                        opponent_probability_model=(
                            future_opponent_bundle.model
                        ),
                        opponent_probability_calibrator=(
                            future_opponent_bundle.calibrator
                        ),
                        opponent_feature_cols=opponent_feature_cols,
                        reference_stats=numeric_reference_stats(
                            future_reference,
                            UPSIDE_REFERENCE_COLUMNS,
                        ),
                        thresholds={
                            "regime_ace_min_probability": (
                                REGIME_ACE_MIN_PROBABILITY
                            ),
                            "regime_ace_max_bust_probability": (
                                REGIME_ACE_MAX_BUST_PROBABILITY
                            ),
                            "regime_bust_min_probability": (
                                REGIME_BUST_MIN_PROBABILITY
                            ),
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
                            "fade_max_ace_probability": (
                                FADE_MAX_ACE_PROBABILITY
                            ),
                            "fade_min_bust_probability": (
                                FADE_MIN_BUST_PROBABILITY
                            ),
                            "fade_context_min_bust_probability": (
                                FADE_CONTEXT_MIN_BUST_PROBABILITY
                            ),
                            "fade_min_context_bust_lift": (
                                FADE_MIN_CONTEXT_BUST_LIFT
                            ),
                            "outing_bust_cutoff": OUTING_BUST_CUTOFF,
                        },
                        ace_cutoff=ACE_CUTOFF,
                    )
                    model_package_version = package.version
                    if config.activate_package:
                        activate_e7_package(
                            Path(config.package_root),
                            package.version,
                        )
                    print(
                        "Saved E7 package: "
                        f"{package.root}"
                    )
        feature_data_through = str(
            pd.to_datetime(features["game_date"]).max().date()
        )
        future_projected["model_package_version"] = model_package_version
        future_projected["feature_data_through"] = feature_data_through
        future_projected["prediction_run_id"] = config.run_id
        future_projected["generated_at"] = (
            datetime.now().astimezone().isoformat(timespec="seconds")
        )
        future_cols = [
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
            "lineup_status",
            "opponent_lineup_batters",
            "opponent_lineup_names",
            "lineup_batters",
            "lineup_known_batters_vs_hand",
            "lineup_k_rate_vs_hand",
            "lineup_bb_rate_vs_hand",
            "lineup_hr_rate_vs_hand",
            "lineup_xwoba_vs_hand",
            "lineup_pitch_mix_whiff_rate",
            "lineup_pitch_mix_whiff_edge",
            "component_projected_malli_score",
            "upside_projected_malli_score",
            "calibrated_upside_projected_malli_score",
            "projected_dominance_score",
            "projected_run_prevention_score",
            "projected_workload",
            "projected_whip",
            "upside_dominance_score",
            "upside_run_prevention_score",
            "upside_workload",
            "upside_whip",
            "calibrated_upside_dominance_score",
            "calibrated_upside_run_prevention_score",
            "calibrated_upside_workload",
            "calibrated_upside_whip",
            "p_ace",
            "p_ace_raw",
            *[f"pred_{target}" for target in COUNT_TARGETS if f"pred_{target}" in future_projected.columns],
            *[f"upside_pred_{target}" for target in COUNT_TARGETS if f"upside_pred_{target}" in future_projected.columns],
            *[f"calibrated_upside_pred_{target}" for target in COUNT_TARGETS if f"calibrated_upside_pred_{target}" in future_projected.columns],
            "opponent_whiff_boost",
            "opponent_damage_risk",
            "pitcher_recent_form",
            "pitcher_damage_risk",
            "workload_risk",
            "upside_trust",
            "good_upside_shot",
            "reckless_upside_shot",
            *[
                c
                for c in future_projected.columns
                if c.startswith("regime_")
                or c.startswith("conviction_")
                or c.startswith("neutral_")
                or c.startswith("pitcher_baseline_")
                or c.startswith("opponent_context_")
                or c.startswith("season_form_")
                or c.startswith("matchup_")
                or c.startswith("park_")
                or c.startswith("recent_form_")
                or c.startswith("context_")
                or c.startswith("editorial_")
            ],
        ]
        future_out = future_projected[[c for c in future_cols if c in future_projected.columns]].copy()
        future_out = future_out.rename(
            columns={
                "component_projected_malli_score": "projected_malli_score",
                "upside_projected_malli_score": "upside_malli_score",
                "calibrated_upside_projected_malli_score": "calibrated_upside_malli_score",
            }
        )
        future_out = future_out.sort_values("calibrated_upside_malli_score", ascending=False).reset_index(drop=True)
        write_csv(future_out, latest_dir, run_dir, f"script_future_projected_malliscore_{config.project_date}.csv")
        if config.editorial_layer:
            write_csv(
                future_out[future_out["editorial_call"].ne("none")],
                latest_dir,
                run_dir,
                f"script_future_editorial_calls_{config.project_date}.csv",
            )
        print(future_out.head(5).to_string(index=False))

    run_log_rows = []
    for row in metric_rows:
        run_log_rows.append(
            {
                "run_id": config.run_id,
                "run_ts": datetime.now().isoformat(timespec="seconds"),
                "model": row["model"],
                "train_seasons": ",".join(map(str, config.train_seasons)),
                "test_season": config.test_season,
                "rows": row["rows"],
                "spearman": row["spearman"],
                "top10_ace_rate": row["top10_ace_rate"],
                "ace_recall_top10": row["ace_recall_top10"],
                "top10_actual_mean": row["top10_actual_mean"],
                "score_std": row["score_std"],
            }
        )
    append_run_log(latest_dir, run_log_rows)

    (run_dir / "run_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    (latest_dir / "script_latest_run_id.txt").write_text(config.run_id + "\n")
    write_run_readme(config, latest_dir, run_dir, summary)

    print_header("Run Complete")
    print(f"Run folder: {run_dir}")
    print("Read first: script_summary.csv, script_component_predictions.csv, script_top_projected_malliscore.csv")


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warehouse", default=os.environ.get("MLB_WAREHOUSE_DIR", str(ROOT / "data" / "warehouse" / "mlb")))
    parser.add_argument("--seasons", default=os.environ.get("MLB_MODEL_SEASONS", "2024,2025,2026"))
    parser.add_argument("--test-season", type=int, default=int(os.environ.get("MLB_MODEL_TEST_SEASON", "2026")))
    parser.add_argument(
        "--description",
        default=os.environ.get(
            "MLB_MODEL_RUN_DESCRIPTION",
            "component only projected malli score beta",
        ),
        help="Brief human-readable description saved into run metadata and used in the default run ID.",
    )
    parser.add_argument(
        "--run-id",
        default=os.environ.get("MLB_MODEL_RUN_ID"),
        help="Optional explicit run ID. Default is YYYYMMDD_HHMMSS_<description-slug>.",
    )
    parser.add_argument("--limit-files", type=int, default=int(os.environ["MLB_MODEL_LIMIT_FILES"]) if os.environ.get("MLB_MODEL_LIMIT_FILES") else None)
    parser.add_argument("--cache-version", default=os.environ.get("MLB_MODEL_CACHE_VERSION", "v6_lineup_context_2024_2025_2026"))
    parser.add_argument("--selected-features", type=int, default=int(os.environ.get("MLB_MODEL_SELECTED_FEATURES", "120")))
    parser.add_argument("--rf-estimators", type=int, default=int(os.environ.get("MLB_MODEL_RF_ESTIMATORS", "500")))
    parser.add_argument("--project-date", default=os.environ.get("MLB_MODEL_PROJECT_DATE"), help="Optional future date YYYY-MM-DD for probable-starter projections.")
    parser.add_argument("--force-rebuild-cache", action="store_true", help="Ignore cached pitch/box rows and read local warehouse files directly.")
    parser.add_argument("--ace-classifier", action="store_true", help="E1: train calibrated P(ace) classifier and add p_ace outputs/diagnostics.")
    parser.add_argument("--quantile-components", action="store_true", help="E2: train quantile-loss component models (q20/q50/q80), verify coverage, add qr scores.")
    parser.add_argument(
        "--joint-residual-simulation",
        action="store_true",
        help="E4: simulate coherent component lines with whole-outing residuals from similar historical projections.",
    )
    parser.add_argument(
        "--rolling-origin",
        action="store_true",
        help="E5: refit component models monthly using only outings completed before each test month.",
    )
    parser.add_argument(
        "--regime-model",
        action="store_true",
        help="E6: calibrated ace/normal/bust probabilities with regime-conditioned component lines.",
    )
    parser.add_argument(
        "--editorial-layer",
        action="store_true",
        help="E7: regime-weighted expectation plus matchup/park/form counterfactuals and editorial calls.",
    )
    parser.add_argument(
        "--lineup-context",
        action="store_true",
        help="E8 research ablation: confirmed historical lineup quality vs handedness and pitcher pitch mix.",
    )
    parser.add_argument(
        "--feature-routing",
        action="store_true",
        help="E9 research ablation: compact feature axes, target-specific component contracts, and shrunk tail history for regime models.",
    )
    parser.add_argument(
        "--exclude-tail-history",
        action="store_true",
        help="E9 ablation: keep compact target routing but remove shrunk ace/bust history from regime models.",
    )
    parser.add_argument(
        "--export-e7-package",
        action="store_true",
        help=(
            "Export a complete immutable E7 package from the all-history "
            "future-projection fit."
        ),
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
        help="Root directory for immutable E7 package versions.",
    )
    parser.add_argument(
        "--package-version",
        default=os.environ.get("MLB_MODEL_PACKAGE_VERSION"),
        help="Optional explicit immutable package version.",
    )
    parser.add_argument(
        "--activate-package",
        action="store_true",
        help="Atomically set current.json after the exported package verifies.",
    )
    args = parser.parse_args()
    seasons = [int(s.strip()) for s in args.seasons.split(",") if s.strip()]
    train_seasons = [s for s in seasons if s < args.test_season]
    run_id = args.run_id or make_run_id(args.description)
    return RunConfig(
        warehouse=args.warehouse,
        seasons=seasons,
        train_seasons=train_seasons,
        test_season=args.test_season,
        run_id=run_id,
        description=args.description,
        limit_files=args.limit_files,
        cache_version=args.cache_version,
        selected_features=args.selected_features,
        rf_estimators=args.rf_estimators,
        project_date=args.project_date,
        force_rebuild_cache=args.force_rebuild_cache,
        ace_classifier=args.ace_classifier,
        quantile_components=args.quantile_components,
        joint_residual_simulation=args.joint_residual_simulation,
        rolling_origin=args.rolling_origin,
        regime_model=args.regime_model,
        editorial_layer=args.editorial_layer,
        lineup_context=args.lineup_context,
        feature_routing=args.feature_routing,
        feature_routing_tail_history=not args.exclude_tail_history,
        export_e7_package=args.export_e7_package,
        package_root=args.package_root,
        package_version=args.package_version,
        activate_package=args.activate_package,
    )


def main() -> int:
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
