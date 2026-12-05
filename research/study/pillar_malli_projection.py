"""Pillar-based MalliScore projection helpers for starter outing research."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.pitching_performances.malli_score import (
    OutingRawMetrics,
    default_league_norms,
    malliscore_v2,
)

LEAGUE = {
    "k_rate": 0.225,
    "walk_rate": 0.085,
    "hit_rate": 0.225,
    "hr_rate": 0.032,
    "hard_hit_rate": 0.400,
    "xwoba": 0.320,
    "swstr_rate": 0.115,
    "called_strike_rate": 0.180,
    "chase_rate": 0.280,
}

PILLAR_KEYS = ("dominance", "run_prevention", "workload", "core", "malli_score")


def _blend(value, fallback, sample, full_sample):
    try:
        val = float(value)
        if math.isnan(val):
            raise ValueError
    except (TypeError, ValueError):
        val = float(fallback)
    n = max(0.0, float(sample or 0))
    weight = min(1.0, n / max(float(full_sample), 1.0))
    return val * weight + float(fallback) * (1.0 - weight)


def _clamp(value, lo, hi):
    try:
        val = float(value)
        if math.isnan(val):
            return (lo + hi) / 2.0
    except (TypeError, ValueError):
        return (lo + hi) / 2.0
    return max(lo, min(hi, val))


def legacy_raw_metrics_from_row(row: pd.Series) -> OutingRawMetrics:
    """Build legacy-implied OutingRawMetrics (paper stats) from feature row."""
    h = float(row.get("history_starts") or 5)
    n_bf = h * float(row.get("pitcher_batters_faced_roll10") or 22)
    n_pit = h * float(row.get("pitcher_pitches_roll10") or 85)
    p_k = _blend(row.get("pitcher_k_rate_roll10"), LEAGUE["k_rate"], n_bf, 90)
    p_bb = _blend(row.get("pitcher_bb_rate_roll10"), LEAGUE["walk_rate"], n_bf, 90)
    p_hit = _blend(row.get("pitcher_hit_rate_roll10"), LEAGUE["hit_rate"], n_bf, 90)
    p_hr = _blend(row.get("pitcher_hr_rate_roll10"), LEAGUE["hr_rate"], n_bf, 90)
    p_xwoba = _blend(row.get("pitcher_xwoba_allowed_roll10"), LEAGUE["xwoba"], n_bf, 90)
    p_swstr = _blend((row.get("pitcher_swstr_pct_roll10") or 0) / 100, LEAGUE["swstr_rate"], n_pit, 350)
    p_called = _blend(
        (row.get("pitcher_called_strike_pct_roll10") or 0) / 100,
        LEAGUE["called_strike_rate"],
        n_pit,
        350,
    )
    p_chase = _blend((row.get("pitcher_chase_pct_roll10") or 0) / 100, LEAGUE["chase_rate"], n_pit, 140)
    p_bf_pg = _blend(row.get("pitcher_batters_faced_roll10"), 22.5, n_bf, 90)
    opp_n = 180
    o_k = _blend(
        row.get("opp_allowed_k_rate_roll30_matchup") or row.get("opp_allowed_k_rate_roll30"),
        LEAGUE["k_rate"],
        opp_n,
        180,
    )
    o_bb = _blend(
        row.get("opp_allowed_bb_rate_roll30_matchup") or row.get("opp_allowed_bb_rate_roll30"),
        LEAGUE["walk_rate"],
        opp_n,
        180,
    )
    o_hit = _blend(
        row.get("opp_allowed_hit_rate_roll30_matchup") or row.get("opp_allowed_hit_rate_roll30"),
        LEAGUE["hit_rate"],
        opp_n,
        180,
    )
    o_hr = _blend(
        row.get("opp_allowed_hr_rate_roll30_matchup") or row.get("opp_allowed_hr_rate_roll30"),
        LEAGUE["hr_rate"],
        opp_n,
        180,
    )
    o_xwoba = _blend(
        row.get("opp_allowed_xwoba_allowed_roll30_matchup") or row.get("opp_allowed_xwoba_allowed_roll30"),
        LEAGUE["xwoba"],
        opp_n,
        180,
    )
    o_chase = _blend(
        (row.get("opp_allowed_chase_pct_roll30_matchup") or row.get("opp_allowed_chase_pct_roll30") or 0) / 100,
        LEAGUE["chase_rate"],
        opp_n,
        180,
    )
    o_hard = LEAGUE["hard_hit_rate"]
    batters_faced = _clamp(p_bf_pg, 14.0, 29.0)
    pitches = _clamp(batters_faced * 3.9, 55.0, 105.0)
    k_rate = _clamp(p_k + (o_k - LEAGUE["k_rate"]) * 0.35 + (p_swstr - LEAGUE["swstr_rate"]) * 0.25, 0.10, 0.42)
    bb_rate = _clamp(p_bb * 0.70 + o_bb * 0.30, 0.035, 0.16)
    hit_rate = _clamp(p_hit * 0.68 + o_hit * 0.32 + (o_hard - LEAGUE["hard_hit_rate"]) * 0.08, 0.14, 0.34)
    hr_rate = _clamp(p_hr * 0.65 + o_hr * 0.35 + (o_xwoba - LEAGUE["xwoba"]) * 0.06, 0.005, 0.085)
    xwoba = _clamp(p_xwoba * 0.65 + o_xwoba * 0.35 + (o_hard - LEAGUE["hard_hit_rate"]) * 0.08, 0.240, 0.430)
    swstr_rate = _clamp(p_swstr + (o_k - LEAGUE["k_rate"]) * 0.08, 0.055, 0.230)
    called_rate = _clamp(
        p_called + (k_rate - LEAGUE["k_rate"]) * 0.04 - (bb_rate - LEAGUE["walk_rate"]) * 0.03,
        0.080,
        0.280,
    )
    chase_rate = _clamp(p_chase * 0.70 + o_chase * 0.30 + (p_swstr - LEAGUE["swstr_rate"]) * 0.15, 0.150, 0.480)
    ip = _clamp(batters_faced / 4.25, 3.0, 7.0)
    hr = batters_faced * hr_rate
    walks = batters_faced * bb_rate
    hits = batters_faced * hit_rate
    er = _clamp((xwoba - 0.250) * 12.5 + hr * 0.75, 0.2, 6.5)
    whip = (walks + hits) / ip if ip > 0 else 0.0
    return OutingRawMetrics(
        swstr_pct=swstr_rate * 100.0,
        called_strike_pct=called_rate * 100.0,
        chase_pct=chase_rate * 100.0,
        xwoba_allowed=xwoba,
        game_whip=whip,
        earned_runs=er,
        home_runs=hr,
        pitches=int(round(pitches)),
        outs=max(1, int(round(ip * 3.0))),
    )


def actual_raw_metrics_from_row(row: pd.Series) -> OutingRawMetrics:
    """Build OutingRawMetrics from actual outing count/process columns."""
    outs = max(1, int(round(float(row.get("outs") or 15))))
    ip = outs / 3.0
    whip = (float(row.get("hits") or 0) + float(row.get("walks") or 0)) / ip if ip > 0 else float("nan")
    return OutingRawMetrics(
        swstr_pct=float(row.get("swstr_pct") or 0.0),
        called_strike_pct=float(row.get("called_strike_pct") or 0.0),
        chase_pct=float(row.get("chase_pct") or 0.0),
        xwoba_allowed=float(row.get("xwoba_allowed") or 0.320),
        game_whip=float(whip) if whip == whip else 1.3,
        earned_runs=max(0, int(round(float(row.get("earned_runs") or 0)))),
        home_runs=max(0, int(round(float(row.get("home_runs") or 0)))),
        pitches=max(1, int(round(float(row.get("pitches") or 85)))),
        outs=outs,
    )


def _pillars_dict_from_malliscore(result: dict[str, Any]) -> dict[str, float]:
    return {
        "dominance": float(result["dominance_score"]),
        "run_prevention": float(result["run_prevention_score"]),
        "workload": float(result["workload"]),
        "core": float(result["core_score"]),
        "malli_score": float(result["malli_score"]),
    }


def paper_pillars_from_row(row: pd.Series, norms=None) -> dict[str, float]:
    """Legacy-implied paper pillars via malliscore_v2."""
    raw = legacy_raw_metrics_from_row(row)
    result = malliscore_v2(raw, norms or default_league_norms())
    return _pillars_dict_from_malliscore(result)


def actual_pillars_from_row(row: pd.Series, norms=None) -> dict[str, float]:
    """Actual outing pillars via malliscore_v2."""
    raw = actual_raw_metrics_from_row(row)
    result = malliscore_v2(raw, norms or default_league_norms())
    return _pillars_dict_from_malliscore(result)


def malli_from_pillars(dominance: float, run_prevention: float, workload: float) -> float:
    """Recompute final MalliScore from adjusted pillar indices."""
    dom = _clamp(dominance, 0.0, 100.0)
    rp = _clamp(run_prevention, 0.0, 100.0)
    wl = _clamp(workload, 0.5, 1.15)
    if dom <= 0 or rp <= 0:
        core = 0.0
    else:
        core = 2.0 * dom * rp / (dom + rp)
    return _clamp(core * wl, 0.0, 100.0)


def apply_pillar_deltas(paper_pillars: dict[str, float], deltas: dict[str, float]) -> dict[str, float]:
    """Apply ML deltas to dominance/run_prevention/workload then recompute malli."""
    dom = _clamp(paper_pillars["dominance"] + float(deltas.get("dominance", 0.0)), 0.0, 100.0)
    rp = _clamp(paper_pillars["run_prevention"] + float(deltas.get("run_prevention", 0.0)), 0.0, 100.0)
    wl = _clamp(paper_pillars["workload"] + float(deltas.get("workload", 0.0)), 0.5, 1.15)
    core = 0.0 if dom <= 0 or rp <= 0 else 2.0 * dom * rp / (dom + rp)
    malli = _clamp(core * wl, 0.0, 100.0)
    return {
        "dominance": dom,
        "run_prevention": rp,
        "workload": wl,
        "core": core,
        "malli_score": malli,
    }


def legacy_score_from_row(row: pd.Series, norms=None) -> float:
    """Paper MalliScore scalar (legacy project line)."""
    return paper_pillars_from_row(row, norms=norms)["malli_score"]


def _safe_delta(frame: pd.DataFrame, left: str, right: str, out: str) -> str | None:
    if left in frame.columns and right in frame.columns:
        frame[out] = frame[left] - frame[right]
        return out
    return None


def add_divergence_features(frame: pd.DataFrame) -> list[str]:
    """Contrast features: form inflection, opponent cooling, matchup gaps, skill edges."""
    created: list[str] = []

    def _add(left: str, right: str, out: str) -> None:
        name = _safe_delta(frame, left, right, out)
        if name:
            created.append(name)

    # Pitcher form inflection (short vs medium roll).
    for metric in (
        ("pitcher_k_rate_roll5", "pitcher_k_rate_roll10", "div_pitcher_k_rate_roll5_minus_roll10"),
        ("pitcher_swstr_pct_roll5", "pitcher_swstr_pct_roll10", "div_pitcher_swstr_roll5_minus_roll10"),
        ("pitcher_chase_pct_roll5", "pitcher_chase_pct_roll10", "div_pitcher_chase_roll5_minus_roll10"),
        ("pitcher_xwoba_allowed_roll5", "pitcher_xwoba_allowed_roll10", "div_pitcher_xwoba_roll5_minus_roll10"),
        ("pitcher_bb_rate_roll5", "pitcher_bb_rate_roll10", "div_pitcher_bb_rate_roll5_minus_roll10"),
        ("pitcher_hit_rate_roll5", "pitcher_hit_rate_roll10", "div_pitcher_hit_rate_roll5_minus_roll10"),
        ("pitcher_hr_rate_roll5", "pitcher_hr_rate_roll10", "div_pitcher_hr_rate_roll5_minus_roll10"),
        ("pitcher_er_rate_roll5", "pitcher_er_rate_roll10", "div_pitcher_er_rate_roll5_minus_roll10"),
        ("pitcher_outs_roll5", "pitcher_outs_roll10", "div_pitcher_outs_roll5_minus_roll10"),
    ):
        _add(*metric)

    # Opponent recent cooling (short vs long allowed rates).
    for metric in (
        ("opp_allowed_k_rate_roll10", "opp_allowed_k_rate_roll30", "div_opp_k_rate_roll10_minus_roll30"),
        ("opp_allowed_bb_rate_roll10", "opp_allowed_bb_rate_roll30", "div_opp_bb_rate_roll10_minus_roll30"),
        ("opp_allowed_hit_rate_roll10", "opp_allowed_hit_rate_roll30", "div_opp_hit_rate_roll10_minus_roll30"),
        ("opp_allowed_hr_rate_roll10", "opp_allowed_hr_rate_roll30", "div_opp_hr_rate_roll10_minus_roll30"),
        ("opp_allowed_swstr_pct_roll10", "opp_allowed_swstr_pct_roll30", "div_opp_swstr_roll10_minus_roll30"),
        ("opp_allowed_chase_pct_roll10", "opp_allowed_chase_pct_roll30", "div_opp_chase_roll10_minus_roll30"),
    ):
        _add(*metric)

    # Matchup split vs overall opponent profile (paper undersell signal).
    for metric in (
        ("opp_allowed_k_rate_roll30_matchup", "opp_allowed_k_rate_roll30", "div_opp_k_matchup_minus_overall"),
        ("opp_allowed_bb_rate_roll30_matchup", "opp_allowed_bb_rate_roll30", "div_opp_bb_matchup_minus_overall"),
        ("opp_allowed_hr_rate_roll30_matchup", "opp_allowed_hr_rate_roll30", "div_opp_hr_matchup_minus_overall"),
        ("opp_allowed_called_strike_pct_roll30_matchup", "opp_allowed_called_strike_pct_roll30", "div_opp_called_matchup_minus_overall"),
        ("opp_allowed_chase_pct_roll30_matchup", "opp_allowed_chase_pct_roll30", "div_opp_chase_matchup_minus_overall"),
    ):
        _add(*metric)

    if "opp_allowed_xwoba_allowed_roll30_matchup" in frame.columns and "opp_allowed_xwoba_allowed_roll30" in frame.columns:
        _add(
            "opp_allowed_xwoba_allowed_roll30_matchup",
            "opp_allowed_xwoba_allowed_roll30",
            "div_opp_xwoba_matchup_minus_overall",
        )
    elif "opp_allowed_xwoba_allowed_roll10_vs_L" in frame.columns and "opp_allowed_xwoba_allowed_roll30_vs_L" in frame.columns:
        _add(
            "opp_allowed_xwoba_allowed_roll10_vs_L",
            "opp_allowed_xwoba_allowed_roll30_vs_L",
            "div_opp_xwoba_roll10_minus_roll30_vs_L",
        )

    # Skill-vs-weakness interaction edges.
    if "pitcher_swstr_pct_roll10" in frame.columns and "opp_allowed_swstr_pct_roll30" in frame.columns:
        frame["edge_pitcher_swstr_minus_opp_swstr_allowed"] = (
            frame["pitcher_swstr_pct_roll10"] - frame["opp_allowed_swstr_pct_roll30"]
        )
        created.append("edge_pitcher_swstr_minus_opp_swstr_allowed")
    if "pitcher_k_rate_roll10" in frame.columns and "opp_allowed_k_rate_roll30" in frame.columns:
        frame["edge_pitcher_k_rate_minus_opp_k_allowed"] = (
            frame["pitcher_k_rate_roll10"] - frame["opp_allowed_k_rate_roll30"]
        )
        created.append("edge_pitcher_k_rate_minus_opp_k_allowed")
    if "pitcher_chase_pct_roll10" in frame.columns and "opp_allowed_chase_pct_roll30" in frame.columns:
        frame["edge_pitcher_chase_minus_opp_chase_allowed"] = (
            frame["pitcher_chase_pct_roll10"] - frame["opp_allowed_chase_pct_roll30"]
        )
        created.append("edge_pitcher_chase_minus_opp_chase_allowed")
    if "pitcher_xwoba_allowed_roll10" in frame.columns and "opp_allowed_xwoba_allowed_roll30" in frame.columns:
        frame["edge_opp_xwoba_minus_pitcher_xwoba"] = (
            frame["opp_allowed_xwoba_allowed_roll30"] - frame["pitcher_xwoba_allowed_roll10"]
        )
        created.append("edge_opp_xwoba_minus_pitcher_xwoba")

    # Leash / workload context.
    if "team_starter_outs_roll30" in frame.columns and "pitcher_outs_roll10" in frame.columns:
        _add("team_starter_outs_roll30", "pitcher_outs_roll10", "div_team_leash_outs_minus_pitcher_outs")

    return created


DOMINANCE_DIVERGENCE_FEATURES = [
    "div_pitcher_swstr_roll5_minus_roll10",
    "div_pitcher_chase_roll5_minus_roll10",
    "div_pitcher_k_rate_roll5_minus_roll10",
    "div_pitcher_xwoba_roll5_minus_roll10",
    "div_opp_k_rate_roll10_minus_roll30",
    "div_opp_swstr_roll10_minus_roll30",
    "div_opp_k_matchup_minus_overall",
    "div_opp_chase_matchup_minus_overall",
    "div_opp_called_matchup_minus_overall",
    "edge_pitcher_swstr_minus_opp_swstr_allowed",
    "edge_pitcher_k_rate_minus_opp_k_allowed",
    "edge_pitcher_chase_minus_opp_chase_allowed",
]

RUN_PREVENTION_DIVERGENCE_FEATURES = [
    "div_pitcher_xwoba_roll5_minus_roll10",
    "div_pitcher_hit_rate_roll5_minus_roll10",
    "div_pitcher_hr_rate_roll5_minus_roll10",
    "div_pitcher_er_rate_roll5_minus_roll10",
    "div_pitcher_bb_rate_roll5_minus_roll10",
    "div_opp_hit_rate_roll10_minus_roll30",
    "div_opp_hr_rate_roll10_minus_roll30",
    "div_opp_bb_rate_roll10_minus_roll30",
    "div_opp_xwoba_matchup_minus_overall",
    "div_opp_hr_matchup_minus_overall",
    "div_opp_bb_matchup_minus_overall",
    "edge_opp_xwoba_minus_pitcher_xwoba",
]

WORKLOAD_DIVERGENCE_FEATURES = [
    "div_pitcher_outs_roll5_minus_roll10",
    "div_team_leash_outs_minus_pitcher_outs",
]


def pillar_feature_sets(
    frame: pd.DataFrame,
    base_features: list[str],
    *,
    categorical_features: tuple[str, ...] = ("p_throws", "is_home"),
) -> dict[str, list[str]]:
    """Base selected features + pillar-specific divergence columns present in frame."""
    divergence_created = add_divergence_features(frame)
    numeric_base = [c for c in base_features if c not in categorical_features]
    cat_base = [c for c in base_features if c in categorical_features]

    def _extend(extra: list[str]) -> list[str]:
        numeric = list(dict.fromkeys(numeric_base + [c for c in extra if c in frame.columns]))
        return numeric + [c for c in cat_base if c in frame.columns]

    return {
        "divergence_created": divergence_created,
        "dominance": _extend(DOMINANCE_DIVERGENCE_FEATURES),
        "run_prevention": _extend(RUN_PREVENTION_DIVERGENCE_FEATURES),
        "workload": _extend(WORKLOAD_DIVERGENCE_FEATURES),
    }