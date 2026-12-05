"""Utilities for auditable starter projection experiments.

The notebook should use these helpers when testing new model families.  The
contract is intentionally small: pass one prediction frame with actual labels
and a ranking score, then persist the full audit bundle for latest + run history.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ACE_CUTOFF = 59.0


@dataclass(frozen=True)
class ExperimentPaths:
    latest_dir: Path
    run_dir: Path


def ranking_summary(
    predictions: pd.DataFrame,
    *,
    score_col: str,
    actual_col: str = "actual_malli_score",
    ace_col: str = "actual_ace_level",
    top_frac: float = 0.10,
) -> pd.DataFrame:
    frame = predictions.dropna(subset=[score_col, actual_col]).copy()
    if ace_col not in frame.columns:
        frame[ace_col] = (frame[actual_col] >= ACE_CUTOFF).astype(int)
    if frame.empty:
        return pd.DataFrame()

    top_n = max(1, int(round(len(frame) * top_frac)))
    ranked = frame.sort_values(score_col, ascending=False)
    top = ranked.head(top_n)
    actual_aces = max(1, int(frame[ace_col].sum()))

    row = {
        "rows": len(frame),
        "score_col": score_col,
        "actual_col": actual_col,
        "spearman": frame[[score_col, actual_col]].corr(method="spearman").iloc[0, 1],
        "top_n": top_n,
        "top_decile_hit_rate": float(top[ace_col].mean()),
        "top_quartile_hit_rate": float(ranked.head(max(1, int(round(len(frame) * 0.25))))[ace_col].mean()),
        "ace_recall": float(top[ace_col].sum() / actual_aces),
        "ace_precision_top_n": float(top[ace_col].mean()),
        "top_n_actual_mean": float(top[actual_col].mean()),
        "all_actual_mean": float(frame[actual_col].mean()),
        "projected_mean": float(frame[score_col].mean()),
        "projected_std": float(frame[score_col].std()),
        "projected_min": float(frame[score_col].min()),
        "projected_max": float(frame[score_col].max()),
    }
    return pd.DataFrame([row])


def calibration_buckets(
    predictions: pd.DataFrame,
    *,
    prob_col: str,
    ace_col: str = "actual_ace_level",
    n_bins: int = 10,
) -> pd.DataFrame:
    frame = predictions.dropna(subset=[prob_col, ace_col]).copy()
    if frame.empty:
        return pd.DataFrame()
    frame["prob_bucket"] = pd.qcut(frame[prob_col], q=min(n_bins, frame[prob_col].nunique()), duplicates="drop")
    return (
        frame.groupby("prob_bucket", observed=True)
        .agg(
            rows=(prob_col, "size"),
            avg_probability=(prob_col, "mean"),
            actual_ace_rate=(ace_col, "mean"),
        )
        .reset_index()
    )


def diversified_top_picks(
    frame: pd.DataFrame,
    *,
    score_col: str,
    pitcher_col: str = "pitcher",
    top_n: int,
    max_picks_per_pitcher: int = 2,
) -> pd.DataFrame:
    """Greedy top-N by score with a per-pitcher cap (streaming-index style)."""
    if pitcher_col not in frame.columns:
        raise KeyError(f"Missing pitcher column: {pitcher_col}")
    data = frame.dropna(subset=[score_col]).sort_values(score_col, ascending=False)
    pitcher_counts: dict[object, int] = {}
    picked_idx: list[object] = []
    for idx, row in data.iterrows():
        pitcher = row[pitcher_col]
        count = pitcher_counts.get(pitcher, 0)
        if count >= max_picks_per_pitcher:
            continue
        picked_idx.append(idx)
        pitcher_counts[pitcher] = count + 1
        if len(picked_idx) >= top_n:
            break
    out = data.loc[picked_idx].copy()
    out["diversified_rank"] = np.arange(1, len(out) + 1)
    return out.reset_index(drop=True)


def pitcher_concentration_metrics(
    picks: pd.DataFrame,
    *,
    pitcher_col: str = "pitcher",
    label: str = "top_n",
) -> dict[str, float | int]:
    """Summarize how concentrated a pick list is across pitchers."""
    prefix = label
    if picks.empty or pitcher_col not in picks.columns:
        return {
            f"{prefix}_unique_pitchers": 0,
            f"{prefix}_max_pitcher_picks": 0,
            f"{prefix}_top_pitcher_share": np.nan,
            f"{prefix}_pitcher_concentration": np.nan,
        }
    counts = picks.groupby(pitcher_col).size()
    n = len(picks)
    shares = counts / n
    return {
        f"{prefix}_unique_pitchers": int(counts.shape[0]),
        f"{prefix}_max_pitcher_picks": int(counts.max()),
        f"{prefix}_top_pitcher_share": float(shares.max()),
        f"{prefix}_pitcher_concentration": float((shares**2).sum()),
    }


def picks_ranking_metrics(
    picks: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    actual_col: str = "actual_malli_score",
    ace_col: str = "actual_ace_level",
    pitcher_col: str = "pitcher",
    label: str = "top_n",
) -> dict[str, float | int]:
    """Ranking quality for an explicit pick list (e.g. diversified top 20)."""
    uni = universe.copy()
    if ace_col not in uni.columns and actual_col in uni.columns:
        uni[ace_col] = (uni[actual_col] >= ACE_CUTOFF).astype(int)
    pick = picks.copy()
    if ace_col not in pick.columns and actual_col in pick.columns:
        pick[ace_col] = (pick[actual_col] >= ACE_CUTOFF).astype(int)

    n_aces = int(uni[ace_col].sum())
    n_aces_in_picks = int(pick[ace_col].sum())
    metrics: dict[str, float | int] = {
        "rows": len(uni),
        "top_n": len(pick),
        "ace_precision_top_n": float(pick[ace_col].mean()) if len(pick) else np.nan,
        "ace_recall": float(n_aces_in_picks / n_aces) if n_aces else np.nan,
        "top_n_actual_mean": float(pick[actual_col].mean()) if len(pick) and actual_col in pick else np.nan,
        "all_actual_mean": float(uni[actual_col].mean()) if actual_col in uni else np.nan,
    }
    metrics.update(pitcher_concentration_metrics(pick, pitcher_col=pitcher_col, label=label))
    return metrics


def concentration_table(
    predictions: pd.DataFrame,
    *,
    score_col: str,
    group_col: str,
    actual_col: str = "actual_malli_score",
    ace_col: str = "actual_ace_level",
    top_frac: float = 0.10,
) -> pd.DataFrame:
    if group_col not in predictions.columns:
        return pd.DataFrame()
    frame = predictions.dropna(subset=[score_col, actual_col]).copy()
    if ace_col not in frame.columns:
        frame[ace_col] = (frame[actual_col] >= ACE_CUTOFF).astype(int)
    top_n = max(1, int(round(len(frame) * top_frac)))
    top = frame.sort_values(score_col, ascending=False).head(top_n)
    all_counts = frame.groupby(group_col).size().rename("all_starts")
    top_counts = top.groupby(group_col).size().rename("top_picks")
    top_ace = top.groupby(group_col)[ace_col].mean().rename("top_ace_rate")
    all_ace = frame.groupby(group_col)[ace_col].mean().rename("all_ace_rate")
    top_score = top.groupby(group_col)[score_col].mean().rename("avg_top_score")
    out = pd.concat([top_counts, all_counts, top_ace, all_ace, top_score], axis=1).fillna(0)
    out["top_share"] = out["top_picks"] / max(1, len(top))
    return out.reset_index().sort_values(["top_picks", "avg_top_score"], ascending=False)


def save_experiment_bundle(
    predictions: pd.DataFrame,
    *,
    experiment_name: str,
    score_col: str,
    paths: ExperimentPaths,
    actual_col: str = "actual_malli_score",
    ace_col: str = "actual_ace_level",
    identity_cols: tuple[str, ...] = ("pitcher_name", "pitcher_team", "opponent"),
) -> dict[str, Path]:
    """Persist latest + immutable run copies for one projection experiment."""
    paths.latest_dir.mkdir(parents=True, exist_ok=True)
    paths.run_dir.mkdir(parents=True, exist_ok=True)

    frame = predictions.copy()
    if ace_col not in frame.columns and actual_col in frame.columns:
        frame[ace_col] = (frame[actual_col] >= ACE_CUTOFF).astype(int)

    outputs: dict[str, pd.DataFrame] = {}
    outputs[f"{experiment_name}_summary"] = ranking_summary(frame, score_col=score_col, actual_col=actual_col, ace_col=ace_col)
    outputs[f"{experiment_name}_predictions"] = frame
    outputs[f"{experiment_name}_top_picks"] = frame.sort_values(score_col, ascending=False).head(max(1, int(round(len(frame) * 0.10))))
    outputs[f"{experiment_name}_false_positives"] = outputs[f"{experiment_name}_top_picks"].query(f"{ace_col} == 0").copy()
    outputs[f"{experiment_name}_missed_aces"] = (
        frame.query(f"{ace_col} == 1").sort_values(score_col, ascending=True).head(50).copy()
    )
    if frame[score_col].between(0, 1).all():
        outputs[f"{experiment_name}_calibration"] = calibration_buckets(frame, prob_col=score_col, ace_col=ace_col)
    for col in identity_cols:
        outputs[f"{experiment_name}_concentration_{col}"] = concentration_table(
            frame,
            score_col=score_col,
            group_col=col,
            actual_col=actual_col,
            ace_col=ace_col,
        )

    written: dict[str, Path] = {}
    for stem, df in outputs.items():
        safe = stem.replace(" ", "_").lower()
        latest_path = paths.latest_dir / f"{safe}.csv"
        run_path = paths.run_dir / f"{safe}.csv"
        df.to_csv(latest_path, index=False)
        df.to_csv(run_path, index=False)
        written[stem] = run_path
    return written
