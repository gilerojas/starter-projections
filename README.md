# Starter projections

In a time-ordered replay of 3,515 starts through August 13, 2026, the group with at least a 25% forecast ace chance reached that level 30.8% of the time, versus 15.4% across all starts.

![How pregame inputs feed component predictions and calibrated outing probabilities](starter-board.png)

What can a fan learn about a start before first pitch? Component models estimate an expected line and MalliScore. A separate calibrated classifier estimates the chances of an ace outing (59+) or a bust (below 30).

## Run it

Use Python 3.13. The tests exercise feature construction, package handling and slate inputs.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_starter_projection_experiment.py --help
```

To run a replay, supply your own warehouse with `<season>/regular_season/raw` MLB feeds and `<season>/regular_season/pitches_enriched` parquets:

```sh
python scripts/run_starter_projection_experiment.py --warehouse ./warehouse --seasons 2024,2025,2026 --test-season 2026 --rolling-origin --regime-model --editorial-layer
```

Use `scripts/train_e7_package.py --help` for package training and `scripts/predict_starter_slate.py --help` for pregame inference. The original warehouse, saved replay rows and fitted packages are excluded. The shared scoring and outing code retains its MLB history. The training and inference scripts were still untracked in MLB and enter this repository with their actual import date.

## Limits

136 of 442 flagged starts were aces; 306 were not. These retrospective results describe the version and window tested. The forecasts use pregame information and cannot account for a late scratch. Next: track the same thresholds prospectively over a full season.

[Mallitalytics](https://mallitalytics.com) · [Projection methodology](https://mallitalytics.com/analysis/how-a-starter-becomes-three-numbers)
