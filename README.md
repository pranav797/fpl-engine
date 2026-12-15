# FPL Intelligence

A decision engine for Fantasy Premier League. Every Gameweek it predicts each player's expected
points for the next five GWs, then solves for the transfers, starting XI and captain that
maximize them under all FPL rules, and explains each recommendation.

- **Data:** every player-fixture since 2016-17 (264k rows) from the
  [vaastav dataset](https://github.com/vaastav/Fantasy-Premier-League), plus the live FPL API.
- **Features:** 51 point-in-time features (rolling form, minutes, xG/xA, team and opponent
  strength). A test checks that nothing from the deadline GW or later leaks in.
- **Models:** LightGBM, two ways. *Direct* predicts points. *Decomposed* predicts each scoring
  event (appearance, 60 mins, goals, assists, clean sheet, saves, bonus, defensive contribution,
  cards), then applies the current scoring rules, so it explains itself and survives rule
  changes. Quantile models (q10/q90) give the risk and upside.
- **Optimizer:** one mixed-integer program (OR-Tools + HiGHS) over a 5-GW horizon. It handles
  budget, selling prices, 2/5/5/3 squad, max 3 per club, a valid XI, captain, free-transfer
  banking (max 5) and -4 hits.
- **Recommendations:** loads any public team by ID. It compares the best plan when making 0, 1,
  2 or any number of transfers, with a reason for each move and a risk-aversion knob.
- **Backtester:** replays whole seasons GW by GW with models that never saw them.

## Results

**Prediction accuracy** (test season 2025-26, next GW, per player-fixture;
[full model card](reports/model.md))

| model | MAE | rank correlation |
|---|---|---|
| decomposed (used) | **0.989** | 0.698 |
| direct | 1.007 | 0.697 |
| last-5 average | 1.049 | 0.727 |
| FPL's own xP | 1.070 | **0.760** |

**Season replay** (no chips; [full report](reports/backtest.md))

| strategy | 2025-26 (38 GWs) | 2026-27 (GW1-14) |
|---|---|---|
| engine (5-GW optimizer) | **1956** | 688 |
| engine, hits valued at 8 | 1945 | **739** |
| greedy (next GW only) | 1900 | 697 |
| last-5 form | 1951 | 626 |
| points per £m | 1772 | 671 |
| random squad | 792 | 326 |
| average real manager (with chips) | n/a | 735 |

In short, the engine beats naive baselines comfortably, but it is only level with simple form
picks and with the average manager. Its point predictions are the most accurate, yet FPL's own
xP ranks players better. FPL's xP sees injury news that historical data can't. Also, being
optimistic about small gains makes the 5-GW engine take hits that don't always pay off. Next
steps, in order: a better minutes model, weekly retraining, and chip planning.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Node 24.

```sh
uv sync
uv run python -m fpl.ingest                 # data, ~1 min
uv run python -m fpl.model                  # train + evaluate + predict, ~25 min
uv run python -m fpl.recommend <team_id>    # plan for your team (CLI)
uv run python -m fpl.backtest [team_id]     # season replay, ~30 min

cd web && npm ci && npm run build && cd ..
uv run uvicorn fpl.api:app --port 8000      # dashboard at http://localhost:8000
```

Weekly refresh after each deadline (new data, saved models, ~2 min):

```sh
uv run python -m fpl.ingest && uv run python -m fpl.model --predict
```

### Docker

```sh
docker build -t fpl-engine .
docker run -p 8000:8000 -v "$PWD/data:/app/data" fpl-engine
docker run -v "$PWD/data:/app/data" fpl-engine sh -c "python -m fpl.ingest && python -m fpl.model --predict"
```

Run the second command from a scheduler (cron, or a scheduled container task) after each GW
deadline.

### Cloud Run (public, spend-capped)

See [DEPLOY.md](DEPLOY.md). It covers a public URL on Google Cloud Run, a twice-weekly
refresh and deploy from GitHub Actions, and layered limits (in-app quotas, one instance, a $1
spend cap) that keep even sustained abuse inside the free tier.

## Layout

```
fpl/ingest.py     data pipeline, team loader, FPL transfer rules
fpl/features.py   point-in-time features (shared by training and live prediction)
fpl/model.py      LightGBM models, evaluation, model card, predictions
fpl/optimize.py   multi-GW MILP: squad, XI, captain, transfers
fpl/recommend.py  ranked plans with explanations
fpl/backtest.py   season simulator and baselines
fpl/api.py        FastAPI: /api/players, /api/recommend/{id}, /api/backtest
web/              React dashboard
```
