# FPL Intelligence: Project Plan

## Overview

**Purpose:** A decision engine for Fantasy Premier League managers. Each Gameweek it recommends the
transfers, starting XI and captain that maximize expected points over a rolling 1–5 GW horizon,
and it explains each recommendation and its risk.

**Includes:**
1. **Data pipeline:** live FPL API + historical seasons in a point-in-time store.
2. **Points prediction:** LightGBM/XGBoost expected points for the next 1–5 GWs, with uncertainty.
3. **Optimizer:** one MILP (OR-Tools) for squad, XI, captain and transfers under all FPL rules.
4. **Ranking + explanations:** top-K plans ranked by expected points, risk and transfer cost.
5. **Backtesting:** season replay vs baselines and real managers, to prove it adds value.
6. **Serving + UI:** FastAPI + React dashboard, Docker deploy.

## Phases

| # | Phase | Done when |
|---|---|---|
| 0 | Setup | repo, deps, lint/test tooling |
| 1 | Data ingestion | one command rebuilds `data/processed/player_gw.parquet` for all seasons; no duplicate rows |
| 2 | Features | leakage test passes: GW *t* features use only data before the GW *t* deadline |
| 3 | Models | direct vs decomposed (minutes × per-90 rates × scoring) model; MAE/RMSE/Spearman vs last-5-avg and `ep_next`; quantiles calibrated |
| 4 | Optimizer | every output legal; hits only when they gain more than 4 xPts; greedy vs multi-GW modes |
| 5 | Ranking + explanations | top-K plans, risk slider (E − λσ), plain-language reasons |
| 6 | Backtester | one command replays a season vs random / pts-per-£m / greedy / real managers |
| 7 | API + dashboard | team ID in → plan out; pitch view, transfer cards, backtest charts |
| 8 | Deploy | docker-compose, CI, post-deadline scheduled refresh, live MAE tracking |

## Decisions

- No collaborative filtering: there is no user–item data. The optimizer + ranking covers recommendations.
- Squad selection and transfers are one MILP, not separate engines.
- Parquet first; Postgres only when the API needs persistence.
- LSTM/TFT and chip strategy are stretch goals, kept only if the backtest shows they help.
- Store scoring components, not just points: the rules change between seasons (e.g. 2025/26 defensive contributions).

## Data sources

- FPL API (no auth): `bootstrap-static/`, `fixtures/`, `element-summary/{id}/`, `entry/{id}/event/{gw}/picks/`
- Historical: `github.com/vaastav/Fantasy-Premier-League` (per-GW CSVs, 2016/17 onward)
- xG/xA: in the FPL API since 2022/23
