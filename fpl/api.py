"""Phase 7: HTTP API + the built dashboard (web/dist).

Run: uv run uvicorn fpl.api:app --port 8000
"""

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from fpl.ingest import OUT
from fpl.recommend import recommend

app = FastAPI(title="FPL Intelligence")
WEB = Path(__file__).resolve().parent.parent / "web" / "dist"


@app.get("/api/players")
def players(horizon: int = Query(5, ge=1, le=5)) -> list[dict]:
    """Expected points per player: next GW and summed over `horizon` GWs."""
    p = pd.read_parquet(OUT / "predictions.parquet")
    gws = sorted(p["gw"].unique())[:horizon]
    p = p[p["gw"].isin(gws)]
    keys = ["element", "web_name", "position", "team_name", "now_cost", "status",
            "selected_by_percent"]
    out = p.groupby(keys, as_index=False).agg(xp=("xp", "sum"))
    nxt = p[p["gw"] == gws[0]].groupby("element")["xp"].sum().rename("xp_next")
    out = out.join(nxt, on="element").fillna({"xp_next": 0})
    return out.sort_values("xp", ascending=False).round(2).to_dict("records")


@app.get("/api/recommend/{entry}")
def recommend_team(entry: int, horizon: int = Query(5, ge=1, le=5),
                   risk: float = Query(0.0, ge=0, le=2)) -> dict:
    try:
        return recommend(entry, horizon, risk)
    except Exception as e:  # unknown entry, private API change, infeasible squad
        raise HTTPException(400, f"could not build a plan for team {entry}: {e}") from e


@app.get("/api/backtest")
def backtest() -> list[dict]:
    path = OUT / "backtest.parquet"
    if not path.exists():
        raise HTTPException(404, "run `python -m fpl.backtest` first")
    b = pd.read_parquet(path).sort_values(["season", "strategy", "gw"])
    b["cumulative"] = b.groupby(["season", "strategy"])["points"].cumsum()
    return b[["season", "strategy", "gw", "points", "cumulative"]].round(1).to_dict("records")


if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
