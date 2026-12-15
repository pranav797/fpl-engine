"""Phase 7: HTTP API + the built dashboard (web/dist).

Public-deployment guards: Cloud Run runs at most one instance, so these in-process counters are
global. They bound the worst case of anyone hammering the public URL:
  - every request: PER_MINUTE and PER_DAY quotas (bounds outbound data, the meter a Cloud Run
    spend cap doesn't cover)
  - /api/recommend (the only expensive call, ~90 vCPU-seconds): one at a time, RECOMMEND_PER_DAY
    a day -> a month of abuse stays inside Cloud Run's free 180k vCPU-seconds.

Run: uv run uvicorn fpl.api:app --port 8000
"""

import threading
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from fpl.ingest import OUT
from fpl.recommend import recommend

PER_MINUTE, PER_DAY, RECOMMEND_PER_DAY = 60, 1000, 30

app = FastAPI(title="FPL Intelligence", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1000)
WEB = Path(__file__).resolve().parent.parent / "web" / "dist"


class Quota:
    """Fixed-window counter: allow() is False once `limit` hits land in the current window."""

    def __init__(self, limit: int, seconds: int):
        self.limit, self.seconds, self.window, self.count = limit, seconds, -1, 0
        self.lock = threading.Lock()

    def allow(self, now: float | None = None) -> bool:
        w = int((time.time() if now is None else now) // self.seconds)
        with self.lock:
            if w != self.window:
                self.window, self.count = w, 0
            self.count += 1
            return self.count <= self.limit


quotas = [Quota(PER_MINUTE, 60), Quota(PER_DAY, 86400)]
recommend_quota, solving = Quota(RECOMMEND_PER_DAY, 86400), threading.Lock()


@app.middleware("http")
async def throttle(request: Request, call_next):
    if not all(q.allow() for q in quotas):
        return PlainTextResponse("Too many requests, try again later.", 429)
    return await call_next(request)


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
def recommend_team(entry: int = PathParam(ge=1, le=100_000_000),
                   horizon: int = Query(5, ge=1, le=5),
                   risk: float = Query(0.0, ge=0, le=2)) -> dict:
    if not solving.acquire(blocking=False):
        raise HTTPException(429, "Another plan is being computed. Try again in a minute.")
    try:
        if not recommend_quota.allow():
            raise HTTPException(429, "Daily plan limit reached. Try again tomorrow.")
        return recommend(entry, horizon, risk)
    except HTTPException:
        raise
    except Exception as e:  # unknown/private entry or FPL API down; don't leak internals
        raise HTTPException(400, f"Could not build a plan for team {entry}.") from e
    finally:
        solving.release()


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
