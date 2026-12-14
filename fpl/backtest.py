"""Phase 6: replay seasons GW by GW and score each strategy with the points that actually happened.

Every decision at GW o uses only pre-deadline features and models that never saw the season
(data/models/eval, trained on seasons before 2024-25). Fresh £100m squad at GW1, then weekly
transfers with free-transfer banking, -4 hits, selling-price rules, auto-subs and vice-captain.
Chips are not played.

Run: uv run python -m fpl.backtest [entry_id]   -> reports/backtest.md, data/processed/backtest.parquet
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fpl.features import training_set
from fpl.ingest import API, DATA, OUT, RAW, fetch, sell_value
from fpl.model import MODELS, TEST, load, predict
from fpl.optimize import XI_MIN, optimize

SEASONS = {TEST: 38, "2026-27": None}  # None = every finished GW of the live season
STRATEGIES = {  # heuristic baselines use free transfers only, like a sensible human
    "engine": {"score": "xp", "horizon": 5},
    "engine, hit cost 8": {"score": "xp", "horizon": 5, "hit_cost": 8},  # does it overtrade?
    "greedy": {"score": "xp", "horizon": 1},
    "form": {"score": "total_points_5", "horizon": 1, "free_only": True},  # last-5 avg points
    "ppm": {"score": "ppm", "horizon": 1, "free_only": True},  # season pts/game per £m
    "random": {"score": "random", "horizon": 1},  # random squad, held all season
}


def season_frame(hist: pd.DataFrame, season: str) -> pd.DataFrame:
    """One row per (origin, element, target gw): predicted xp, baseline scores, price at origin."""
    ts = training_set(hist)
    ts = ts[ts["season"] == season]
    ts = ts.assign(xp=predict(load(MODELS / "eval"), ts)["decomposed"])
    cur = hist[hist["season"] == season]
    price = cur.pivot_table(index="gw", columns="element", values="value", aggfunc="first")
    price = price.reindex(range(1, 39)).ffill().bfill()
    ts["now_cost"] = price.stack().reindex(pd.MultiIndex.from_arrays(
        [ts["origin"], ts["element"]])).to_numpy()
    ts["ppm"] = ts["season_ppg"].fillna(0) / ts["now_cost"] * 100
    ts["total_points_5"] = ts["total_points_5"].fillna(0)
    ts["web_name"] = ts["player"]
    cols = ["origin", "gw", "element", "web_name", "position", "team", "now_cost", "xp",
            "total_points_5", "ppm"]
    return ts[cols].groupby(["origin", "gw", "element"], as_index=False).agg(
        {c: "first" if c in ("web_name", "position", "team", "now_cost") else "sum"
         for c in cols[3:]})


def gw_score(plan: dict, pts: pd.Series, mins: pd.Series, pos: pd.Series) -> int:
    """Points with FPL auto-subs (bench order, formation kept) and vice if captain blanks."""
    played = lambda p: mins.get(p, 0) > 0
    xi, bench = list(plan["xi"]), list(plan["bench"])
    for p in [p for p in xi if not played(p)]:
        for b in bench:
            new = [q for q in xi if q != p] + [b]
            counts = pos[new].value_counts()
            if played(b) and counts.get("GKP", 0) == 1 and all(
                    counts.get(k, 0) >= n for k, n in XI_MIN.items()):
                xi, bench = new, [q for q in bench if q != b]
                break
    cap = plan["captain"] if played(plan["captain"]) else plan["vice"]
    return int(pts.reindex(xi).fillna(0).sum() + (pts.get(cap, 0) if cap in xi else 0))


def simulate(frame: pd.DataFrame, actual: pd.DataFrame, gws: list[int], strategy: str,
             seed: int = 0) -> pd.DataFrame:
    opts = dict(STRATEGIES[strategy])
    free_only = opts.pop("free_only", False)
    frame = frame.copy()
    if strategy == "random":
        r = np.random.default_rng(seed).random(frame["element"].max() + 1)
        frame["random"] = r[frame["element"]]
    meta = frame.groupby("element")[["web_name", "position", "team"]].last()
    squad, bank, ft, bought, rows = [], 1000, 1, {}, []
    for o in gws:
        f = frame[frame["origin"] == o]
        price = f.groupby("element")["now_cost"].first()
        if missing := set(squad) - set(f["element"]):  # owned but no fixture in the window
            price = pd.concat([price, frame[frame["element"].isin(missing)
                                            & (frame["origin"] <= o)].groupby("element")["now_cost"].last()])
            f = pd.concat([f, meta.loc[list(missing)].reset_index().assign(
                origin=o, gw=o, xp=0.0, total_points_5=0.0, ppm=0.0, random=0.0,
                now_cost=price[list(missing)].to_numpy())])
        cap = None if not squad else 0 if strategy == "random" else ft if free_only else None
        plan = optimize(f, squad=squad, bank=bank, ft=ft, max_moves=cap, **opts,
                        sell_price={p: sell_value(bought[p], price[p]) for p in squad})[0]
        new = plan["xi"] + plan["bench"]
        bought |= {p: price[p] for p in set(new) - set(squad)}
        ft = 1 if not squad else min(5, max(ft - len(plan["in"]), 0) + 1)
        squad, bank = new, plan["bank"]
        a = actual[actual["gw"] == o]
        pts = gw_score(plan, a.set_index("element")["total_points"], a.set_index("element")["minutes"],
                       meta["position"])
        rows.append({"gw": o, "strategy": strategy, "seed": seed, "points": pts - 4 * plan["hits"],
                     "hits": plan["hits"], "transfers": len(plan["in"])})
    return pd.DataFrame(rows)


def run_season(hist: pd.DataFrame, season: str, last_gw: int) -> pd.DataFrame:
    frame = season_frame(hist, season)
    cur = hist[hist["season"] == season]
    actual = cur.groupby(["gw", "element"], as_index=False)[["total_points", "minutes"]].sum()
    gws = list(range(1, last_gw + 1))
    jobs = [(s, 0) for s in STRATEGIES if s != "random"] + [("random", k) for k in range(3)]
    with ProcessPoolExecutor(4) as pool:
        out = pool.map(simulate, *zip(*[(frame, actual, gws, s, k) for s, k in jobs]))
        res = pd.concat(out)
    # random: mean over seeds
    res = res.groupby(["gw", "strategy"], as_index=False)[["points", "hits", "transfers"]].mean()
    return res.assign(season=season)


def real_managers(season: str, entry: int | None) -> tuple[pd.DataFrame, int]:
    boot = json.loads((RAW / "live" / "bootstrap.json").read_bytes())
    done = [e for e in boot["events"] if e["finished"]]
    rows = [{"gw": e["id"], "strategy": "average manager", "points": e["average_entry_score"]}
            for e in done]
    if entry:
        hist = json.loads(fetch(f"{API}entry/{entry}/history/",
                                RAW / "live" / "entry" / f"bt_{entry}.json", True))["current"]
        rows += [{"gw": g["event"], "strategy": "you", "points": g["points"] - g["event_transfers_cost"]}
                 for g in hist if g["event"] <= len(done)]
    return pd.DataFrame(rows).assign(season=season, hits=np.nan, transfers=np.nan), len(done)


def report(res: pd.DataFrame) -> str:
    out = ["# Backtest\n", __doc__.split("\n\n")[1].replace("\n", " ") + "\n",
           ("Strategies: **engine** = 5-GW optimizer on model xP (variant: hits valued at 8, not 4); **greedy** = same xP, next GW only; "
           "**form** = last-5 average points and **ppm** = season points per £m (both free transfers only); **random** = random "
           "legal squad held all season (mean of 3 seeds). Real managers (live season only) "
           "play chips; the strategies here do not.\n")]
    for season, g in res.groupby("season"):
        n = g["gw"].nunique()
        t = g.groupby("strategy").agg(total=("points", "sum"), per_gw=("points", "mean"),
                                       hits=("hits", lambda x: x.sum(min_count=1)),
                                       transfers=("transfers", lambda x: x.sum(min_count=1)))
        out += [f"## {season} (GW1-{n})\n", "```", t.sort_values("total", ascending=False)
                .round(1).to_string(), "```\n"]
    return "\n".join(out)


if __name__ == "__main__":
    entry = int(sys.argv[1]) if len(sys.argv) > 1 else None
    hist = pd.read_parquet(OUT / "player_gw.parquet")
    live_season = hist["season"].max()
    real, done = real_managers(live_season, entry)
    res = pd.concat([run_season(hist, s, n or done) for s, n in SEASONS.items()] + [real])
    res.to_parquet(OUT / "backtest.parquet", index=False)
    (DATA.parent / "reports" / "backtest.md").write_text(report(res), encoding="utf-8")
    print(report(res))
