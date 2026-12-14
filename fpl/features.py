"""Phase 2: point-in-time features.

A target is one player-fixture in GW `gw`, predicted at the deadline of GW `origin` (<= gw).
Every feature comes from GWs strictly before `origin`: rows are looked up with merge_asof at
time origin-1, so nothing from the origin GW or later can leak in.
"""

import pandas as pd

from fpl.ingest import OUT

HORIZON = 5
WINDOWS = (3, 5, 10)
STATS = [
    "total_points", "minutes", "played", "played60", "expected_goals", "expected_assists",
    "expected_goals_conceded", "bps", "bonus", "goals_scored", "assists", "clean_sheets",
    "saves", "defensive_contribution",
]
TEAM_STATS = ["gf", "ga", "xgf", "xga"]
FEATURES = (
    ["position", "was_home", "h", "last_value", "last_selected", "season_ppg", "season_mpg"]
    + [f"{c}_{w}" for w in WINDOWS for c in STATS]
    + [f"{p}{c}" for p in ("team_", "opp_") for c in TEAM_STATS]
)


def _time(season: pd.Series, gw: pd.Series) -> pd.Series:
    """Global ordering across seasons: 2024-25 GW7 -> 202407."""
    return season.str[:4].astype(int) * 100 + gw


def player_state(hist: pd.DataFrame) -> pd.DataFrame:
    """Rolling form per player after each GW. Windows span seasons (players keep form)."""
    h = hist.sort_values("kickoff_time").assign(
        time=lambda d: _time(d["season"], d["gw"]),
        played=lambda d: (d["minutes"] > 0).astype(float),
        played60=lambda d: (d["minutes"] >= 60).astype(float),
    )
    # ponytail: name is the cross-season key (FPL ids change yearly); rare namesakes merge.
    g = h.groupby("player")[STATS]
    parts = [g.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True).add_suffix(f"_{w}")
             for w in WINDOWS]
    s = h.groupby(["player", "season"])
    n = s.cumcount() + 1
    out = pd.concat([h[["player", "time"]], *parts], axis=1).assign(
        last_value=h["value"], last_selected=h["selected"],
        season_ppg=s["total_points"].cumsum() / n, season_mpg=s["minutes"].cumsum() / n,
    )
    return out.drop_duplicates(["player", "time"], keep="last").sort_values("time")


def team_state(hist: pd.DataFrame) -> pd.DataFrame:
    """Rolling last-6 goals/xG for and against per team, within a season."""
    keys = ["season", "fixture", "team"]
    f = hist.groupby(keys).agg(gw=("gw", "first"), home=("was_home", "first"),
                               hs=("team_h_score", "first"), as_=("team_a_score", "first"))
    f["xgf"] = hist.groupby(keys)["expected_goals"].sum(min_count=1)
    f = f.reset_index()
    f["gf"] = f["hs"].where(f["home"], f["as_"])
    f["ga"] = f["as_"].where(f["home"], f["hs"])
    opp = f[["season", "fixture", "team", "xgf"]].rename(columns={"team": "o", "xgf": "xga"})
    f = f.merge(opp, on=["season", "fixture"]).query("team != o")
    f = f.sort_values(["gw", "fixture"]).assign(time=lambda d: _time(d["season"], d["gw"]))
    roll = f.groupby(["season", "team"])[TEAM_STATS].rolling(6, min_periods=1).mean()
    f[TEAM_STATS] = roll.reset_index(level=[0, 1], drop=True)
    return f[["season", "team", "time", *TEAM_STATS]].drop_duplicates(
        ["season", "team", "time"], keep="last").sort_values("time")


def features(hist: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """targets: season, player, position, team, opponent_team, was_home, gw, origin (+ anything).
    Returns targets with FEATURES added, row order preserved."""
    tg = targets.assign(time=_time(targets["season"], targets["origin"]) - 1,
                        h=targets["gw"] - targets["origin"] + 1, _row=range(len(targets)))
    tg = tg.sort_values("time")
    tg = pd.merge_asof(tg, player_state(hist), on="time", by="player")
    ts = team_state(hist)
    tg = pd.merge_asof(tg.sort_values("time"), ts.add_prefix("team_").rename(
        columns={"team_season": "season", "team_team": "team", "team_time": "time"}),
        on="time", by=["season", "team"])
    tg = pd.merge_asof(tg.sort_values("time"), ts.add_prefix("opp_").rename(
        columns={"opp_season": "season", "opp_team": "opponent_team", "opp_time": "time"}),
        on="time", by=["season", "opponent_team"])
    tg["position"] = tg["position"].astype(pd.CategoricalDtype(["GKP", "DEF", "MID", "FWD"]))
    tg["was_home"] = tg["was_home"].astype(int)
    return tg.sort_values("_row").drop(columns=["_row", "time"]).reset_index(drop=True)


def training_set(hist: pd.DataFrame) -> pd.DataFrame:
    """Each fixture row repeated for horizons 1..HORIZON (origin = gw - h + 1)."""
    t = pd.concat([hist.assign(origin=hist["gw"] - h + 1) for h in range(1, HORIZON + 1)])
    return features(hist, t[t["origin"] >= 1])


def upcoming(hist: pd.DataFrame) -> pd.DataFrame:
    """Live targets: every current player x their fixtures in the next HORIZON GWs."""
    players, fx = pd.read_parquet(OUT / "players.parquet"), pd.read_parquet(OUT / "fixtures.parquet")
    fx["kickoff_time"] = pd.to_datetime(fx["kickoff_time"], utc=True)
    origin = int(fx.loc[fx["kickoff_time"] <= pd.Timestamp.now(tz="UTC"), "event"].max()) + 1
    fx = fx[fx["event"].between(origin, origin + HORIZON - 1)]
    sides = pd.concat([
        fx.rename(columns={"team_h": "team", "team_a": "opponent_team"}).assign(was_home=True),
        fx.rename(columns={"team_a": "team", "team_h": "opponent_team"}).assign(was_home=False),
    ])[["id", "event", "team", "opponent_team", "was_home"]]
    t = players.merge(sides, on="team").rename(columns={"id": "fixture", "event": "gw"})
    t = t.assign(season=hist["season"].max(), origin=origin)
    return features(hist, t)


if __name__ == "__main__":
    hist = pd.read_parquet(OUT / "player_gw.parquet")
    ts = training_set(hist)
    print(ts.shape, ts[FEATURES].isna().mean().round(2).sort_values().tail(5).to_dict())
    up = upcoming(hist)
    print(up.shape, up["origin"].iloc[0], up[FEATURES].isna().mean().max().round(2))
