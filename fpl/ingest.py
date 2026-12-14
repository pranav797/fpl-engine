"""Phase 1: build data/processed/*.parquet from vaastav history + the live FPL API.

Run: uv run python -m fpl.ingest
"""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
RAW, OUT = DATA / "raw", DATA / "processed"
HIST = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{}/{}"
API = "https://fantasy.premierleague.com/api/"
FIRST_SEASON = 2016
POS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
COLS = [
    "season", "gw", "kickoff_time", "fixture", "element", "player", "position", "team",
    "opponent_team", "was_home", "team_h_score", "team_a_score", "minutes", "starts",
    "goals_scored", "assists", "clean_sheets", "goals_conceded", "own_goals",
    "penalties_saved", "penalties_missed", "yellow_cards", "red_cards", "saves", "bonus", "bps",
    "influence", "creativity", "threat", "ict_index", "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded", "defensive_contribution",
    "value", "selected", "transfers_in", "transfers_out", "total_points", "xP",
]


def fetch(url: str, path: Path, refresh: bool = False) -> bytes:
    """Download once to data/raw; history never changes, live data passes refresh=True."""
    if refresh or not path.exists():
        r = requests.get(url, timeout=30, headers={"User-Agent": "fpl-engine"})
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    return path.read_bytes()


def read_csv(raw: bytes) -> pd.DataFrame:
    try:
        return pd.read_csv(io.BytesIO(raw), encoding="utf-8")
    except UnicodeDecodeError:  # some early seasons are latin-1
        return pd.read_csv(io.BytesIO(raw), encoding="latin-1")


def tidy(gw: pd.DataFrame, players: pd.DataFrame, season: str) -> pd.DataFrame:
    """Normalize one season of per-fixture rows. players: element, player, position."""
    # Postponed fixtures appear twice (0-min placeholder in the original GW); keep the played one.
    gw = gw.sort_values("round").drop_duplicates(["element", "fixture"], keep="last")
    gw["was_home"] = gw["was_home"].astype(str).eq("True")
    # A row's team = the opponent of the rows on the other side of the same fixture.
    # Works for every season, including mid-season transfers and seasons with no team column.
    side = gw.groupby(["fixture", "was_home"], as_index=False)["opponent_team"].first()
    side["was_home"] = ~side["was_home"]
    gw = gw.drop(columns=["team", "position"], errors="ignore").merge(
        side.rename(columns={"opponent_team": "team"}), on=["fixture", "was_home"]
    )
    gw = gw.merge(players.dropna(subset=["position"]), on="element")  # drops 2024-25 managers
    # 2019-20 restart numbered GWs 30-38 as 39-47; map back so every season runs 1-38.
    gw["gw"] = gw["round"] - 9 * ((season == "2019-20") & (gw["round"] >= 39))
    gw["season"] = season
    gw["kickoff_time"] = pd.to_datetime(gw["kickoff_time"], utc=True)
    return gw.reindex(columns=COLS)


def history_season(season: str) -> pd.DataFrame:
    get = lambda f: read_csv(fetch(HIST.format(season, f), RAW / season / Path(f).name))
    raw = get("players_raw.csv")
    players = pd.DataFrame({
        "element": raw["id"],
        "player": raw["first_name"] + " " + raw["second_name"],
        "position": raw["element_type"].map(POS),
    })
    return tidy(get("gws/merged_gw.csv"), players, season)


def live() -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Current season: per-fixture history, player snapshot, all fixtures."""
    boot = json.loads(fetch(API + "bootstrap-static/", RAW / "live" / "bootstrap.json", True))
    year = int(boot["events"][0]["deadline_time"][:4])
    season = f"{year}-{(year + 1) % 100:02d}"
    els = pd.DataFrame(boot["elements"])
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    snapshot = pd.DataFrame({
        "element": els["id"],
        "player": els["first_name"] + " " + els["second_name"],
        "web_name": els["web_name"],
        "position": els["element_type"].map(POS),
        "team": els["team"],
        "team_name": els["team"].map(teams),
        "now_cost": els["now_cost"],
        "status": els["status"],
        "chance_of_playing_next_round": els["chance_of_playing_next_round"],
        "ep_next": pd.to_numeric(els["ep_next"]),
        "selected_by_percent": pd.to_numeric(els["selected_by_percent"]),
    })

    def summary(i: int) -> list[dict]:
        url = f"{API}element-summary/{i}/"
        return json.loads(fetch(url, RAW / "live" / "players" / f"{i}.json", True))["history"]

    with ThreadPoolExecutor(8) as pool:
        rows = [r for hist in pool.map(summary, els["id"]) for r in hist]
    gw = pd.DataFrame(rows)
    num = ["influence", "creativity", "threat", "ict_index", "expected_goals", "expected_assists",
           "expected_goal_involvements", "expected_goals_conceded"]
    gw[num] = gw[num].apply(pd.to_numeric)
    hist = tidy(gw, snapshot[["element", "player", "position"]], season)

    fx = pd.DataFrame(json.loads(fetch(API + "fixtures/", RAW / "live" / "fixtures.json", True)))
    fx = fx[["id", "event", "kickoff_time", "team_h", "team_a", "team_h_difficulty",
             "team_a_difficulty", "finished"]]
    return season, hist, snapshot, fx


def build() -> pd.DataFrame:
    season, cur, snapshot, fx = live()
    start = int(season[:4])
    seasons = [f"{y}-{(y + 1) % 100:02d}" for y in range(FIRST_SEASON, start)]
    df = pd.concat([*map(history_season, seasons), cur], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "player_gw.parquet", index=False)
    snapshot.to_parquet(OUT / "players.parquet", index=False)
    fx.to_parquet(OUT / "fixtures.parquet", index=False)
    return df


def sell_value(bought: int, now: int) -> int:
    """FPL keeps half of any price rise (rounded down); falls are taken in full."""
    return bought + (now - bought) // 2 if now > bought else now


def free_transfers(history: list[dict], chips: set[int]) -> int:
    """Free transfers for the next GW. 1 after the first GW, +1 a week, capped at 5;
    wildcard/free-hit weeks don't spend them."""
    ft = 1
    for gw in history[1:]:
        ft = min(5, ft + 1 if gw["event"] in chips else max(ft - gw["event_transfers"], 0) + 1)
    return ft


def team(entry: int) -> dict:
    """A public entry's squad as of the last deadline: squad, bank, free transfers, sell prices.
    Transfers made since the last deadline are invisible to the public API."""
    def get(path: str) -> dict:
        return json.loads(fetch(API + path, RAW / "live" / "entry" / path.replace("/", "_"), True))

    history = get(f"entry/{entry}/history/")["current"]
    picks = get(f"entry/{entry}/event/{history[-1]['event']}/picks/")
    chips = {c["event"] for c in get(f"entry/{entry}/history/")["chips"]
             if c["name"] in ("wildcard", "freehit")}
    ft = free_transfers(history, chips)

    squad = [p["element"] for p in picks["picks"]]
    now = pd.read_parquet(OUT / "players.parquet").set_index("element")["now_cost"]
    gw_prices = pd.read_parquet(OUT / "player_gw.parquet", columns=["season", "element", "gw", "value"])
    gw_prices = gw_prices[gw_prices["season"] == gw_prices["season"].max()]
    first = gw_prices[gw_prices["gw"] >= history[0]["event"]].sort_values("gw")
    bought = first.drop_duplicates("element").set_index("element")["value"].to_dict()
    for t in sorted(get(f"entry/{entry}/transfers/"), key=lambda t: t["time"]):
        bought[t["element_in"]] = t["element_in_cost"]
    return {
        "squad": squad,
        "bank": picks["entry_history"]["bank"],
        "ft": ft,
        "sell_price": {p: sell_value(bought.get(p, now[p]), now[p]) for p in squad},
    }


if __name__ == "__main__":
    df = build()
    print(df.groupby("season").agg(rows=("element", "size"), gws=("gw", "max"),
                                   players=("element", "nunique")))
