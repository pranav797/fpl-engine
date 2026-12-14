import pandas as pd
import pytest

from fpl.ingest import OUT, free_transfers, sell_value, tidy


def test_tidy_derives_team_from_fixture():
    gw = pd.DataFrame({
        "element": [1, 2], "fixture": [10, 10], "round": [1, 1], "was_home": ["True", "False"],
        "opponent_team": [7, 3], "kickoff_time": ["2024-08-17T14:00:00Z"] * 2,
    })
    players = pd.DataFrame({"element": [1, 2], "player": ["a", "b"], "position": ["MID", "FWD"]})
    out = tidy(gw, players, "2024-25").set_index("element")
    assert out.loc[1, "team"] == 3 and out.loc[2, "team"] == 7


def test_built_data():
    path = OUT / "player_gw.parquet"
    if not path.exists():
        pytest.skip("run `python -m fpl.ingest` first")
    df = pd.read_parquet(path)
    assert not df.duplicated(["season", "element", "fixture"]).any()
    assert df[["team", "position", "player", "total_points", "minutes"]].notna().all().all()
    assert df.groupby("season")["gw"].max().le(38).all()


def test_transfer_rules():
    assert (sell_value(50, 53), sell_value(50, 54), sell_value(50, 48)) == (51, 52, 48)
    weeks = [{"event": e, "event_transfers": n} for e, n in enumerate([0, 0, 3, 0, 0, 0, 0, 9], 1)]
    assert free_transfers(weeks[:3], set()) == 1  # 2 banked, 3 used -> 0 left, +1
    assert free_transfers(weeks[:7], set()) == 5  # capped
    assert free_transfers(weeks, {8}) == 5  # wildcard week spends nothing
