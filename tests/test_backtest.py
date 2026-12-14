import pandas as pd

from fpl.backtest import gw_score


def test_autosub_and_vice():
    pos = pd.Series(["GKP", "DEF", "DEF", "DEF", "MID", "MID", "MID", "MID", "FWD", "FWD", "FWD",
                     "GKP", "DEF", "MID", "FWD"], index=range(15))
    plan = {"xi": list(range(11)), "bench": [11, 12, 13, 14], "captain": 4, "vice": 5}
    pts = pd.Series(2, index=range(15))
    mins = pd.Series(90, index=range(15))
    mins[[1, 4]] = 0  # a DEF and the captain blank
    pts[[1, 4]] = 0
    # bench GK (11) can't replace outfielders; DEF 1 -> 12, captain 4 -> 13; vice (5) doubles
    assert gw_score(plan, pts, mins, pos) == 2 * 11 + 2
