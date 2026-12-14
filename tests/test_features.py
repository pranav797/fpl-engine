import pandas as pd
import pytest

from fpl.features import FEATURES, HORIZON, features
from fpl.ingest import OUT


def test_no_leakage():
    """Deleting every row from the origin GW onward must not change any feature."""
    path = OUT / "player_gw.parquet"
    if not path.exists():
        pytest.skip("run `python -m fpl.ingest` first")
    hist = pd.read_parquet(path)
    season, origin = "2024-25", 20
    targets = hist[(hist["season"] == season) & hist["gw"].between(origin, origin + HORIZON - 1)]
    targets = targets.assign(origin=origin)
    past = hist[(hist["season"] < season) | ((hist["season"] == season) & (hist["gw"] < origin))]
    full, cut = features(hist, targets), features(past, targets)
    pd.testing.assert_frame_equal(full[FEATURES], cut[FEATURES])
    assert full[["total_points_5", "team_gf", "opp_ga"]].notna().mean().min() > 0.9  # joins hit
