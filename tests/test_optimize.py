import pandas as pd

from fpl.optimize import SQUAD, XI_MIN, optimize


def market(gain: float) -> tuple[pd.DataFrame, list[int]]:
    """A 15-man squad (xp 1 each, own team each) + 2 better MIDs worth +gain."""
    rows = [(i, pos, 1.0) for i, pos in enumerate(p for p, n in SQUAD.items() for _ in range(n))]
    rows += [(100, "MID", 1 + gain), (101, "MID", 1 + gain)]
    pred = pd.DataFrame(rows, columns=["element", "position", "xp"]).assign(
        gw=1, now_cost=50, web_name=lambda d: d["element"].astype(str), team=lambda d: d["element"])
    return pred, list(range(15))


def test_squad_is_legal():
    pred, _ = market(6)
    pred = pd.concat([pred, pred.assign(element=pred["element"] + 200, team=99)])  # club cap bites
    pl = optimize(pred, squad=(), bank=1000)[0]
    team = pred.groupby("element")["team"].first()
    pos = pred.groupby("element")["position"].first()
    full = pl["xi"] + pl["bench"]
    assert len(set(full)) == 15 and pos[full].value_counts().to_dict() == SQUAD
    assert team[full].value_counts().max() <= 3
    assert all(pos[pl["xi"]].value_counts().get(k, 0) >= n for k, n in XI_MIN.items())
    assert pl["captain"] in pl["xi"] and pl["vice"] != pl["captain"]


def test_hit_only_when_worth_it():
    for gain, moves in [(3, 1), (6, 2)]:  # 2nd transfer gains `gain` for a 4-pt hit
        pred, squad = market(gain)
        pl = optimize(pred, squad=squad, bank=0, ft=1, horizon=1)[0]
        assert len(pl["in"]) == moves and pl["hits"] == moves - 1, (gain, pl)
