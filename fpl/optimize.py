"""Phase 4: squad / XI / captain / transfer optimizer, one MILP over a multi-GW horizon.

Fresh squad (GW1 / wildcard): squad=() and bank=1000. Transfers: pass the current squad,
bank and free transfers. Greedy single-GW baseline: horizon=1.

Run: uv run python -m fpl.optimize   (best fresh £100m squad from data/processed/predictions)
"""

import pandas as pd
from ortools.linear_solver import pywraplp

from fpl.ingest import OUT

SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_MIN = {"GKP": 1, "DEF": 3, "MID": 2, "FWD": 1}
XI_MAX = {"GKP": 1, "DEF": 5, "MID": 5, "FWD": 3}


def optimize(pred: pd.DataFrame, squad=(), bank: int = 1000, ft: int = 1,
             sell_price: dict | None = None, horizon: int = 5, decay: float = 0.9,
             bench_weight: float = 0.1, hit_cost: int = 4, max_ft: int = 5,
             time_limit: int = 60, score: str = "xp", max_moves: int | None = None) -> list[dict]:
    """pred: rows of (element, gw, xp, web_name, position, team, now_cost); prices in £0.1m.
    score: column to maximize (e.g. risk-adjusted xp); max_moves: cap on first-GW transfers.
    Returns one plan per GW: transfers, XI, bench, captain, expected points, hits."""
    gws = sorted(pred["gw"].unique())[:horizon]

    def table(col):
        t = pred.pivot_table(index="element", columns="gw", values=col, aggfunc="sum")
        return t.reindex(columns=gws).fillna(0)

    xp, sc = table("xp"), table(score)
    info = pred.groupby("element")[["web_name", "position", "team", "now_cost"]].first()
    owned = set(squad)
    if missing := owned - set(info.index):
        raise ValueError(f"squad players without predictions: {sorted(missing)}")

    # ponytail: candidate pool = owned + top 40 per position by xp + top 10 by xp/£ (keeps the
    # MILP to seconds); widen if a backtest shows the pool cutting off good picks.
    total = sc.sum(axis=1)
    by_pos = info.assign(total=total, value=total / info["now_cost"]).groupby("position")
    pool = owned | {p for _, g in by_pos for p in [*g.nlargest(40, "total").index,
                                                   *g.nlargest(10, "value").index]}
    P, T = sorted(pool), range(len(gws))
    pos, team, price = info["position"], info["team"], info["now_cost"]
    sp = {p: (sell_price or {}).get(p, price[p]) for p in P}

    S = pywraplp.Solver.CreateSolver("HIGHS")
    S.SetTimeLimit(time_limit * 1000)
    S.SuppressOutput()
    s, x, c, buy, sell = ({(p, t): S.BoolVar(f"{n}{p}_{t}") for p in P for t in T}
                          for n in ("s", "x", "c", "buy", "sell"))
    money = [S.NumVar(0, S.infinity(), f"bank{t}") for t in T]
    fts = [S.IntVar(1, 15, f"ft{t}") for t in T]
    hits = [S.IntVar(0, 15, f"hits{t}") for t in T]
    S.Add(fts[0] == (ft if owned else 15))  # fresh squad: GW1 transfers are free

    def tot(v, t, ps=P):
        return S.Sum([v[p, t] for p in ps])

    by_pos = {k: [p for p in P if pos[p] == k] for k in SQUAD}
    by_team = [[p for p in P if team[p] == tm] for tm in set(team[P])]
    for t in T:
        for p in P:
            S.Add(s[p, t] == (s[p, t - 1] if t else int(p in owned)) + buy[p, t] - sell[p, t])
            S.Add(buy[p, t] + sell[p, t] <= 1)
            S.Add(x[p, t] <= s[p, t])
            S.Add(c[p, t] <= x[p, t])
        S.Add(money[t] == (money[t - 1] if t else bank)
              + S.Sum([sp[p] * sell[p, t] - price[p] * buy[p, t] for p in P]))
        S.Add(tot(s, t) == 15)
        S.Add(tot(x, t) == 11)
        S.Add(tot(c, t) == 1)
        for k, ps in by_pos.items():
            S.Add(tot(s, t, ps) == SQUAD[k])
            S.Add(tot(x, t, ps) >= XI_MIN[k])
            S.Add(tot(x, t, ps) <= XI_MAX[k])
        for ps in by_team:
            S.Add(tot(s, t, ps) <= 3)
        moves = tot(buy, t)
        S.Add(hits[t] >= moves - fts[t])
        if t + 1 < len(gws):  # unused free transfers roll over, capped at max_ft
            S.Add(fts[t + 1] <= fts[t] - moves + hits[t] + 1)
            S.Add(fts[t + 1] <= max_ft)

    if max_moves is not None:
        S.Add(tot(buy, 0) <= max_moves)
    S.Maximize(S.Sum([decay**t * sc.at[p, gws[t]] * (x[p, t] + c[p, t]
                                                      + bench_weight * (s[p, t] - x[p, t]))
                      for p in P for t in T]) - hit_cost * S.Sum(hits))
    if S.Solve() not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError("no feasible squad (budget too low?)")

    def on(v, t):
        return [p for p in P if v[p, t].solution_value() > 0.5]

    plans = []
    for t, gw in enumerate(gws):
        xi = sorted(on(x, t), key=lambda p: -xp.at[p, gw])
        cap = on(c, t)[0]
        bench = sorted(set(on(s, t)) - set(xi), key=lambda p: (pos[p] != "GKP", -xp.at[p, gw]))
        plans.append({
            "gw": int(gw), "in": on(buy, t) if owned or t else [], "out": on(sell, t),
            "xi": xi, "bench": bench, "captain": cap, "vice": next(p for p in xi if p != cap),
            "xp": float(xp.loc[xi, gw].sum() + xp.at[cap, gw]),
            "hits": round(hits[t].solution_value()),
            "bank": round(money[t].solution_value()),
        })
    return plans


def show(plans: list[dict], pred: pd.DataFrame) -> str:
    name = pred.groupby("element")["web_name"].first()
    def n(ids):
        return ", ".join(name[i] for i in ids)

    lines = []
    for pl in plans:
        lines.append(f"GW{pl['gw']}: {pl['xp']:.1f} xP, hits {pl['hits']}, bank £{pl['bank'] / 10}m")
        if pl["in"]:
            lines.append(f"  OUT {n(pl['out']) or '-'}  ->  IN {n(pl['in'])}")
        lines.append(f"  XI: {n(pl['xi'])}  (C: {name[pl['captain']]}, V: {name[pl['vice']]})")
        lines.append(f"  Bench: {n(pl['bench'])}")
    return "\n".join(lines)


if __name__ == "__main__":
    pred = pd.read_parquet(OUT / "predictions.parquet")
    plans = optimize(pred)
    squad = plans[0]["xi"] + plans[0]["bench"]
    cost = pred.groupby("element")["now_cost"].first()[squad].sum()
    print(f"Fresh squad cost £{cost / 10}m\n" + show(plans, pred))
