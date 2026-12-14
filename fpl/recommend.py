"""Phase 5: ranked, explained transfer plans for a real FPL team.

Options = best plan when making at most 0, 1, 2 or any number of transfers this GW.

Run: uv run python -m fpl.recommend <team_id> [--risk 0.5] [--horizon 5]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from fpl.ingest import OUT, RAW, team
from fpl.optimize import optimize

HIT = 4


def fixtures(gws: list[int]) -> dict[int, str]:
    """team id -> 'ARS(H) chе(a) ...' for the given GWs (upper case = home)."""
    short = {t["id"]: t["short_name"] for t in
             json.loads((RAW / "live" / "bootstrap.json").read_bytes())["teams"]}
    fx = pd.read_parquet(OUT / "fixtures.parquet").query("event in @gws").sort_values("event")
    out: dict[int, list[str]] = {}
    for f in fx.itertuples():
        out.setdefault(f.team_h, []).append(short[f.team_a])
        out.setdefault(f.team_a, []).append(short[f.team_h].lower())
    return {t: " ".join(v) for t, v in out.items()}


def recommend(entry: int, horizon: int = 5, risk: float = 0.0) -> dict:
    """Plans ranked by horizon xP. risk: penalty per unit of predicted st.dev."""
    pred = pd.read_parquet(OUT / "predictions.parquet")
    pred["score"] = pred["xp"] - risk * (pred["q90"] - pred["q10"]) / 2.56  # q10-q90 ~ 2.56 sd
    t = team(entry)
    kw = {"squad": t["squad"], "bank": t["bank"], "ft": t["ft"], "sell_price": t["sell_price"],
          "score": "score"}
    with ThreadPoolExecutor() as pool:  # HiGHS releases the GIL: solves run in parallel
        hold = pool.submit(optimize, pred[pred["element"].isin(t["squad"])], **kw, horizon=1)
        runs = list(pool.map(lambda cap: optimize(pred, **kw, horizon=horizon, max_moves=cap),
                             (0, 1, 2, None)))
    hold = hold.result()[0]
    plans = []
    for p in runs:
        if all(p[0]["in"] != q[0]["in"] for q in plans):
            plans.append(p)

    gws = sorted(pred["gw"].unique())[:horizon]
    window = pred[pred["gw"].isin(gws)]
    agg = window.groupby("element").agg(
        name=("web_name", "first"), team=("team", "first"), pos=("position", "first"),
        price=("now_cost", "first"), status=("status", "first"),
        chance=("chance_of_playing_next_round", "first"), xp=("xp", "sum"),
        goals=("goals", "mean"), assists=("assists", "mean"), play60=("play60", "mean"),
        cs=("cs", "mean"))
    now = pred[pred["gw"] == gws[0]].groupby("element")[["xp", "q90"]].sum()
    fx = fixtures(gws)
    span = f"GW{gws[0]}-{gws[-1]}"

    def why(out: int, inn: int) -> str:
        o, i = agg.loc[out], agg.loc[inn]
        text = (f"{i['name']} {i.xp:.1f} xP over {span} vs {o['name']} {o.xp:.1f} "
                f"(+{i.xp - o.xp:.1f}). Fixtures: {fx.get(i.team, '-')}. Per GW: "
                f"{i.goals:.2f} goals, {i.assists:.2f} assists, {i.play60:.0%} to play 60+")
        if i.pos in ("GKP", "DEF"):
            text += f", {i.cs:.0%} clean sheet"
        if o.status != "a":
            text += f". {o['name']} is flagged ({o.chance:.0f}% to play)"
        return text + "."

    ranked = []
    for p in plans:
        first = p[0]
        outs, ins = (sorted(ids, key=lambda e: (agg.at[e, "pos"], agg.at[e, "price"]))
                     for ids in (first["out"], first["in"]))
        cap, vice = first["captain"], first["vice"]
        ranked.append({
            "transfers": [{"out": int(o), "in": int(i), "why": why(o, i)} for o, i in zip(outs, ins)],
            "hits": first["hits"],
            "xp_next_gw": round(first["xp"] - HIT * first["hits"], 2),
            "gain_vs_hold": round(first["xp"] - HIT * first["hits"] - hold["xp"], 2),
            "xp_horizon": round(sum(g["xp"] - HIT * g["hits"] for g in p), 2),
            "captain": (f"{agg.at[cap, 'name']} {now.at[cap, 'xp']:.1f} xP "
                        f"(upside {now.at[cap, 'q90']:.1f}); vice {agg.at[vice, 'name']} "
                        f"{now.at[vice, 'xp']:.1f}"),
            "plans": p,
        })
    ranked.sort(key=lambda o: -o["xp_horizon"])
    return {"entry": entry, "gw": int(gws[0]), "bank": t["bank"], "ft": t["ft"],
            "hold_xp": round(hold["xp"], 2), "names": agg["name"].to_dict(),
            "positions": agg["pos"].to_dict(), "options": ranked}


def text(rec: dict) -> str:
    n = rec["names"]
    lines = [(f"GW{rec['gw']} | bank £{rec['bank'] / 10}m | {rec['ft']} free transfers | "
             f"keeping your team: {rec['hold_xp']:.1f} xP")]
    for k, o in enumerate(rec["options"], 1):
        moves = ", ".join(f"{n[t['out']]} -> {n[t['in']]}" for t in o["transfers"]) or "roll"
        lines += [(f"\n#{k}: {moves} | hits {o['hits']} | next GW {o['xp_next_gw']:.1f} xP "
                  f"({o['gain_vs_hold']:+.1f} vs hold) | {len(o['plans'])} GWs {o['xp_horizon']:.1f}")]
        lines += [f"   - {t['why']}" for t in o["transfers"]]
        lines += [f"   Captain {o['captain']}",
                  f"   XI: {', '.join(n[e] for e in o['plans'][0]['xi'])}",
                  f"   Bench: {', '.join(n[e] for e in o['plans'][0]['bench'])}"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("entry", type=int)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--risk", type=float, default=0.0)
    a = ap.parse_args()
    print(text(recommend(a.entry, a.horizon, a.risk)))
