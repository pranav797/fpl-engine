"""Phase 3: expected-points models.

direct:     LightGBM on total_points.
decomposed: one LightGBM per scoring event (play, 60', goals, assists, clean sheet, ...),
            combined with the current FPL scoring rules, so it explains itself and
            tracks rule changes.
q10/q90:    quantile models on total_points, for risk (sigma) and upside.

Run: uv run python -m fpl.model             (evaluate -> report, retrain on all data, predict)
     uv run python -m fpl.model --predict   (predict only, with the saved models)
"""

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from fpl.features import FEATURES, HORIZON, training_set, upcoming
from fpl.ingest import DATA, OUT

MODELS = DATA / "models"
VALID, TEST = "2024-25", "2025-26"
GOAL = {"GKP": 6, "DEF": 6, "MID": 5, "FWD": 4}
CS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}
GC = {"GKP": -0.5, "DEF": -0.5, "MID": 0, "FWD": 0}  # ponytail: E[floor(gc/2)] ~ gc/2
DC_THRESHOLD = {"GKP": 99, "DEF": 10, "MID": 12, "FWD": 12}

# name -> (label builder, objective)
COMPONENTS = {
    "play": (lambda d: (d["minutes"] > 0).astype(float), "binary"),
    "play60": (lambda d: (d["minutes"] >= 60).astype(float), "binary"),
    "goals": (lambda d: d["goals_scored"], "poisson"),
    "assists": (lambda d: d["assists"], "poisson"),
    "cs": (lambda d: d["clean_sheets"], "binary"),
    "gc": (lambda d: d["goals_conceded"], "poisson"),
    "saves": (lambda d: d["saves"], "poisson"),
    "bonus": (lambda d: d["bonus"], "poisson"),
    "dc": (lambda d: (d["defensive_contribution"] >= d["position"].map(DC_THRESHOLD).astype(float))
           .astype(float).where(d["defensive_contribution"].notna()), "binary"),
    "yc": (lambda d: d["yellow_cards"], "binary"),
}
DIRECT = {"direct": "regression", "q10": "quantile", "q90": "quantile"}


def points(c: pd.DataFrame, pos: pd.Series) -> pd.Series:
    """Expected FPL points from expected scoring events (2025/26 rules)."""
    p = pos.astype(str)
    return (c["play"] + c["play60"] + c["goals"] * p.map(GOAL) + 3 * c["assists"]
            + c["cs"] * p.map(CS) + c["gc"] * p.map(GC) + c["saves"] / 3 * (p == "GKP")
            + c["bonus"] + 2 * c.get("dc", 0) - c["yc"])


def labels(d: pd.DataFrame) -> dict[str, pd.Series]:
    out = {k: f(d) for k, (f, _) in COMPONENTS.items()}
    return out | {k: d["total_points"].astype(float) for k in DIRECT}


def objective(name: str) -> dict:
    if name in DIRECT:
        return {"objective": DIRECT[name], "alpha": {"q10": 0.1, "q90": 0.9}.get(name, 0.5)}
    return {"objective": COMPONENTS[name][1]}


PARAMS = {"learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1}


def fit(train: pd.DataFrame, valid: pd.DataFrame | None = None, rounds: dict | None = None):
    """Early-stop on `valid`, or train for fixed `rounds` (from a previous early-stopped fit)."""
    models, ytr = {}, labels(train)
    yva = labels(valid) if valid is not None else None
    for name, y in ytr.items():
        m = y.notna()
        if not m.any():  # dc labels only exist from 2025-26: skipped when evaluating on it
            continue
        ds = lgb.Dataset(train.loc[m, FEATURES], y[m])
        if valid is None:
            models[name] = lgb.train(PARAMS | objective(name), ds, rounds.get(name, 300))
        else:
            mv = yva[name].notna()
            vs = lgb.Dataset(valid.loc[mv, FEATURES], yva[name][mv], reference=ds)
            models[name] = lgb.train(PARAMS | objective(name), ds, 2000, valid_sets=[vs],
                                     callbacks=[lgb.early_stopping(50, verbose=False),
                                                lgb.log_evaluation(100)])
        print(f"[{name}] {models[name].current_iteration()} rounds", flush=True)
    return models


def save(models: dict, path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for k, m in models.items():
        m.save_model(path / f"{k}.txt")


def load(path) -> dict:
    return {f.stem: lgb.Booster(model_file=f) for f in path.glob("*.txt")}


def predict(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    p = pd.DataFrame({k: m.predict(X[FEATURES]) for k, m in models.items()}, index=X.index)
    p["decomposed"] = points(p, X["position"])
    p["blend"] = (p["direct"] + p["decomposed"]) / 2
    return p


def spearman(df: pd.DataFrame, col: str) -> float:
    """Mean rank correlation of predicted vs actual GW points, within (GW, position)."""
    g = df[df["h"] == 1].groupby(["gw", "position", "player"], observed=True)[[col, "y"]].sum()
    return g.groupby(level=[0, 1]).apply(lambda x: x[col].rank().corr(x["y"].rank())).mean()


def evaluate(hist: pd.DataFrame) -> dict:
    ts = training_set(hist)
    train, valid = ts[ts["season"] < VALID], ts[ts["season"] == VALID]
    test = ts[ts["season"] == TEST].copy()
    models = fit(train, valid)
    save(models, MODELS / "eval")  # never saw TEST or later: the backtester uses these
    test = test.join(predict(models, test), rsuffix="_pred").assign(
        y=test["total_points"], last5=test["total_points_5"].fillna(0))
    rows = []
    for col in ["direct", "decomposed", "blend", "last5", "xP"]:
        for h in range(1, HORIZON + 1):
            t = test[(test["h"] == h) & test[col].notna()]
            if t.empty or (col == "xP" and h > 1):  # FPL xP is set at the target GW deadline
                continue
            err = t[col] - t["y"]
            rows.append({"model": col, "h": h, "MAE": err.abs().mean(),
                         "RMSE": np.sqrt((err**2).mean()),
                         "spearman": spearman(t, col) if h == 1 else np.nan})
    metrics = pd.DataFrame(rows)
    best = metrics[metrics["model"].isin(["direct", "decomposed", "blend"])].groupby(
        "model")["MAE"].mean().idxmin()
    coverage = test["y"].between(test["q10"], test["q90"]).mean()
    contrib = models["direct"].predict(test[FEATURES].iloc[:50000], pred_contrib=True)
    importance = pd.Series(np.abs(contrib[:, :-1]).mean(0), FEATURES).nlargest(15)
    report(metrics, best, coverage, importance, len(train), len(test))
    return {"best": best, "rounds": {k: m.best_iteration for k, m in models.items()}}


def report(metrics, best, coverage, importance, n_train, n_test):
    h1 = metrics[metrics["h"] == 1].set_index("model").round(3)
    byh = metrics.pivot(index="model", columns="h", values="MAE").round(3)
    (DATA.parent / "reports").mkdir(exist_ok=True)
    (DATA.parent / "reports" / "model.md").write_text(
        f"# Model card\n\nTrain: seasons < {VALID} ({n_train:,} rows), early stopping on {VALID},"
        f" test: {TEST} ({n_test:,} rows, all horizons). Per player-fixture points.\n\n"
        f"`last5` = mean of last 5 fixtures; `xP` = FPL's own expected points (h=1 only).\n\n"
        f"## Next-GW accuracy (h=1)\n\n```\n{h1.to_string()}\n```\n\n"
        f"## MAE by horizon\n\n```\n{byh.to_string()}\n```\n\n"
        f"Selected for predictions: **{best}**. q10-q90 interval coverage: {coverage:.1%} "
        f"(target 80%; points are discrete, so ties at 0-2 pts inflate it).\n\n"
        f"## Top features (mean |SHAP|, direct model)\n\n```\n{importance.round(3).to_string()}\n```\n"
    )


def predict_next(hist: pd.DataFrame, models: dict, best: str) -> pd.DataFrame:
    """Expected points per player per upcoming GW, adjusted for flagged availability."""
    up = upcoming(hist)
    p = predict(models, up)
    up = up.assign(xp=p[best], **{c: p[c] for c in [*COMPONENTS, "q10", "q90"]})
    # ponytail: injury flag scales the next 2 GWs only; status 'u' (left club) zeroes all.
    chance = up["chance_of_playing_next_round"].fillna(100) / 100
    factor = chance.where(up["h"] <= 2, 1).where(up["status"] != "u", 0)
    cols = ["xp", "q10", "q90", *COMPONENTS]
    up[cols] = up[cols].mul(factor, axis=0)
    keys = ["element", "web_name", "player", "position", "team", "team_name", "now_cost",
            "status", "chance_of_playing_next_round", "selected_by_percent", "gw", "origin"]
    return up.groupby(keys, dropna=False, observed=True)[cols].sum().reset_index()


if __name__ == "__main__":
    hist = pd.read_parquet(OUT / "player_gw.parquet")
    if "--predict" in sys.argv:  # weekly refresh: saved models, fresh data, ~2 min
        models, meta = load(MODELS), json.loads((MODELS / "meta.json").read_text())
    else:
        meta = evaluate(hist)
        print((DATA.parent / "reports" / "model.md").read_text())
        models = fit(training_set(hist), rounds=meta["rounds"])
        save(models, MODELS)
        (MODELS / "meta.json").write_text(json.dumps(meta))
    pred = predict_next(hist, models, meta["best"])
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    print(pred.groupby("element")[["web_name", "now_cost"]].first().join(
        pred.groupby("element")["xp"].sum()).nlargest(10, "xp"))
