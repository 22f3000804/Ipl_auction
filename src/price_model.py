# Step 4: predict auction price
# needs data/auction_history.csv with columns:
#   year, player, base_price_cr, price_cr, overseas
# (price_cr empty or 0 = unsold, those rows are skipped)
#
# for each auction year we only use stats from BEFORE that year,
# otherwise the model would be cheating.

import json
import os
import pickle
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from ratings import build_ratings
from helpers import match_name

FEATURES = ["base_price_cr", "overseas", "overall", "bat_rating", "bowl_rating",
            "is_keeper", "matches", "runs", "bat_sr", "wickets", "econ", "played_ipl"]


def make_features(players, ratings):
    """players = dataframe with player (cricsheet name or None), base_price_cr, overseas"""
    X = players[["base_price_cr", "overseas"]].copy().reset_index(drop=True)
    cols = ["overall", "bat_rating", "bowl_rating", "keeper", "matches", "runs", "bat_sr", "wickets", "econ"]
    stats = []
    for name in players["cricsheet_name"]:
        if name is not None and name in ratings.index:
            stats.append(ratings.loc[name, cols].values)
        else:
            stats.append([0] * len(cols))  # new player, no IPL data
    stats = pd.DataFrame(stats, columns=cols)
    X = pd.concat([X, stats], axis=1)
    X["is_keeper"] = (X["keeper"] > 0).astype(int)
    X["played_ipl"] = (X["matches"] > 0).astype(int)
    X = X.drop(columns=["keeper"])
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    return X[FEATURES]


def build_training_data(history, deliveries, player_teams):
    all_X = []
    all_y = []
    for year in sorted(history["year"].unique()):
        old = deliveries[deliveries["season"] < year]
        if old["season"].nunique() < 1:
            continue
        r = build_ratings(old, player_teams[player_teams["season"] < year])
        h = history[history["year"] == year].copy()
        known = list(r.index)
        h["cricsheet_name"] = h["player"].apply(lambda n: match_name(n, known))
        all_X.append(make_features(h, r))
        all_y.append(h["price_cr"].values)
        print(year, ":", len(h), "players,", h["cricsheet_name"].notna().sum(), "found in stats")
    return pd.concat(all_X, ignore_index=True), np.concatenate(all_y)


def train():
    if not os.path.exists("data/auction_history.csv"):
        print("No data/auction_history.csv - skipping the price model, the app will use base prices.")
        print("Make it in the same format as data/auction_history_template.csv")
        return
    history = pd.read_csv("data/auction_history.csv")
    history = history[history["price_cr"].fillna(0) > 0]
    deliveries = pd.read_csv("data/processed/deliveries.csv")
    player_teams = pd.read_csv("data/processed/player_teams.csv")

    X, y = build_training_data(history, deliveries, player_teams)
    y_log = np.log1p(y)  # prices are very skewed, log helps
    print("training rows:", len(X))

    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8, random_state=42),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for name, model in models.items():
        pred = np.expm1(cross_val_predict(model, X, y_log, cv=kf))
        results.append({
            "model": name,
            "RMSE (Cr)": round(mean_squared_error(y, pred) ** 0.5, 2),
            "MAE (Cr)": round(mean_absolute_error(y, pred), 2),
            "R2": round(r2_score(y, pred), 3),
        })
    res = pd.DataFrame(results).sort_values("MAE (Cr)")
    print(res.to_string(index=False))

    best_name = res.iloc[0]["model"]
    best = models[best_name]
    best.fit(X, y_log)
    print("best model:", best_name)

    importance = {}
    if hasattr(best, "feature_importances_"):
        importance = dict(zip(FEATURES, [round(float(v), 4) for v in best.feature_importances_]))
        print(pd.Series(importance).sort_values(ascending=False))

    os.makedirs("models", exist_ok=True)
    with open("models/price_model.pkl", "wb") as f:
        pickle.dump(best, f)
    with open("models/results.json", "w") as f:
        json.dump({"best": best_name, "results": results, "importance": importance}, f, indent=2)
    print("saved to models/")


def load_model():
    if not os.path.exists("models/price_model.pkl"):
        return None
    with open("models/price_model.pkl", "rb") as f:
        return pickle.load(f)


def predict_price(model, pool, ratings):
    X = make_features(pool, ratings)
    pred = np.expm1(model.predict(X))
    # cant sell below base price
    return np.maximum(pred, pool["base_price_cr"].fillna(0).values)


if __name__ == "__main__":
    train()
