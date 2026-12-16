# Step 5: score every auction player for ONE team
# fit = how good the player is in the slots the team needs
# then value = fit / price, max bid, tag, reason, backups

import numpy as np
import pandas as pd

from ratings import ALL_SLOTS
from team_needs import SLOT_NAMES
from helpers import match_name, file_exists
from price_model import load_model, predict_price

POOL_FILE = "data/auction_pool.csv"
DEMO_PRICE = 1.0  # used when we have no base price and no model


def load_pool(ratings, squad):
    """real auction list if we have it, otherwise demo pool from all players"""
    if file_exists(POOL_FILE):
        pool = pd.read_csv(POOL_FILE)
        if len(pool) > 0:
            known = list(ratings.index)
            names = []
            for _, row in pool.iterrows():
                # cricsheet_name column is optional, fill it if auto matching fails
                # or put "-" if the auto match is wrong and the player has no IPL data
                manual = row.get("cricsheet_name")
                if isinstance(manual, str) and manual.strip() == "-":
                    names.append(None)
                elif isinstance(manual, str) and manual.strip():
                    names.append(manual.strip())
                else:
                    names.append(match_name(row["name"], known))
            pool["cricsheet_name"] = names
            pool["overseas"] = (pool["country"].str.strip().str.lower() != "india").astype(int)
            missing = pool[pool["cricsheet_name"].isna()]["name"].tolist()
            return pool, False, missing

    # demo: everyone with some recent matches who isnt in this squad
    r = ratings[(ratings["matches"] >= 5) & (~ratings.index.isin(squad))]
    pool = pd.DataFrame({
        "name": r.index,
        "cricsheet_name": r.index,
        "country": "unknown",
        "base_price_cr": np.nan,
        "overseas": 0,
    })
    return pool, True, []


def score_players(pool, ratings, needs, purse):
    need = needs.set_index("slot")["need"]
    pool = pool.copy()

    # attach ratings (players with no ipl data get 0s)
    for col in ALL_SLOTS + ["overall", "role", "bat_sr", "runs", "wickets", "econ", "death_econ", "matches"]:
        pool[col] = pool["cricsheet_name"].map(
            lambda n: ratings.loc[n, col] if isinstance(n, str) and n in ratings.index else np.nan)
    pool["role"] = pool["role"].fillna("No IPL data")
    pool[ALL_SLOTS + ["overall"]] = pool[ALL_SLOTS + ["overall"]].fillna(0)

    # fit score = average of slot ratings weighted by team need
    total_need = need.sum()
    if total_need == 0:
        pool["fit"] = pool["overall"]
    else:
        pool["fit"] = sum(pool[s] * need[s] for s in ALL_SLOTS) / total_need
        # need-weighted avg can be low for a specialist, so use the best single slot too
        best_slot_fit = pd.concat([pool[s] * (0.5 + need[s]) for s in ALL_SLOTS], axis=1).max(axis=1)
        pool["fit"] = (0.4 * pool["fit"] + 0.6 * best_slot_fit.clip(upper=100))
    pool["fit"] = pool["fit"].round(1)

    # which need does this player fill the most
    contrib = pd.concat([pool[s] * need[s] for s in ALL_SLOTS], axis=1)
    contrib.columns = ALL_SLOTS
    pool["fills"] = contrib.idxmax(axis=1)
    pool.loc[contrib.max(axis=1) == 0, "fills"] = "none"

    # price
    model = load_model()
    if model is not None and pool["base_price_cr"].notna().any():
        pool["base_price_cr"] = pool["base_price_cr"].fillna(0.3)
        pool["est_price"] = predict_price(model, pool, ratings)
        price_source = "ML model"
    elif pool["base_price_cr"].notna().any():
        pool["est_price"] = pool["base_price_cr"].fillna(0.3)
        price_source = "base price (no model trained)"
    else:
        pool["est_price"] = DEMO_PRICE
        price_source = "demo (no prices)"
    pool["est_price"] = pool["est_price"].round(2)

    pool["value"] = (pool["fit"] / pool["est_price"].clip(lower=0.2)).round(1)

    # max bid: pay more if the need is big and there arent many good options
    def max_bid(row):
        slot = row["fills"]
        if slot == "none":
            return row["est_price"]
        n = need[slot]
        good_options = (pool[slot] >= 70).sum()
        scarcity = 1.2 if good_options <= 3 else 1.0
        bid = row["est_price"] * (1 + 0.5 * n) * scarcity
        return min(round(bid * 4) / 4, purse)  # round to 0.25 cr

    pool["max_bid"] = pool.apply(max_bid, axis=1)

    median_price = pool["est_price"].median()

    def tag(row):
        n = need.get(row["fills"], 0)
        if row["fit"] >= 70 and n >= 0.3:
            return "PRIORITY"
        if row["fit"] >= 55 and row["est_price"] <= median_price:
            return "VALUE PICK"
        if row["fit"] < 45 and row["est_price"] > 3 * median_price:
            return "AVOID - overpriced"
        return ""

    pool["tag"] = pool.apply(tag, axis=1)
    pool["reason"] = pool.apply(lambda r: make_reason(r, need), axis=1)
    pool = pool.sort_values("fit", ascending=False).reset_index(drop=True)
    return pool, price_source


def make_reason(row, need):
    slot = row["fills"]
    if slot == "none" or pd.isna(row.get("matches")):
        return "No recent IPL data, judge on other leagues / scouting"
    text = f"Fills {SLOT_NAMES[slot].lower()} (team need {need[slot]:.0%}, rating {row[slot]:.0f}/100)."
    if "bowl" in slot and row.get("wickets", 0) > 0:
        if slot == "death_bowler" and not pd.isna(row.get("death_econ")):
            text += f" Death econ {row['death_econ']}, {int(row['wickets'])} wkts in last 3 seasons."
        else:
            text += f" Econ {row['econ']}, {int(row['wickets'])} wkts in last 3 seasons."
    elif row.get("runs", 0) > 0:
        text += f" {int(row['runs'])} runs @ SR {row['bat_sr']} in last 3 seasons."
    return text


def find_backups(player_name, scored, n=3):
    """similar players (cosine similarity on slot ratings) who are not more expensive"""
    row = scored[scored["name"] == player_name]
    if len(row) == 0:
        return scored.head(0)
    row = row.iloc[0]
    v = row[ALL_SLOTS].values.astype(float)
    others = scored[(scored["name"] != player_name) & (scored["est_price"] <= row["est_price"])].copy()
    if len(others) == 0:
        return others
    M = others[ALL_SLOTS].values.astype(float)
    sim = M @ v / (np.linalg.norm(M, axis=1) * np.linalg.norm(v) + 1e-9)
    others["similarity"] = sim.round(2)
    others = others[others["fills"] == row["fills"]] if (others["fills"] == row["fills"]).any() else others
    return others.sort_values(["similarity", "fit"], ascending=False).head(n)
