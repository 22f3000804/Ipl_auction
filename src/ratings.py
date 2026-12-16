# Step 2: give every player a rating (0-100) for each "slot" in a T20 team
# slots: opener, middle_bat, finisher, pp_bowler, middle_bowler, death_bowler, keeper
#
# idea: compare player to league average in that phase, last 3 seasons only,
# recent season counts more. then turn it into a percentile so its 0-100.

import pandas as pd
import numpy as np

SEASON_WEIGHTS = [1.0, 0.6, 0.3]  # latest season, one before, two before

BAT_SLOTS = {"opener": "powerplay", "middle_bat": "middle", "finisher": "death"}
BOWL_SLOTS = {"pp_bowler": "powerplay", "middle_bowler": "middle", "death_bowler": "death"}
ALL_SLOTS = list(BAT_SLOTS.keys()) + list(BOWL_SLOTS.keys()) + ["keeper"]

MIN_BAT_BALLS = 30
MIN_BOWL_BALLS = 36


def add_weights(df):
    latest = df["season"].max()
    df = df[df["season"] > latest - len(SEASON_WEIGHTS)].copy()
    df["w"] = df["season"].apply(lambda s: SEASON_WEIGHTS[latest - s])
    return df


def batting_table(df):
    legal = df[df["is_wide"] == 0].copy()
    legal["wb"] = legal["w"]  # weighted ball
    legal["wruns"] = legal["runs_batter"] * legal["w"]
    legal["w4s6s"] = ((legal["runs_batter"] >= 4) * legal["w"])
    legal["wdots"] = ((legal["runs_batter"] == 0) * legal["w"])

    bat = legal.groupby(["batter", "phase"]).agg(
        balls=("wb", "sum"), runs=("wruns", "sum"),
        boundaries=("w4s6s", "sum"), dots=("wdots", "sum")).reset_index()
    bat = bat.rename(columns={"batter": "player"})

    # dismissals (player_out can be the non striker for run outs so count by name)
    outs = df[df["is_wicket"] == 1].copy()
    outs = outs.groupby(["player_out", "phase"])["w"].sum().reset_index()
    outs.columns = ["player", "phase", "outs"]

    bat = bat.merge(outs, on=["player", "phase"], how="left")
    bat["outs"] = bat["outs"].fillna(0)
    bat["sr"] = bat["runs"] / bat["balls"] * 100
    bat["avg"] = bat["runs"] / bat["outs"].clip(lower=1)
    return bat


def bowling_table(df):
    d = df.copy()
    d["legal"] = ((d["is_wide"] == 0) & (d["is_noball"] == 0)) * d["w"]
    d["wruns"] = d["runs_bowler"] * d["w"]
    d["wwkts"] = d["bowler_wicket"] * d["w"]
    d["wdots"] = ((d["runs_total"] == 0) & (d["is_wide"] == 0) & (d["is_noball"] == 0)) * d["w"]

    bowl = d.groupby(["bowler", "phase"]).agg(
        balls=("legal", "sum"), runs=("wruns", "sum"),
        wickets=("wwkts", "sum"), dots=("wdots", "sum")).reset_index()
    bowl = bowl.rename(columns={"bowler": "player"})
    bowl = bowl[bowl["balls"] > 0]
    bowl["econ"] = bowl["runs"] / bowl["balls"] * 6
    bowl["bowl_sr"] = bowl["balls"] / bowl["wickets"].clip(lower=0.5)
    return bowl


def to_percentile(scores):
    # 0-100, higher is better
    return scores.rank(pct=True) * 100


def rate_batting(bat, phase):
    p = bat[bat["phase"] == phase].copy()
    league_sr = p["runs"].sum() / p["balls"].sum() * 100
    league_avg = p["runs"].sum() / p["outs"].sum()

    # finishers are more about strike rate
    sr_weight = 0.8 if phase == "death" else 0.65
    raw = sr_weight * (p["sr"] / league_sr) + (1 - sr_weight) * (p["avg"] / league_avg)

    # small samples get pulled towards average (1.0)
    shrink = p["balls"] / (p["balls"] + 40)
    p["score"] = 1 + shrink * (raw - 1)

    p["rating"] = to_percentile(p["score"])
    # players who barely bat in this phase shouldnt get a good rating
    p["rating"] = p["rating"] * (p["balls"] / MIN_BAT_BALLS).clip(upper=1)
    return p.set_index("player")["rating"]


def rate_bowling(bowl, phase):
    p = bowl[bowl["phase"] == phase].copy()
    league_econ = p["runs"].sum() / p["balls"].sum() * 6
    league_bsr = p["balls"].sum() / p["wickets"].sum()

    raw = 0.6 * (league_econ / p["econ"]) + 0.4 * (league_bsr / p["bowl_sr"])
    shrink = p["balls"] / (p["balls"] + 60)
    p["score"] = 1 + shrink * (raw - 1)

    p["rating"] = to_percentile(p["score"])
    p["rating"] = p["rating"] * (p["balls"] / MIN_BOWL_BALLS).clip(upper=1)
    return p.set_index("player")["rating"]


def find_keepers(df):
    # cricsheet doesnt say who the keeper is, but only keepers do stumpings
    # (not perfect, a keeper with 0 stumpings in 3 years will be missed)
    st = df[df["wicket_kind"] == "stumped"]
    return set(st["fielder"].dropna().unique()) - {""}


def simple_stats(df):
    # normal unweighted stats for showing in the app
    legal = df[df["is_wide"] == 0]
    b = legal.groupby("batter").agg(bat_balls=("runs_batter", "size"), runs=("runs_batter", "sum"))
    outs = df[df["is_wicket"] == 1].groupby("player_out").size().rename("dismissals")
    b = b.join(outs, how="left").fillna(0)
    b["bat_sr"] = (b["runs"] / b["bat_balls"] * 100).round(1)
    b["bat_avg"] = (b["runs"] / b["dismissals"].clip(lower=1)).round(1)

    df2 = df.copy()
    df2["legal"] = (df2["is_wide"] == 0) & (df2["is_noball"] == 0)
    w = df2.groupby("bowler").agg(bowl_balls=("legal", "sum"), runs_given=("runs_bowler", "sum"),
                                  wickets=("bowler_wicket", "sum"))
    w["econ"] = (w["runs_given"] / w["bowl_balls"].clip(lower=1) * 6).round(2)

    # death overs economy, everyone wants this
    death = df2[df2["phase"] == "death"].groupby("bowler").agg(
        d_balls=("legal", "sum"), d_runs=("runs_bowler", "sum"))
    w["death_econ"] = (death["d_runs"] / death["d_balls"].clip(lower=1) * 6).round(2)

    stats = b[["runs", "bat_balls", "bat_sr", "bat_avg"]].join(
        w[["wickets", "bowl_balls", "econ", "death_econ"]], how="outer")
    stats.index.name = "player"
    return stats


def build_ratings(deliveries, player_teams):
    df = add_weights(deliveries)
    bat = batting_table(df)
    bowl = bowling_table(df)

    ratings = pd.DataFrame()
    for slot, phase in BAT_SLOTS.items():
        ratings[slot] = rate_batting(bat, phase)
    for slot, phase in BOWL_SLOTS.items():
        ratings = ratings.join(rate_bowling(bowl, phase).rename(slot), how="outer")
    ratings = ratings.fillna(0).round(1)

    keepers = find_keepers(df)
    # keeper rating = their best batting rating (a keeper who cant bat isnt much use)
    ratings["keeper"] = 0.0
    for k in keepers:
        if k in ratings.index:
            ratings.loc[k, "keeper"] = ratings.loc[k, list(BAT_SLOTS)].max()

    ratings["bat_rating"] = ratings[list(BAT_SLOTS)].max(axis=1)
    ratings["bowl_rating"] = ratings[list(BOWL_SLOTS)].max(axis=1)

    def role(r):
        if r["keeper"] > 0:
            return "WK-Batter"
        if r["bat_rating"] >= 50 and r["bowl_rating"] >= 50:
            return "All-rounder"
        if r["bowl_rating"] > r["bat_rating"]:
            return "Bowler"
        return "Batter"

    ratings["role"] = ratings.apply(role, axis=1)
    ratings["best_slot"] = ratings[ALL_SLOTS[:-1]].idxmax(axis=1)

    # overall: all-rounders get a bit of credit for both
    ratings["overall"] = (ratings[["bat_rating", "bowl_rating"]].max(axis=1)
                          + 0.25 * ratings[["bat_rating", "bowl_rating"]].min(axis=1)).clip(upper=100).round(1)

    # matches played + last team, last 3 seasons
    latest = deliveries["season"].max()
    pt = player_teams[player_teams["season"] > latest - 3]
    matches = pt.groupby("player")["match_id"].nunique().rename("matches")
    last_team = pt.sort_values("season").groupby("player")["team"].last().rename("last_team")
    last_season = pt.groupby("player")["season"].max().rename("last_season")

    ratings = ratings.join(matches).join(last_team).join(last_season)
    ratings = ratings.join(simple_stats(df), how="left")
    ratings.index.name = "player"
    return ratings


if __name__ == "__main__":
    deliveries = pd.read_csv("data/processed/deliveries.csv")
    player_teams = pd.read_csv("data/processed/player_teams.csv")
    r = build_ratings(deliveries, player_teams)
    r.to_csv("data/processed/player_ratings.csv")
    print("rated", len(r), "players")
    print(r.sort_values("overall", ascending=False).head(15)[["role", "overall", "best_slot", "last_team"]])
