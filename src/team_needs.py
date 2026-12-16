# Step 3: find what a team is missing
# for every slot we take the team's best 2 players (1 for keeper) and compare
# with a target rating. the further below target, the bigger the need.

import pandas as pd
from ratings import ALL_SLOTS

TARGET = 70  # roughly "top 30%" player for that slot

HOW_MANY = {
    "opener": 2,
    "middle_bat": 2,
    "finisher": 2,
    "pp_bowler": 2,
    "middle_bowler": 2,
    "death_bowler": 2,
    "keeper": 1,
}

SLOT_NAMES = {
    "opener": "Opener / powerplay batting",
    "middle_bat": "Middle order batting",
    "finisher": "Finisher (death overs batting)",
    "pp_bowler": "Powerplay bowling",
    "middle_bowler": "Middle overs bowling",
    "death_bowler": "Death bowling",
    "keeper": "Wicketkeeper",
}


def team_needs(squad, ratings):
    sq = ratings[ratings.index.isin(squad)]
    rows = []
    for slot in ALL_SLOTS:
        k = HOW_MANY[slot]
        best = sq[slot].sort_values(ascending=False).head(k)
        values = list(best.values) + [0] * (k - len(best))  # missing player = 0
        strength = sum(values) / k
        need = max(0, (TARGET - strength) / TARGET)
        rows.append({
            "slot": slot,
            "slot_name": SLOT_NAMES[slot],
            "strength": round(strength, 1),
            "need": round(need, 2),
            "best_players": ", ".join(best.index[:k]),
        })
    df = pd.DataFrame(rows)

    def level(n):
        if n >= 0.4:
            return "HIGH"
        if n >= 0.15:
            return "MEDIUM"
        return "LOW"

    df["level"] = df["need"].apply(level)
    return df.sort_values("need", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    import sys
    from helpers import load_teams, load_ratings, get_squad
    code = sys.argv[1] if len(sys.argv) > 1 else "LSG"
    ratings = load_ratings()
    teams = load_teams()
    squad, source = get_squad(code, teams, ratings)
    print(code, "squad from", source, "-", len(squad), "players")
    print(team_needs(squad, ratings).to_string())
