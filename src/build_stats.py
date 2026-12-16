# Step 1: read all the cricsheet IPL json files and make one big ball-by-ball csv
# download from cricsheet.org -> Downloads -> Indian Premier League (JSON)
# and unzip into data/raw/ipl_json/

import json
import os
import glob
import pandas as pd

RAW_FOLDER = "data/raw/ipl_json"
OUT_FILE = "data/processed/deliveries.csv"

# these dont count as bowler wickets
NOT_BOWLER_WICKETS = ["run out", "retired hurt", "retired out", "obstructing the field"]


def get_phase(over):
    # over is 0 based in cricsheet
    if over < 6:
        return "powerplay"
    elif over < 15:
        return "middle"
    else:
        return "death"


def read_match(path):
    with open(path, encoding="utf-8") as f:
        match = json.load(f)

    info = match["info"]
    match_id = os.path.basename(path).replace(".json", "")
    date = info["dates"][0]
    season = int(date[:4])  # cricsheet season is sometimes "2007/08" so just use the year
    venue = info.get("venue", "")

    rows = []
    for inn_no, inning in enumerate(match.get("innings", [])):
        if inning.get("super_over"):
            continue
        bat_team = inning["team"]
        bowl_team = [t for t in info["teams"] if t != bat_team][0]

        for over in inning.get("overs", []):
            over_no = over["over"]
            for ball in over["deliveries"]:
                extras = ball.get("extras", {})
                wides = extras.get("wides", 0)
                noballs = extras.get("noballs", 0)
                byes = extras.get("byes", 0) + extras.get("legbyes", 0)

                row = {
                    "match_id": match_id,
                    "season": season,
                    "date": date,
                    "venue": venue,
                    "innings": inn_no + 1,
                    "batting_team": bat_team,
                    "bowling_team": bowl_team,
                    "over": over_no,
                    "phase": get_phase(over_no),
                    "batter": ball["batter"],
                    "bowler": ball["bowler"],
                    "runs_batter": ball["runs"]["batter"],
                    "runs_total": ball["runs"]["total"],
                    # runs that go against the bowler (byes/legbyes dont)
                    "runs_bowler": ball["runs"]["total"] - byes,
                    "is_wide": 1 if wides > 0 else 0,
                    "is_noball": 1 if noballs > 0 else 0,
                    "is_wicket": 0,
                    "bowler_wicket": 0,
                    "player_out": "",
                    "wicket_kind": "",
                    "fielder": "",
                }

                if "wickets" in ball:
                    w = ball["wickets"][0]
                    row["is_wicket"] = 1
                    row["player_out"] = w["player_out"]
                    row["wicket_kind"] = w["kind"]
                    if w["kind"] not in NOT_BOWLER_WICKETS:
                        row["bowler_wicket"] = 1
                    if "fielders" in w and len(w["fielders"]) > 0:
                        row["fielder"] = w["fielders"][0].get("name", "")

                rows.append(row)

    # which team each player played for in this match (used later for squads)
    # also the cricsheet id of each player, used to match full names like 'Rinku Singh' -> 'RK Singh'
    team_rows = []
    ids = info.get("registry", {}).get("people", {})
    for team, players in info.get("players", {}).items():
        for p in players:
            team_rows.append({"match_id": match_id, "season": season, "team": team, "player": p,
                              "player_id": ids.get(p, "")})

    return rows, team_rows


def main():
    files = glob.glob(os.path.join(RAW_FOLDER, "*.json"))
    if len(files) == 0:
        print("No json files found in", RAW_FOLDER)
        print("Download the IPL json zip from cricsheet.org and unzip it there.")
        return

    print("found", len(files), "matches")
    all_rows = []
    all_team_rows = []
    for i, f in enumerate(files):
        rows, team_rows = read_match(f)
        all_rows += rows
        all_team_rows += team_rows
        if (i + 1) % 200 == 0:
            print("done", i + 1)

    os.makedirs("data/processed", exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_FILE, index=False)

    teams_df = pd.DataFrame(all_team_rows)
    teams_df.to_csv("data/processed/player_teams.csv", index=False)

    print("saved", len(df), "balls to", OUT_FILE)
    print("seasons:", sorted(df["season"].unique()))


if __name__ == "__main__":
    main()
