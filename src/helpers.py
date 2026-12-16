# small functions used in many files

import json
import os
import pandas as pd


def load_teams(path="data/teams.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_ratings(path="data/processed/player_ratings.csv"):
    return pd.read_csv(path, index_col="player")


REGISTER_FILE = "data/raw/names.csv"  # cricsheet.org/register/names.csv
_aliases = None


def load_aliases():
    """cricsheet register: other names for every player (eg 'Rinku Singh' for 'RK Singh').
    returns (full name -> cricsheet names, cricsheet name -> full names). empty if files missing"""
    global _aliases
    if _aliases is not None:
        return _aliases
    by_alias, by_player = {}, {}
    if file_exists(REGISTER_FILE) and file_exists("data/processed/player_teams.csv"):
        pt = pd.read_csv("data/processed/player_teams.csv")
        if "player_id" in pt.columns:
            id_to_player = dict(zip(pt["player_id"], pt["player"]))
            names = pd.read_csv(REGISTER_FILE)
            for pid, alias in zip(names["identifier"], names["name"]):
                if pid in id_to_player:
                    player = id_to_player[pid]
                    alias = str(alias).strip()
                    by_alias.setdefault(alias.lower(), set()).add(player)
                    by_player.setdefault(player, set()).add(alias)
    _aliases = (by_alias, by_player)
    return _aliases


def is_initials(word):
    # 'JJ', 'V', 'PWH' -> True, 'Rinku' -> False
    return word.isupper() and len(word) <= 4


def match_name(name, known_names):
    """Try to find a name like 'Virat Kohli' in cricsheet names like 'V Kohli'.
    returns None if nothing found"""
    name = str(name).strip()
    if name in known_names:
        return name

    # 1. cricsheet register knows the full name
    by_alias, by_player = load_aliases()
    found = [p for p in by_alias.get(name.lower(), []) if p in known_names]
    if len(found) == 1:
        return found[0]

    parts = name.split()
    if len(parts) < 2:
        return None
    first, surname = parts[0], parts[-1]

    # 2. cricsheet style: initials + surname, or same surname and first initial
    #    (eg 'Virat Kohli' -> 'V Kohli', 'Jasprit Bumrah' -> 'JJ Bumrah')
    short = "".join(p[0] for p in parts[:-1]) + " " + surname
    ends = [k for k in known_names if k.endswith(" " + name) and is_initials(k.split()[0])]
    if short in known_names:
        guess = short
    elif len(ends) == 1:
        guess = ends[0]  # eg 'Sai Sudharsan' -> 'B Sai Sudharsan'
    else:
        same = [k for k in known_names if len(k.split()) == 2 and k.split()[-1] == surname
                and is_initials(k.split()[0]) and k[0] == first[0]]
        if len(same) != 1:
            return None
        guess = same[0]

    # if the register says this guess has a different first name, it's someone else
    # (eg 'Nahid Rana' should not become 'N Rana' who is Nitish Rana)
    # only first 3 letters are compared so 'Phil' and 'Philip' still match
    full = [a.split()[0][:3].lower() for a in by_player.get(guess, [])
            if len(a.split()) >= 2 and a.split()[-1] == surname and not is_initials(a.split()[0])]
    if full and first[:3].lower() not in full:
        return None
    return guess


def get_squad(team_code, teams, ratings):
    """returns list of cricsheet names for the team's current squad.
    if teams.json has no squad yet, uses whoever played for them last season (not exact!)"""
    team = teams[team_code]
    known = list(ratings.index)

    if len(team.get("squad", [])) > 0:
        squad = []
        for n in team["squad"]:
            m = match_name(n, known)
            if m:
                squad.append(m)
            else:
                print("could not find", n, "in data (new player?)")
        return squad, "teams.json"

    latest = ratings["last_season"].max()
    fallback = ratings[(ratings["last_team"] == team["cricsheet_name"]) & (ratings["last_season"] == latest)]
    return list(fallback.index), "last season (fallback)"


def get_overseas_in_squad(team_code, teams, ratings):
    known = list(ratings.index)
    names = teams[team_code].get("overseas_players", [])
    return [match_name(n, known) or n for n in names]


def file_exists(path):
    return os.path.exists(path) and os.path.getsize(path) > 0
