# IPL Auction Player Recommender

Pick an IPL team, and this app tells you which players that team should bid on in the auction,
based on what the team is missing, how much money they have left, and how good / how expensive each player is.

Example: LSG has a weak death bowling unit -> the app shows death bowlers in the auction list,
their estimated price, a max bid, and backup options if they lose the bidding war.

## Features

- Player ratings (0-100) for 7 slots: opener, middle order, finisher, powerplay bowling,
  middle overs bowling, death bowling, wicketkeeper. Uses last 3 seasons, recent season counts more.
- Team needs (gap analysis): compares the team's best players in each slot with a target.
- Auction targets: ranks auction players by how well they fit the team's needs.
- Price prediction: Linear Regression vs Random Forest vs XGBoost, best one is used.
- Value score, max bid, tags (PRIORITY / VALUE PICK / AVOID).
- Backup players using cosine similarity.
- Best squad plan using linear programming (PuLP) - best combination within purse, slots and overseas limit.
- Compare players with a radar chart.
- Simple live auction mode: mark players as sold and the list updates.

## Project structure

```
app.py                  streamlit app (the screens the user sees)
requirements.txt        pandas, numpy, scikit-learn, xgboost, pulp<3, streamlit, plotly
src/build_stats.py      step 1: cricsheet json -> ball by ball csv
src/ratings.py          step 2: player ratings 0-100 per slot
src/team_needs.py       step 3: what a team is missing
src/price_model.py      step 4: price prediction (3 models compared)
src/recommend.py        step 5: fit score, value, max bid, tags, backups
src/optimizer.py        step 6: best set of players (PuLP)
src/helpers.py          loading files, name matching, getting squads
data/raw/ipl_json/      cricsheet match files (you add)
data/raw/names.csv      cricsheet player register, for name matching (you add)
data/processed/         deliveries.csv, player_teams.csv, player_ratings.csv (made by the scripts)
data/teams.json         purse, slots, retained squads (fill this)
data/auction_pool.csv   official auction list (fill this)
data/auction_history.csv           past auction prices (optional, you add)
data/auction_history_template.csv  format for past auction prices
models/                 price_model.pkl, results.json (made by price_model.py)
```

## Setup

```
pip install -r requirements.txt
```

Note: use pulp 2.x (pulp<3). Newer pulp doesnt come with a solver.

## Data (has to be downloaded by hand)

1. **Ball by ball data** - cricsheet.org -> Downloads -> Indian Premier League -> JSON.
   Unzip all the .json files into `data/raw/ipl_json/`.
   Also download the player register names file (cricsheet.org/register/names.csv) into `data/raw/names.csv`.
   It has full names like "Rinku Singh" for cricsheet names like "RK Singh", so name matching works much better.

2. **Team squads and purse** - `data/teams.json`. Fill in for each team:
   - `purse_cr`, `slots_left`, `overseas_slots_left` (from the retention list on iplt20.com)
   - `squad`: retained player names
   - `overseas_players`: which of them are overseas

   Purse for LSG, KKR, SRH, RCB and GT is already filled from news reports on the 2027 retentions, please double check.
   If `squad` is empty the app uses whoever played for the team last season (not accurate after retentions).
   Purse and slots can also be changed in the app sidebar.

3. **Auction player list** - `data/auction_pool.csv` with columns
   `name,country,role,base_price_cr,capped,cricsheet_name`.
   Get it from the official auction list on iplt20.com.
   `cricsheet_name` can be left empty; only fill it if the name doesnt match automatically
   (the app shows which players didnt match). Cricsheet uses names like "V Kohli", "JJ Bumrah".
   If a player got matched to the wrong person (eg "Sachin Yadav" -> "SA Yadav" who is Suryakumar),
   put `-` in `cricsheet_name` and he is treated as having no IPL data.
   The same goes for `squad` in teams.json: the exact cricsheet name always works (eg "CV Varun").
   If this file is empty the app runs in demo mode (all recent players, no prices).

4. **Past auction prices** (for the price model) - `data/auction_history.csv`, same format as
   `data/auction_history_template.csv`: `year,player,base_price_cr,price_cr,overseas` (overseas = 1 or 0).
   A Kaggle IPL auction dataset works for older years, add the recent auctions from Wikipedia / news sites.
   Without this file the app just uses base price as the estimated price.

## How to run

```
pip install -r requirements.txt
python src/build_stats.py
python src/ratings.py
python src/price_model.py      # only if you have auction_history.csv
streamlit run app.py
```

Run these from the project folder.

You can also check a team's needs in the terminal: `python src/team_needs.py LSG`

## How it works (short)

**Rating:** for each phase (overs 1-6, 7-15, 16-20) compare the player's strike rate / average
(batting) or economy / strike rate (bowling) with the league average. Small samples are pulled
towards average. Then it is converted to a percentile, so 80 means better than 80% of players.

**Need:** team strength in a slot = average rating of the best 2 players in that slot.
need = (70 - strength) / 70, so 0 means covered and 1 means nobody.

**Fit score:** mix of (rating in each slot x team need) and the best single slot.

**Price model:** for each auction year only the stats from before that year are used (no data leakage).
Price is log transformed because a few very expensive players make it skewed.

**Max bid:** est. price x (1 + 0.5 x need), +20% if there are 3 or fewer good players for that slot.

## Limitations

- Auction prices depend a lot on hype and bidding wars, so the price model wont be very accurate.
- Uncapped / new players have no IPL data, so they get no rating (could use domestic T20 data).
- Keepers are found from stumpings, so a keeper with no stumpings in 3 seasons is missed.
- Doesnt know pace vs spin, injuries, captaincy or home ground conditions.
- Squad and purse need to be updated by hand every season.

## Future work

- Add other T20 leagues (BBL, SA20, SMAT) for players with little IPL data
- Venue fit (eg spinners at the home ground)
- Track other teams' purse to guess bidding wars
- Test on the 2027 auction: compare what the app said for LSG vs what they actually bought
