# IPL Auction Player Recommender

An auction assistant for IPL teams. Pick a franchise (for example Lucknow Super Giants) and the app

1. finds what the squad is missing (for example "no good death bowler"),
2. ranks the players in the auction list by how well they fill **that team's** gaps,
3. predicts what each player will cost and suggests a maximum bid and cheaper backups, and
4. picks the best *set* of players that fits the purse, squad slots and overseas limit.

Built with Python, pandas, scikit-learn, XGBoost, PuLP and Streamlit on ball-by-ball data from every IPL match
(2008 to 2026) for the IPL 2027 mini auction (16 Dec 2026).

| | |
|---|---|
| ![Team needs](docs/screenshots/1_team_dashboard.png) | ![Auction targets](docs/screenshots/2_auction_targets.png) |
| Team dashboard: the squad and what it needs | Auction targets: fit, estimated price, max bid, tag |
| ![Best squad plan](docs/screenshots/3_best_squad_plan.png) | ![Compare players](docs/screenshots/4_compare_players.png) |
| Best squad plan (integer linear programming) | Compare players on a radar chart |

## Why I built this

A normal "top players" list is the same for every team. But a team that already has two great openers
does not need a third, and a team with no death bowler will pay a lot for one. So the same player should
get a different score for different teams. This project tries to do that, and also tells you how much to pay.

## Features

- **Player ratings (0 to 100)** in 7 roles: opener, middle order, finisher, powerplay bowling, middle-overs bowling,
  death bowling and wicketkeeper. Ratings are split by phase of the innings (overs 1-6, 7-15, 16-20), use the
  last 3 seasons only and count recent seasons more.
- **Team needs (gap analysis)** for all 10 teams, from the retained squad.
- **Auction targets** ranked by team fit, with filters for role, Indian / overseas and price.
- **Price prediction** by comparing Linear Regression, Random Forest and XGBoost.
- **Value score, max bid and tags** (PRIORITY, VALUE PICK, AVOID - overpriced) with a one-line reason for each player.
- **Backup players**: "if we lose this player, bid on these" (cosine similarity on the role ratings).
- **Best squad plan** with integer linear programming (PuLP) under purse, squad size and overseas limits.
- **Compare players** with a radar chart.
- **Simple live auction mode**: mark players as sold and everything updates.

## Example: Lucknow Super Giants

This is the real output of the app on the data in this repo (retained squad and purse as of 16 Dec 2026,
before the auction). It is what my model says, not advice.

**Needs.** LSG's best two death bowlers (Shahbaz Ahmed, Kuldeep Yadav) average a rating of 30.8 / 100, so
death bowling is the only HIGH need (need score 0.56). Every other role is covered (LOW).

**Top targets for that need**

| Player | Fit | Est. price | Max bid | Why |
|---|---|---|---|---|
| Jaydev Unadkat | 98.8 | ₹4.34 Cr | ₹6.75 Cr | death economy 10.25, 23 wickets in the last 3 seasons |
| Trent Boult | 97.3 | ₹6.97 Cr | ₹10.75 Cr | death economy 9.57, 40 wickets in the last 3 seasons |
| AM Ghazanfar | 75.5 | ₹4.14 Cr | ₹6.25 Cr | rating 73/100 at the death |

The app also flags players it thinks are poor value for LSG, for example Hasaranga, Deepak Chahar and
Theekshana ("AVOID - overpriced": low fit for the need but expensive).

**Best squad plan** (8 slots, 4 overseas allowed): the optimiser picks the three death bowlers above plus five cheap
batters, 8 players for about ₹24.9 Cr in total. Those five are low-fit fillers because LSG has no other need
(see limitations).

## How it works

```
Cricsheet JSON (1,243 matches)           auction history, auction list, retained squads
        |                                          |
   build_stats.py                                  |
   one row per ball (295,557 balls)                |
        |                                          |
     ratings.py  --> player_ratings.csv            |
   0-100 per role, phase-wise                      |
        |                                          |
        +----------------+-------------------------+
        |                |                         |
  team_needs.py     price_model.py            recommend.py
  what is missing   predicts the price   fit, value, max bid, tags, backups
        |                |                         |
        +----------------+-------------------------+
                         |
                   optimizer.py (PuLP)  -->  app.py (Streamlit)
```

**Ratings.** For every phase I compare a player with the league average: strike rate and average for batters,
economy and bowling strike rate for bowlers. Only the last 3 seasons are used (weights 1.0, 0.6, 0.3), because
scoring has gone up a lot since the Impact Player rule came in 2023 (from 8.5 runs an over in 2022 to 9.9 in 2026),
so old numbers come from a different game. Players with few balls are pulled towards the
average (`shrink = balls / (balls + 40)`), so one lucky innings does not make someone a star. The score is then
turned into a percentile: 80 means better than 80% of rated players.

**Need.** For each role, strength is the average rating of the team's best 2 players (best 1 for keeper).
`need = (70 - strength) / 70`, so 0 means covered and 1 means nobody in the squad can do it.
HIGH is 0.4 or more, MEDIUM is 0.15 or more.

**Fit score.** A mix of two things: the player's ratings weighted by the team's needs, averaged over all roles (40%),
and the player's best single role, boosted when the team needs it (60%). The second part is there so a specialist
is not punished for being good at only one thing.

**Max bid.** `estimated price x (1 + 0.5 x need)`, plus 20% if there are 3 or fewer good options for that role.

**Best squad plan.** Each player is a yes/no variable, the goal is the highest total fit, and the rules are:
total price within the purse, number of players within the slots, overseas within the overseas slots,
at most 3 players for the same role, and at least one good player for every HIGH need.
This is a knapsack-style problem. Taking the top players one by one can use up the budget on two big names,
and the optimiser avoids that.

**Backups.** Cosine similarity between the 7 role ratings, only among players who are not more expensive.
It measures the shape of the skills, so a cheaper version of the same type of player ranks high.

## Price model results

Target: auction price in ₹ Cr, trained on log(price) because a few players go for 20 Cr or more.
Training data: 615 sold players from the 2022 to 2026 auctions. For each auction year the player stats come only from
seasons **before** that year, so the model never sees the future.

5-fold cross-validation:

| Model | MAE (₹ Cr) | RMSE (₹ Cr) | R² |
|---|---|---|---|
| Linear Regression | 1.85 | 3.42 | 0.347 |
| **Random Forest (used in the app)** | **1.81** | **3.27** | **0.400** |
| XGBoost | 1.84 | 3.33 | 0.377 |

- The base price is by far the most important feature (importance 0.60). Then the number of IPL matches (0.11)
  and the overall player rating (0.09).
- **A harder test:** training only on auctions before 2026 and predicting the 2026 auction (notebook section 6.8)
  gives a Random Forest R² of 0.36 and MAE of about ₹2.0 Cr. That is lower than cross-validation, and it is the
  more honest number because the model never saw that year.
- **What did not help:** I also tried extra features (previous auction price, role, auction year, mega or mini auction),
  a different target (price divided by base price) and training on more years (2018 to 2026). For Random Forest and
  XGBoost, cross-validation MAE stayed between 1.76 and 1.81 and R² between 0.36 and 0.42, so nothing clearly beat
  the simple setup. On the 2026 holdout the extended setup had a lower R² for all three models. So the app uses the
  simple model.
- R² around 0.4 is not surprising. About half of the sold players (51%) go for exactly their base price, and the
  rest depend on bidding wars and hype that stats cannot see. A big gap between predicted and actual price is also
  what makes a "value pick".

## Quick start

The repo already has the processed ratings and the trained model, so the app runs without downloading anything:

```
git clone https://github.com/22f3000804/Ipl_auction.git
cd Ipl_auction
pip install -r requirements.txt
streamlit run app.py
```

Tested with Python 3.12. scikit-learn and xgboost are pinned because the saved model is a pickle.
PuLP must be 2.x (`pulp<3`), because newer versions do not ship with a solver.

You can also check one team in the terminal: `python src/team_needs.py LSG`

### Rebuild everything from the raw data

1. Download the IPL JSON files from cricsheet.org (Downloads -> Indian Premier League) and unzip them into `data/raw/ipl_json/`.
2. Run:

```
python src/build_stats.py      # json -> data/processed/deliveries.csv, player_teams.csv
python src/ratings.py          # -> data/processed/player_ratings.csv
python src/price_model.py      # trains the 3 models, saves the best to models/
streamlit run app.py
```

## Using it for another season or team

- `data/teams.json`: purse, slots left, overseas slots left and retained squad for each team.
  The purse and slots can also be changed in the app sidebar.
- `data/auction_pool.csv`: the players in the auction (`name,country,role,base_price_cr,capped,cricsheet_name`).
  `cricsheet_name` can be empty. Fill it only when the automatic name match fails (the app lists unmatched players).
  Put `-` if a player was matched to the wrong person and should be treated as having no IPL data.
- `data/auction_history.csv`: past prices for the price model (`year,player,base_price_cr,price_cr,overseas`).

## Project structure

```
app.py                  Streamlit app (5 pages)
src/build_stats.py      Cricsheet JSON -> one row per ball
src/ratings.py          player ratings 0-100 per role
src/team_needs.py       what a team is missing
src/price_model.py      price prediction, compares 3 models
src/recommend.py        fit score, value, max bid, tags, reasons, backups
src/optimizer.py        best squad with PuLP
src/helpers.py          loading files, matching names like "Rinku Singh" to "RK Singh"
notebooks/              full analysis: EDA, ratings, price model experiments, recommender, optimiser
data/teams.json         purse, slots and retained squads
data/auction_pool.csv   the 296 players in the auction list
data/auction_history.csv  sold players 2022-2026, for the price model
data/processed/         ratings and match squads (the 44 MB ball-by-ball file is rebuilt, not stored)
models/                 saved price model and its results
docs/screenshots/       images used in this README
```

About 1,000 lines of Python. The notebook `notebooks/ipl_auction_recommender.ipynb` walks through the whole
project, including EDA on how T20 batting changed after 2023 and the price model experiments. It was written to
run on Kaggle (it finds its files under `/kaggle/input`); to run it locally it needs the files listed in its first cell.

## Data sources

- **Ball-by-ball data and player register:** Cricsheet (cricsheet.org), every IPL match 2008 to 2026.
- **Auction, retention and trade history 2014 to 2026:** the 360analytika IPL auction dataset.
- **Auction player list:** iplt20players.com.
- **Retained squads and purses:** news reports (Newsdrum, myKhel, IPL.com). The sources disagreed a little for MI, LSG and PBKS,
  so double check `teams.json` before relying on it.

## Limitations

- **Most of the auction list has no IPL data.** Only 67 of the 296 players in the list match a player with IPL
  matches in the last 3 seasons. The rest (uncapped and new overseas players) get no rating, so their fit score is 0 and
  their price estimate comes from base price only. Name matching is deliberately strict, so a few may be missed.
- **The optimiser fills leftover slots.** If a team has only one real need, the other picks in the plan are cheap
  low-fit players. A real analyst would leave those slots empty.
- The price model explains only about 40% of the variation in prices. Treat estimates as a rough guide.
- Keepers are detected from stumpings (Cricsheet does not label keepers), so a keeper with no stumpings in 3 seasons is missed.
- Needs ignore age, injuries, fitness and captaincy, and there is no pace vs spin or home-ground effect yet.
- Squads and purses are entered by hand and must be updated every season.

## Future work

- Add other T20 leagues (BBL, SA20, domestic SMAT) so players with no IPL history can be rated.
- Time-based cross-validation as the main test, instead of shuffled folds.
- Pace vs spin split and venue fit (for example spinners at the home ground).
- Track other teams' purses and needs to guess where bidding wars will happen.
- Back-test: compare what the app recommended with who each team actually bought on 16 Dec 2026.


## Future work

- Add other T20 leagues (BBL, SA20, SMAT) for players with little IPL data
- Venue fit (eg spinners at the home ground)
- Track other teams' purse to guess bidding wars
- Test on the 2027 auction: compare what the app said for LSG vs what they actually bought
