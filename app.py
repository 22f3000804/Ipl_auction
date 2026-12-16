# IPL Auction Player Recommender - streamlit app
# run:  streamlit run app.py

import sys
import os
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append("src")
from helpers import load_teams, load_ratings, get_squad, get_overseas_in_squad, file_exists
from team_needs import team_needs, SLOT_NAMES
from recommend import load_pool, score_players, find_backups
from optimizer import best_squad
from ratings import ALL_SLOTS

st.set_page_config(page_title="IPL Auction Recommender", layout="wide")

if not file_exists("data/processed/player_ratings.csv"):
    st.error("No data yet. Put the cricsheet json files in data/raw/ipl_json/ and run:\n\n"
             "python src/build_stats.py\n\npython src/ratings.py")
    st.stop()


@st.cache_data
def get_data():
    return load_ratings(), load_teams()


ratings, teams = get_data()

# ---------------- sidebar ----------------
st.sidebar.title("IPL Auction Recommender")
team_codes = list(teams.keys())
code = st.sidebar.selectbox("Team", team_codes, index=team_codes.index("LSG"),
                            format_func=lambda c: f"{c} - {teams[c]['full_name']}")
team = teams[code]

st.sidebar.markdown("**Auction budget** (edit if teams.json is wrong)")
purse = st.sidebar.number_input("Purse left (Cr)", 0.0, 150.0, float(team.get("purse_cr") or 0.0), 0.25)
slots = st.sidebar.number_input("Squad slots left", 0, 25, int(team.get("slots_left") or 0))
overseas_slots = st.sidebar.number_input("Overseas slots left", 0, 8, int(team.get("overseas_slots_left") or 0))

page = st.sidebar.radio("Page", ["Team Dashboard", "Auction Targets", "Best Squad Plan",
                                 "Compare Players", "Model Results"])

squad, squad_source = get_squad(code, teams, ratings)
needs = team_needs(squad, ratings)
pool, demo_mode, missing = load_pool(ratings, squad)

# simple live auction: remove players who are already sold to other teams
sold = st.sidebar.multiselect("Already sold (remove from list)", sorted(pool["name"].tolist()))
pool = pool[~pool["name"].isin(sold)]

scored, price_source = score_players(pool, ratings, needs, purse)

if demo_mode:
    st.warning("Demo mode: no data/auction_pool.csv yet, so the list below is ALL recent IPL players "
               "not in this squad, with no prices. Add the official auction list for real results.")
if squad_source != "teams.json":
    st.info(f"Squad for {code} is guessed from {squad_source}. Add the retained players to data/teams.json.")
if purse == 0 or slots == 0:
    st.warning("Purse or slots is 0 - set them in the sidebar.")

# ---------------- pages ----------------
if page == "Team Dashboard":
    st.header(f"{team['full_name']} - squad and needs")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Squad size", len(squad))
    c2.metric("Purse left", f"₹{purse} Cr")
    c3.metric("Slots left", slots)
    c4.metric("Overseas slots left", overseas_slots)

    st.subheader("What the team needs")
    colors = {"HIGH": "#d62728", "MEDIUM": "#ff7f0e", "LOW": "#2ca02c"}
    fig = px.bar(needs.sort_values("need"), x="need", y="slot_name", color="level",
                 color_discrete_map=colors, orientation="h",
                 labels={"need": "Need (0 = covered, 1 = nothing there)", "slot_name": ""})
    fig.update_layout(height=380, xaxis_range=[0, 1])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(needs[["slot_name", "level", "need", "strength", "best_players"]],
                 hide_index=True, width="stretch")

    st.subheader("Current squad")
    sq = ratings[ratings.index.isin(squad)][["role", "overall", "best_slot", "matches", "runs",
                                              "bat_sr", "wickets", "econ"]]
    st.dataframe(sq.sort_values("overall", ascending=False), width="stretch")
    not_rated = [p for p in squad if p not in ratings.index]
    if not_rated:
        st.caption("No IPL data for: " + ", ".join(not_rated))

elif page == "Auction Targets":
    st.header(f"Who should {code} bid on?")
    st.caption(f"Prices from: {price_source}")
    if missing:
        st.caption(f"{len(missing)} players in the auction list had no IPL data / name not matched: "
                   + ", ".join(missing[:15]) + (" ..." if len(missing) > 15 else ""))

    c1, c2, c3 = st.columns(3)
    roles = c1.multiselect("Role", sorted(scored["role"].unique()))
    nat = c2.selectbox("Players", ["All", "Indian only", "Overseas only"])
    max_price = c3.slider("Max est. price (Cr)", 0.0, max(1.0, float(scored["est_price"].max())),
                          max(1.0, float(scored["est_price"].max())))

    view = scored.copy()
    if roles:
        view = view[view["role"].isin(roles)]
    if nat == "Indian only":
        view = view[view["overseas"] == 0]
    elif nat == "Overseas only":
        view = view[view["overseas"] == 1]
    view = view[view["est_price"] <= max_price]

    view["fills_need"] = view["fills"].map(lambda s: SLOT_NAMES.get(s, "-"))
    st.dataframe(view.head(30)[["name", "role", "fills_need", "fit", "est_price", "max_bid", "value", "tag"]],
                 hide_index=True, width="stretch",
                 column_config={"est_price": "Est. price (Cr)", "max_bid": "Max bid (Cr)", "fit": "Fit score"})

    st.subheader("Player details")
    pick = st.selectbox("Pick a player", view.head(30)["name"].tolist())
    if pick:
        row = view[view["name"] == pick].iloc[0]
        st.write(f"**Why?** {row['reason']}")
        st.write(f"Estimated price ₹{row['est_price']} Cr, don't go above ₹{row['max_bid']} Cr.")
        b = find_backups(pick, scored)
        if len(b):
            st.write("**If we lose this player, backups:**")
            st.dataframe(b[["name", "role", "fit", "est_price", "similarity"]], hide_index=True)

elif page == "Best Squad Plan":
    st.header(f"Best buys for {code} within ₹{purse} Cr")
    st.caption("Uses linear programming (PuLP) to pick the best combination, "
               "not just the top players one by one.")
    if purse == 0 or slots == 0:
        st.stop()
    plan, note = best_squad(scored, needs, purse, slots, overseas_slots)
    if note:
        st.warning(note)
    if len(plan):
        c1, c2, c3 = st.columns(3)
        c1.metric("Players", len(plan))
        c2.metric("Total est. cost", f"₹{plan['est_price'].sum():.2f} Cr")
        c3.metric("Overseas", int(plan["overseas"].sum()))
        plan = plan.copy()
        plan["fills_need"] = plan["fills"].map(lambda s: SLOT_NAMES.get(s, "-"))
        st.dataframe(plan[["name", "role", "fills_need", "fit", "est_price", "max_bid", "reason"]],
                     hide_index=True, width="stretch")

elif page == "Compare Players":
    st.header("Compare players")
    names = sorted(ratings[ratings["matches"] >= 5].index.tolist())
    chosen = st.multiselect("Pick 2-3 players", names, max_selections=3)
    if chosen:
        fig = go.Figure()
        labels = [SLOT_NAMES[s] for s in ALL_SLOTS]
        for p in chosen:
            vals = ratings.loc[p, ALL_SLOTS].tolist()
            fig.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=labels + [labels[0]], fill="toself", name=p))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=500)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ratings.loc[chosen, ["role", "overall", "matches", "runs", "bat_sr", "bat_avg",
                                          "wickets", "econ", "death_econ"]], width="stretch")

elif page == "Model Results":
    st.header("Price prediction model")
    if not os.path.exists("models/results.json"):
        st.info("Model not trained yet. Add data/auction_history.csv and run: python src/price_model.py")
    else:
        res = json.load(open("models/results.json"))
        st.write(f"Best model: **{res['best']}** (5-fold cross validation)")
        st.dataframe(pd.DataFrame(res["results"]), hide_index=True)
        if res["importance"]:
            imp = pd.Series(res["importance"]).sort_values()
            fig = px.bar(imp, orientation="h", labels={"value": "importance", "index": ""})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, width="stretch")
