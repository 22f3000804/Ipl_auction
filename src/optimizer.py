# Step 6: pick the best SET of players, not just top 10
# linear programming with pulp (use pulp 2.x, it comes with the CBC solver):
#   maximise total fit
#   total price <= purse, players <= slots left, overseas <= overseas slots left
#   at least 1 good player for every HIGH need slot, max 3 for the same slot

import pulp

GOOD = 60  # rating needed to count as "covering" a slot
MAX_PER_SLOT = 3  # dont buy 8 middle order batters


def best_squad(scored, needs, purse, slots, overseas_slots, top_n=80):
    # only look at the top players, otherwise it gets slow and pointless
    cand = scored.head(top_n).reset_index(drop=True)
    high_needs = needs[needs["need"] >= 0.4]["slot"].tolist()

    result = solve(cand, high_needs, purse, slots, overseas_slots)
    note = ""
    if result is None:
        # cant cover all needs with this money, drop the slot rules and try again
        result = solve(cand, [], purse, slots, overseas_slots)
        note = "Could not cover every high need with this purse, so slot rules were dropped."
    if result is None:
        return cand.head(0), "No solution - check purse and slots."
    return result, note


def solve(cand, must_cover, purse, slots, overseas_slots):
    prob = pulp.LpProblem("auction", pulp.LpMaximize)
    x = [pulp.LpVariable(f"p{i}", cat="Binary") for i in range(len(cand))]

    prob += pulp.lpSum(cand.loc[i, "fit"] * x[i] for i in range(len(cand)))

    prob += pulp.lpSum(cand.loc[i, "est_price"] * x[i] for i in range(len(cand))) <= purse
    prob += pulp.lpSum(x) <= slots
    prob += pulp.lpSum(cand.loc[i, "overseas"] * x[i] for i in range(len(cand))) <= overseas_slots

    for slot in cand["fills"].unique():
        if slot == "none":
            continue
        same = [i for i in range(len(cand)) if cand.loc[i, "fills"] == slot]
        prob += pulp.lpSum(x[i] for i in same) <= MAX_PER_SLOT

    for slot in must_cover:
        good = [i for i in range(len(cand)) if cand.loc[i, slot] >= GOOD]
        if len(good) == 0:
            continue
        prob += pulp.lpSum(x[i] for i in good) >= 1

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[prob.status] != "Optimal":
        return None
    picked = [i for i in range(len(cand)) if x[i].value() > 0.5]
    return cand.loc[picked].sort_values("fit", ascending=False)
