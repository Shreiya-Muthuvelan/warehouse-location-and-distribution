"""
STEP 4: Baseline (non-optimal) solutions and comparison with the MILP optimum.

Baseline A  "Open everything, nearest warehouse"
            All 12 sites open. Each store is served by its nearest feasible warehouse
            (cold-capable, with space left). Naive current-practice benchmark.
Baseline B  "Nearest warehouse, close unused sites"
            Same assignment as A, but sites that serve no store are closed.
            A sensible planner's rule of thumb.
Baseline C  "Greedy DROP heuristic"
            Start with all sites open; repeatedly close the site whose closure cuts total
            cost the most (evaluated with the fast multi-sourcing LP); stop when no closure helps.
            The final open set is then costed with the true single-sourcing model.
OPTIMAL     Full single-sourcing MILP.

Run:  python baselines.py          (first run ~2-3 min; optimum is cached in results/)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_generation import generate_data
from model import build_model, solve, extract_plan, verify_plan

RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)
CACHE = RESULTS / "optimal_base.json"


# ---------------------------------------------------------------- cost evaluator
def greedy_inbound(data, load):
    """Inbound plan: each warehouse takes from the nearest supplier that still has stock."""
    S = list(data["suppliers"].index)
    left = data["supply"].copy().astype(float)
    cost = 0.0
    for p in data["products"].index:
        t = data["products"].loc[p, "cost_per_unit_km"] * data["params"]["inbound_discount"]
        for w, need in sorted(((w, load[w, p]) for w in data["warehouses"].index), key=lambda z: -z[1]):
            for s in sorted(S, key=lambda s: data["d_sw"].loc[s, w]):
                q = min(need, left.loc[s, p])
                cost += q * t * data["d_sw"].loc[s, w]
                left.loc[s, p] -= q
                need -= q
                if need <= 1e-9:
                    break
            assert need <= 1e-6, "Supply shortage in baseline"
    return cost


def evaluate_assignment(data, assign, open_set):
    """Cost breakdown for 'store -> warehouse' assignment with greedy inbound routing."""
    wh, prod, dem = data["warehouses"], data["products"], data["demand"]
    load = {(w, p): 0.0 for w in wh.index for p in prod.index}
    outbound = handling = 0.0
    for r, w in assign.items():
        for p in prod.index:
            q = dem.loc[r, p]
            load[w, p] += q
            outbound += q * prod.loc[p, "cost_per_unit_km"] * data["d_wr"].loc[w, r]
            handling += q * wh.loc[w, "handling"]
    fixed = wh.loc[list(open_set), "fixed_cost"].sum()
    return dict(fixed=fixed, inbound=greedy_inbound(data, load), outbound=outbound, handling=handling)


# --------------------------------------------------------------------- baselines
def nearest_assignment(data):
    """Assign each store (most constrained first) to the nearest cold-capable warehouse with space left."""
    wh, prod, dem = data["warehouses"], data["products"], data["demand"]
    space_left = wh["capacity"].astype(float).copy()
    cold_left = wh["cold_capacity"].astype(float).copy()
    need_space = (dem * prod["volume"]).sum(axis=1)
    assign = {}
    n_opts = {r: sum(data["d_wr"].loc[w, r] <= data["params"]["d_max"] and wh.loc[w, "cold"]
                     for w in wh.index) for r in need_space.index}
    # most constrained stores first (fewest eligible cold sites), then largest first
    order = sorted(need_space.index, key=lambda r: (n_opts[r], -need_space[r]))
    for r in order:
        cands = [w for w in data["d_wr"][r].sort_values().index
                 if data["d_wr"].loc[w, r] <= data["params"]["d_max"]
                 and space_left[w] >= need_space[r] and cold_left[w] >= dem.loc[r, "Chilled"]]
        w = cands[0]
        assign[r] = w
        space_left[w] -= need_space[r]
        cold_left[w] -= dem.loc[r, "Chilled"]
    return assign


def baseline_A_B(data):
    assign = nearest_assignment(data)
    all_sites = list(data["warehouses"].index)
    used = sorted(set(assign.values()))
    A = evaluate_assignment(data, assign, all_sites)
    B = evaluate_assignment(data, assign, used)
    return (A, all_sites), (B, used)


def cost_of_open_set(data, open_set, time_limit=30, gap=0.01, return_plan=False, **mk):
    """Cost of an open set under the TRUE model (single sourcing, optimal assignment).
    mk = scenario parameters for build_model (demand_mult, transport_mult, fixed_mult, d_max ...).
    Returns inf if the set cannot serve all stores (always checks feasibility, not just status)."""
    W = list(data["warehouses"].index)
    prob = build_model(data, single_sourcing=True, min_open=1, max_open=len(W),
                       closed=[w for w in W if w not in open_set], forced_open=list(open_set), **mk)
    r = solve(prob, time_limit=time_limit, gap=gap)
    bad = (np.inf, None, None) if return_plan else np.inf
    if r["status"] != "Optimal":
        return bad
    plan = extract_plan(prob)
    if not verify_plan(data, plan, d_max=mk.get("d_max"), demand_mult=mk.get("demand_mult", 1.0), verbose=False):
        return bad
    return (r["total"], r["costs"], plan) if return_plan else r["total"]


def greedy_drop(data, max_open=8, verbose=True, start=None, **mk):
    """Start with all (allowed) sites open; repeatedly close the site that lowers total cost the most."""
    W = list(data["warehouses"].index)
    current = set(start if start is not None else W)
    cur_cost = cost_of_open_set(data, current, **mk)
    while len(current) > 1:
        trials = {w: cost_of_open_set(data, current - {w}, **mk) for w in current}
        w_best = min(trials, key=trials.get)
        if trials[w_best] == np.inf:
            break
        if trials[w_best] < cur_cost - 1e-6 or len(current) > max_open:
            current.remove(w_best)
            cur_cost = trials[w_best]
            if verbose:
                print(f"   close {w_best:22s} -> cost {cur_cost:,.0f}  ({len(current)} open)")
        else:
            break
    return sorted(current)


# ---------------------------------------------------------------------- optimum
def optimal(data, refresh=False):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    prob = build_model(data, single_sourcing=True)
    r = solve(prob, time_limit=900, gap=0.0)
    plan = extract_plan(prob)
    out = dict(status=r["status"], total=r["total"], costs=r["costs"], open=r["open"],
               seconds=r["seconds"], assign=plan["assign"])
    CACHE.write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    data = generate_data()
    rows = {}

    print("Baselines A and B (nearest-warehouse rule)...")
    (A, a_open), (B, b_open) = baseline_A_B(data)
    rows["A: Open all + nearest"] = (A, a_open)
    rows["B: Nearest, close unused"] = (B, b_open)

    print("Baseline C (greedy drop heuristic)...")
    c_open = greedy_drop(data)
    c_total, c_costs, _ = cost_of_open_set(data, c_open, time_limit=120, gap=0.0, return_plan=True)
    rows["C: Greedy drop heuristic"] = (c_costs, c_open)

    print("Optimal MILP (single sourcing) - may take a couple of minutes the first time...")
    opt = optimal(data)
    assert opt["status"] == "Optimal"
    rows["OPTIMAL (MILP)"] = (opt["costs"], opt["open"])
    print(f"   status {opt['status']}, solve time {opt['seconds']} s")

    table = pd.DataFrame({k: dict(**{"open sites": len(o)}, **c, total=sum(c.values()))
                          for k, (c, o) in rows.items()}).T
    best = table.loc["OPTIMAL (MILP)", "total"]
    table["excess vs optimal (%)"] = ((table["total"] / best - 1) * 100).round(1)
    table["optimum saves (%)"] = ((1 - best / table["total"]) * 100).round(1)
    pd.set_option("display.width", 200)
    print("\nMonthly cost comparison (AED):")
    print(table.round(0).astype({"open sites": int}).to_string())
    table.round(1).to_csv(RESULTS / "baseline_comparison.csv")
    for k, (c, o) in rows.items():
        print(f"\n{k}: {sorted(o)}")

    # ---- chart
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = ["fixed", "inbound", "outbound", "handling"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(table))
    for part, col in zip(parts, ["#4C72B0", "#55A868", "#C44E52", "#CCB974"]):
        ax.bar(table.index, table[part] / 1000, bottom=bottom, label=part.capitalize(), color=col)
        bottom += table[part].values / 1000
    for i, t in enumerate(table["total"]):
        ax.text(i, t / 1000 + 5, f"{t / 1000:,.0f}k", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Monthly cost (AED thousand)")
    ax.set_title("Baselines vs optimal network design")
    plt.xticks(rotation=15, ha="right"); ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(RESULTS / "cost_comparison.png", dpi=150)
    print("\nSaved results/baseline_comparison.csv and results/cost_comparison.png")