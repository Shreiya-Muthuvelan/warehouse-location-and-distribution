"""
STEP 2: Mathematical formulation implemented in PuLP.

build_model() takes scenario knobs (demand_mult, transport_mult, fixed_mult, d_max,
closed sites ...) so Step 7 (what-if analysis) is just a loop over this function.

Run:  python model.py     (builds + solves the base case as a smoke test)
"""
import time
import pulp as pl
from data_generation import generate_data, validate


def _make_vars(prefix, keys, **kwargs):
    """Version-proof replacement for LpVariable.dicts (removed in PuLP 4.x)."""
    return {k: pl.LpVariable(f"{prefix}_{i}", **kwargs) for i, k in enumerate(keys)}


def build_model(data, demand_mult=1.0, transport_mult=1.0, fixed_mult=1.0,
                d_max=None, min_open=2, max_open=8, closed=(), forced_open=(),
                tight_linking=True, single_sourcing=True, name="UAE_Network"):
    # ------------------------------------------------------------------ sets
    S = list(data["suppliers"].index)
    W = list(data["warehouses"].index)
    R = list(data["stores"].index)
    P = list(data["products"].index)
    d_max = d_max if d_max is not None else data["params"]["d_max"]

    # ------------------------------------------------------------- parameters
    wh, prod = data["warehouses"], data["products"]
    dem = (data["demand"] * demand_mult).round()          # d[r,p]
    sup = (data["supply"] * demand_mult).round()          # sup[s,p]
    dist_sw, dist_wr = data["d_sw"], data["d_wr"]
    disc = data["params"]["inbound_discount"]
    F = {w: wh.loc[w, "fixed_cost"] * fixed_mult for w in W}           # fixed cost
    cap = wh["capacity"].to_dict()                                     # space capacity
    cold = wh["cold_capacity"].to_dict()                               # chilled capacity
    h = wh["handling"].to_dict()                                       # handling AED/unit
    vol = prod["volume"].to_dict()                                     # space per unit
    tc = (prod["cost_per_unit_km"] * transport_mult).to_dict()         # AED per unit-km

    # eligible (warehouse, store) pairs: service-level distance constraint
    elig_w = {r: [w for w in W if dist_wr.loc[w, r] <= d_max] for r in R}
    elig_r = {w: [r for r in R if dist_wr.loc[w, r] <= d_max] for w in W}
    arcs_out = [(w, r, p) for r in R for w in elig_w[r] for p in P]
    arcs_in = [(s, w, p) for s in S for w in W for p in P]

    # -------------------------------------------------------------- variables
    prob = pl.LpProblem(name, pl.LpMinimize)
    y = _make_vars("open", W, cat="Binary")
    f = _make_vars("in", arcs_in, lowBound=0)       # supplier -> warehouse
    x = _make_vars("out", arcs_out, lowBound=0)     # warehouse -> store

    # -------------------------------------------------------------- objective
    fixed_cost = pl.lpSum(F[w] * y[w] for w in W)
    inbound_cost = pl.lpSum(tc[p] * disc * dist_sw.loc[s, w] * f[s, w, p] for (s, w, p) in arcs_in)
    outbound_cost = pl.lpSum(tc[p] * dist_wr.loc[w, r] * x[w, r, p] for (w, r, p) in arcs_out)
    handling_cost = pl.lpSum(h[w] * x[w, r, p] for (w, r, p) in arcs_out)
    prob += fixed_cost + inbound_cost + outbound_cost + handling_cost, "TotalCost"

    # ------------------------------------------------------------ constraints
    cons = dict(demand={}, cap={}, cold={}, supply={})      # kept so duals (shadow prices) can be read

    # C1 demand satisfaction: every store gets its full demand of each product
    for r in R:
        for p in P:
            c = pl.lpSum(x[w, r, p] for w in elig_w[r]) == dem.loc[r, p]
            prob += c, f"Demand_{r}_{p}"; cons["demand"][r, p] = c

    # C2 flow conservation: inbound = outbound at each warehouse (no stock build-up)
    for w in W:
        for p in P:
            prob += (pl.lpSum(f[s, w, p] for s in S)
                     == pl.lpSum(x[w, r, p] for r in elig_r[w])), f"Flow_{w}_{p}"

    # C3 supplier availability
    for s in S:
        for p in P:
            c = pl.lpSum(f[s, w, p] for w in W) <= sup.loc[s, p]
            prob += c, f"Supply_{s}_{p}"; cons["supply"][s, p] = c

    # C4 warehouse space capacity, switched on/off by y_w
    for w in W:
        c = (pl.lpSum(vol[p] * x[w, r, p] for r in elig_r[w] for p in P) <= cap[w] * y[w])
        prob += c, f"Cap_{w}"; cons["cap"][w] = c

    # C5 cold-storage capacity for chilled goods (0 for non-cold sites)
    for w in W:
        c = (pl.lpSum(x[w, r, "Chilled"] for r in elig_r[w]) <= cold[w] * y[w])
        prob += c, f"Cold_{w}"; cons["cold"][w] = c

    # C6 network size limits
    prob += pl.lpSum(y[w] for w in W) >= min_open, "MinOpen"
    prob += pl.lpSum(y[w] for w in W) <= max_open, "MaxOpen"

    # C7 SINGLE SOURCING: each store is served (for all products) by exactly ONE warehouse.
    #    z[w,r] = 1 if warehouse w serves store r  -> adds ~325 binary variables
    z = {}
    if single_sourcing:
        z = _make_vars("assign", [(w, r) for r in R for w in elig_w[r]], cat="Binary")
        for r in R:
            prob += pl.lpSum(z[w, r] for w in elig_w[r]) == 1, f"OneWH_{r}"
        for (w, r, p) in arcs_out:
            prob += x[w, r, p] <= dem.loc[r, p] * z[w, r], f"Link_{w}_{r}_{p}"
        for (w, r) in z:
            prob += z[w, r] <= y[w], f"Open_{w}_{r}"
    # C7b optional tightening cut for the multi-sourcing version (valid, strengthens LP relaxation)
    elif tight_linking:
        for (w, r, p) in arcs_out:
            prob += x[w, r, p] <= dem.loc[r, p] * y[w], f"Tight_{w}_{r}_{p}"

    # C8 scenario controls: disrupted / mandatory sites
    for w in closed:
        prob += y[w] == 0, f"Closed_{w}"
    for w in forced_open:
        prob += y[w] == 1, f"ForcedOpen_{w}"

    prob.vars_ = dict(y=y, f=f, x=x, z=z)
    prob.data_ = dict(dem=dem, sup=sup)
    prob.cons_ = cons
    prob.costs_ = dict(fixed=fixed_cost, inbound=inbound_cost,
                       outbound=outbound_cost, handling=handling_cost)
    prob.sets_ = dict(S=S, W=W, R=R, P=P)
    return prob


def solve(prob, time_limit=120, gap=0.0, msg=False):
    t0 = time.time()
    status = prob.solve(pl.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, gapRel=gap))
    elapsed = time.time() - t0
    y = prob.vars_["y"]
    opened = [w for w in prob.sets_["W"] if y[w].value() is not None and y[w].value() > 0.5]
    costs = {k: pl.value(v) for k, v in prob.costs_.items()}
    return dict(status=pl.LpStatus[status], total=pl.value(prob.objective),
                open=opened, costs=costs, seconds=round(elapsed, 2),
                n_binary=sum(v.cat == "Integer" for v in prob.variables()))


if __name__ == "__main__":
    data = generate_data()
    validate(data)
    prob = build_model(data)
    print(f"\nModel: {len(prob.variables())} variables "
          f"({sum(v.cat == 'Integer' for v in prob.variables())} binary), "
          f"{len(prob.constraints)} constraints")
    res = solve(prob)
    print(f"Status: {res['status']} | solve time: {res['seconds']}s")
    print(f"Total monthly cost: AED {res['total']:,.0f}")
    print("Open warehouses:", res["open"])
    for k, v in res["costs"].items():
        print(f"  {k:9s}: AED {v:,.0f}")


def extract_plan(prob):
    """Pull the solution out of a solved model: open sites, store->warehouse assignment, flows."""
    import pandas as pd
    v = prob.vars_
    opened = [w for w, var in v["y"].items() if var.value() is not None and var.value() > 0.5]
    out = [(w, r, p, var.value()) for (w, r, p), var in v["x"].items() if var.value() and var.value() > 1e-6]
    inn = [(s, w, p, var.value()) for (s, w, p), var in v["f"].items() if var.value() and var.value() > 1e-6]
    assign = {}
    for (w, r), var in v["z"].items():
        if var.value() is not None and var.value() > 0.5:
            assign[r] = w
    return dict(open=opened, assign=assign,
                outbound=pd.DataFrame(out, columns=["warehouse", "store", "product", "units"]),
                inbound=pd.DataFrame(inn, columns=["supplier", "warehouse", "product", "units"]))


def verify_plan(data, plan, d_max=None, tol=1e-3, single_sourcing=True, verbose=True, demand_mult=1.0):
    """Independent feasibility check of a solution (do NOT trust solver status alone)."""
    d_max = d_max if d_max is not None else data["params"]["d_max"]
    wh, prod = data["warehouses"], data["products"]
    dem = (data["demand"] * demand_mult).round()
    supply = (data["supply"] * demand_mult).round()
    out, inn = plan["outbound"], plan["inbound"]
    problems = []
    got = out.groupby(["store", "product"]).units.sum().unstack().reindex(dem.index).fillna(0)
    if (got - dem).abs().max().max() > tol: problems.append("demand not met")
    space = out.assign(v=out["product"].map(prod["volume"]) * out.units).groupby("warehouse").v.sum()
    if (space - wh.loc[space.index, "capacity"]).max() > tol: problems.append("space capacity exceeded")
    cold = out[out["product"] == "Chilled"].groupby("warehouse").units.sum()
    if (cold - wh.loc[cold.index, "cold_capacity"]).max() > tol: problems.append("cold capacity exceeded")
    if not set(out.warehouse) <= set(plan["open"]): problems.append("shipping from closed warehouse")
    if any(data["d_wr"].loc[w, r] > d_max + 1e-9 for w, r in zip(out.warehouse, out.store)):
        problems.append("service distance violated")
    if single_sourcing and (out.groupby("store").warehouse.nunique() > 1).any(): problems.append("store has >1 warehouse")
    fl = (inn.groupby(["warehouse", "product"]).units.sum()
          .sub(out.groupby(["warehouse", "product"]).units.sum(), fill_value=0)).abs().max()
    if fl > tol: problems.append("flow conservation broken")
    sup = inn.groupby(["supplier", "product"]).units.sum().unstack().reindex(supply.index).fillna(0)
    if (sup - supply).max().max() > tol: problems.append("supplier capacity exceeded")
    if verbose:
        print("Independent feasibility check:", "PASSED" if not problems else "FAILED -> " + "; ".join(problems))
    return not problems