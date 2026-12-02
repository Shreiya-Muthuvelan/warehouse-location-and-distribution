"""
STEP 8: Duality / shadow-price (bottleneck) analysis.

Method
  A MILP has no meaningful duals, so we use the standard trick:
    1. take the optimal set of open warehouses from the MILP,
    2. FIX those binaries (y = 1 for open, y = 0 for closed),
    3. solve the remaining LP and read the dual values (shadow prices) of its constraints.

  Shadow price of a capacity constraint = how much the monthly cost falls if that capacity
  grows by ONE unit (valid for small changes while the same constraints stay binding).

What we get
  (a) shadow price of space and cold capacity at every open site  -> bottlenecks
  (b) check of the duals by direct perturbation (add capacity, re-solve, compare)
  (c) expansion decision rule: extra capacity is worth building only where
          shadow price per space unit  >  rent per space unit
  (d) cost-to-serve (demand duals) by store / city / product
  (e) value of opening each currently closed site
  (f) the "price of single sourcing" (LP at fixed open set vs. MILP)

Note: step (3) lets a store split its demand across the open warehouses (relaxing z),
which is what makes the capacity duals well defined.

Run:  python shadow_prices.py
Out:  results/shadow_prices.csv, expansion_curve.csv, closed_site_values.csv,
      store_cost_to_serve.csv, shadow_price_vs_rent.png, expansion_curve.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pulp as pl

from data_generation import generate_data, COLD_FRACTION, COLD_PREMIUM
from model import build_model
from baselines import optimal, cost_of_open_set

RES = Path("results"); RES.mkdir(exist_ok=True)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)


# ------------------------------------------------------------------ helpers
def with_bump(data, bumps):
    """Copy of the data with extra space (and proportional cold space) at some sites."""
    wh = data["warehouses"].copy()
    for w, delta in bumps.items():
        wh.loc[w, "capacity"] += delta
        if wh.loc[w, "cold"]:
            wh.loc[w, "cold_capacity"] += round(COLD_FRACTION * delta)
    d = dict(data); d["warehouses"] = wh
    return d


def solve_fixed_open_lp(data, open_set, **mk):
    """LP obtained by FIXING the open/close decisions (y) and letting stores split (no z)."""
    W = list(data["warehouses"].index)
    prob = build_model(data, single_sourcing=False, tight_linking=True, min_open=1, max_open=len(W),
                       closed=[w for w in W if w not in open_set], forced_open=list(open_set), **mk)
    for v in prob.vars_["y"].values():          # y is fixed by constraints; relax it so CBC returns duals
        v.cat = "Continuous"
    prob.solve(pl.PULP_CBC_CMD(msg=False))
    assert pl.LpStatus[prob.status] == "Optimal", "LP not optimal"
    return prob, pl.value(prob.objective)


def rent_per_space_unit(data, w):
    r = data["warehouses"].loc[w]
    return r["rent"] * (COLD_PREMIUM if r["cold"] else 1.0)


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    data = generate_data()
    opt = optimal(data)
    open_set = opt["open"]
    wh = data["warehouses"]
    W = list(wh.index)

    prob, lp_cost = solve_fixed_open_lp(data, open_set)
    print("=" * 78 + "\nSTEP 8: SHADOW PRICES (open set fixed, LP solved)\n" + "=" * 78)
    print(f"MILP optimum (single sourcing)          : AED {opt['total']:,.0f}")
    print(f"LP at the same open set (stores may split): AED {lp_cost:,.0f}")
    print(f"-> price of single sourcing at this network: AED {opt['total'] - lp_cost:,.0f} per month "
          f"({100 * (opt['total'] / lp_cost - 1):.1f}%)")

    # ---------------------------------------------------- (a) capacity shadow prices
    rows = []
    for w in open_set:
        pi_cap = -prob.cons_["cap"][w].pi          # AED saved per extra space unit
        pi_cold = -prob.cons_["cold"][w].pi        # AED saved per extra chilled unit
        # expansion adds space AND proportional cold space (30%) -> combined marginal value
        value = pi_cap + (COLD_FRACTION * pi_cold if wh.loc[w, "cold"] else 0.0)
        rent = rent_per_space_unit(data, w)
        rows.append(dict(warehouse=w, capacity=wh.loc[w, "capacity"],
                         shadow_space=pi_cap, shadow_cold=pi_cold,
                         expansion_value_per_unit=value, rent_per_unit=rent,
                         net_gain_per_unit=value - rent,
                         expand=("YES" if value > rent + 1e-9 else "no")))
    sp = pd.DataFrame(rows).set_index("warehouse").sort_values("expansion_value_per_unit", ascending=False)
    print("\n(a) Shadow prices at open sites (AED per month per extra unit):")
    print(sp.round(2).to_string())
    bott = sp[sp.expansion_value_per_unit > 1e-6]
    print(f"\nBinding (bottleneck) sites: {list(bott.index)}")
    print("Non-binding (price = 0): " + (", ".join(sp.index.difference(bott.index)) or "none"))

    sup_duals = {k: -c.pi for k, c in prob.cons_["supply"].items() if c.pi and abs(c.pi) > 1e-9}
    print("Supplier availability constraints binding:", sup_duals if sup_duals else "none (supply is never a bottleneck)")

    # -------------------------------------------- (b) verify duals by perturbation
    print("\n(b) Verification by direct perturbation (+50 space units, re-solve LP):")
    chk = []
    for w in bott.index:
        _, c2 = solve_fixed_open_lp(with_bump(data, {w: 50}), open_set)
        chk.append(dict(warehouse=w, dual_prediction=sp.loc[w, "expansion_value_per_unit"] * 50,
                        actual_saving=lp_cost - c2))
    chk = pd.DataFrame(chk).set_index("warehouse")
    chk["error_pct"] = 100 * (chk.actual_saving / chk.dual_prediction - 1)
    print(chk.round(1).to_string())

    # ------------------------------------- (c) expansion curve & decision rule
    deltas = [0, 250, 500, 1000, 1500, 2000, 3000]
    curve_rows = []
    for w in bott.index:
        base_c = lp_cost
        for dlt in deltas:
            c = base_c if dlt == 0 else solve_fixed_open_lp(with_bump(data, {w: dlt}), open_set)[1]
            curve_rows.append(dict(warehouse=w, added_space=dlt, monthly_saving=base_c - c,
                                   extra_rent=dlt * rent_per_space_unit(data, w)))
    curve = pd.DataFrame(curve_rows)
    curve["net_benefit"] = curve.monthly_saving - curve.extra_rent
    curve.round(1).to_csv(RES / "expansion_curve.csv", index=False)
    print("\n(c) Expansion value: monthly saving vs extra rent (AED/month)")
    best = curve.loc[curve.groupby("warehouse").net_benefit.idxmax()].set_index("warehouse")
    for w in bott.index:
        c = curve[curve.warehouse == w].set_index("added_space")
        line = "  ".join(f"+{d}: {c.loc[d, 'net_benefit']:+,.0f}" for d in deltas[1:])
        print(f"  {w:20s} net benefit ->  {line}")
    print("\n  Best expansion size tested per site:")
    for w, r in best.iterrows():
        txt = (f"add ~{int(r.added_space)} units -> net +AED {r.net_benefit:,.0f}/month"
               if r.net_benefit > 1 else "do not expand (extra rent exceeds savings)")
        print(f"   {w:20s} {txt}")

    # ------------------------------------------------ (d) cost-to-serve (demand duals)
    stores = data["stores"]
    cts = pd.DataFrame({p: {r: c.pi for (r, pp), c in prob.cons_["demand"].items() if pp == p}
                        for p in data["products"].index})
    cts["city"] = stores["city"]
    cts = cts.round(2)
    cts.to_csv(RES / "store_cost_to_serve.csv")
    print("\n(d) Marginal cost to deliver one more unit (AED), average by city:")
    print(cts.groupby("city")[list(data["products"].index)].mean().round(2).to_string())
    worst = cts.assign(avg=cts[list(data["products"].index)].mean(axis=1)).nlargest(5, "avg")
    print("Most expensive stores to serve at the margin:", ", ".join(f"{i} ({r.avg:.1f})" for i, r in worst.iterrows()))

    # --------------------------------------------- (e) value of opening closed sites
    # Evaluated with the TRUE single-sourcing MILP (the LP would wrongly let non-cold sites serve
    # only the ambient/bulky part of a store's demand).
    ce = []
    for c in [w for w in W if w not in open_set]:
        cost_c = cost_of_open_set(data, list(open_set) + [c], time_limit=240, gap=0.005)
        ce.append(dict(site=c, cold_capable=bool(wh.loc[c, "cold"]), fixed_cost=wh.loc[c, "fixed_cost"],
                       total_cost_if_opened=cost_c, change_vs_optimum=cost_c - opt["total"]))
    ce = pd.DataFrame(ce).sort_values("change_vs_optimum")
    ce.round(0).to_csv(RES / "closed_site_values.csv", index=False)
    print("\n(e) What if we ALSO opened one currently closed site? (true MILP; positive = more expensive)")
    print(ce.round(0).to_string(index=False))

    # ------------------------- (c2) cross-check one expansion with the exact MILP (not just the LP)
    print("\n(c2) Cross-check with the exact single-sourcing MILP:")
    xc = []
    for w, dlt in [(sp.index[0], 1000), ("Ras Al Khor Dubai", 250)]:
        c_m = cost_of_open_set(with_bump(data, {w: dlt}), open_set, time_limit=600, gap=0.0)
        saving_milp = opt["total"] - c_m
        saving_lp = curve[(curve.warehouse == w) & (curve.added_space == dlt)].monthly_saving.iloc[0] \
            if w in set(curve.warehouse) else np.nan
        rent = dlt * rent_per_space_unit(data, w)
        xc.append(dict(site=w, added_space=dlt, saving_LP=saving_lp, saving_MILP=saving_milp,
                       extra_rent=rent, net_benefit_MILP=saving_milp - rent))
    xc = pd.DataFrame(xc)
    print(xc.round(0).to_string(index=False))
    xc.round(1).to_csv(RES / "expansion_milp_check.csv", index=False)

    sp.round(3).to_csv(RES / "shadow_prices.csv")

    # ---------------------------------------------------------------- charts
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(sp)); w_ = .38
    ax.bar(x - w_ / 2, sp.expansion_value_per_unit, w_, color="#C44E52", label="Value of 1 extra space unit (shadow price)")
    ax.bar(x + w_ / 2, sp.rent_per_unit, w_, color="#4C72B0", label="Cost of 1 extra space unit (rent)")
    ax.set_xticks(x); ax.set_xticklabels(sp.index, rotation=25, ha="right")
    ax.set_ylabel("AED per space unit per month")
    ax.set_title("Where is extra capacity worth building?\n(red above blue = expand)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(RES / "shadow_price_vs_rent.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for w, g in curve.groupby("warehouse"):
        ax.plot(g.added_space, g.net_benefit / 1000, "o-", label=w)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("Extra space added (units)"); ax.set_ylabel("Net benefit (AED thousand / month)")
    ax.set_title("Net benefit of expanding a bottleneck site\n(cost savings minus extra rent)")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RES / "expansion_curve.png", dpi=160); plt.close(fig)
    print("\nSaved: shadow_prices.csv, expansion_curve.csv, store_cost_to_serve.csv, "
          "closed_site_values.csv, shadow_price_vs_rent.png, expansion_curve.png")