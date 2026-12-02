"""
STEPS 5 & 6: Solution methodology + optimal solution + interpretation.

What this script does
  5a. Reports the model size and solver setup (for the 'methodology' section)
  5b. Solves the LP relaxation (binaries relaxed to [0,1]) -> a lower bound, and shows
      how big the relaxation gap is (this is WHY branch-and-bound is needed)
  5c. Re-solves the full MILP (or reads the cached optimum) and extracts the full plan,
      then independently verifies feasibility
  6.  Interpretation: warehouse table, utilisation, store assignment, sourcing,
      KPIs, charts and a network map

Run:  python results_analysis.py        (needs results/optimal_base.json from baselines.py,
                                         otherwise it will solve the MILP itself)
Out:  results/*.csv, results/*.png, results/key_findings.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pulp as pl

from data_generation import generate_data
from model import build_model, solve, verify_plan
from baselines import optimal, cost_of_open_set

RES = Path("results"); RES.mkdir(exist_ok=True)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)


def relax(prob):
    """Turn every binary variable into a continuous variable in [0,1] (LP relaxation)."""
    for v in prob.variables():
        if v.cat == "Integer":
            v.cat = "Continuous"
    return prob


# ======================================================================= STEP 5
def step5_methodology(data, opt_total):
    print("=" * 78 + "\nSTEP 5: SOLUTION METHODOLOGY\n" + "=" * 78)
    prob = build_model(data, single_sourcing=True)
    n_bin = sum(v.cat == "Integer" for v in prob.variables())
    print(f"Model type          : Mixed-Integer Linear Program (MILP), minimisation")
    print(f"Variables           : {len(prob.variables())} total "
          f"({n_bin} binary, {len(prob.variables()) - n_bin} continuous)")
    print(f"Constraints         : {len(prob.constraints)}")
    print(f"Solver              : CBC (COIN-OR) via PuLP, branch-and-cut")

    relaxed = relax(build_model(data, single_sourcing=True))
    relaxed.solve(pl.PULP_CBC_CMD(msg=False))
    lb = pl.value(relaxed.objective)
    gap = (opt_total - lb) / opt_total * 100
    print(f"\nLP relaxation bound : AED {lb:,.0f}   (binaries allowed to be fractional)")
    print(f"MILP optimum        : AED {opt_total:,.0f}")
    print(f"Relaxation gap      : {gap:.1f}%  -> the LP alone cannot give the answer;")
    print("                      branch-and-bound must close this gap by branching on y and z.")
    return dict(n_vars=len(prob.variables()), n_bin=n_bin, n_con=len(prob.constraints),
                lp_bound=lb, gap_pct=gap)


# ======================================================================= STEP 6
def get_optimal_plan(data):
    opt = optimal(data)                       # cached by baselines.py (or solved now)
    assert opt["status"] == "Optimal"
    # Re-solve with the optimal open set FIXED to recover the full flow plan quickly.
    total, costs, plan = cost_of_open_set(data, opt["open"], time_limit=300, gap=0.0, return_plan=True)
    assert abs(total - opt["total"]) < 1e-3 * opt["total"], "re-solve disagrees with cached optimum"
    return opt, total, costs, plan


def warehouse_table(data, plan):
    wh, prod, dist = data["warehouses"], data["products"], data["d_wr"]
    out = plan["outbound"].copy()
    out["space"] = out["units"] * out["product"].map(prod["volume"])
    out["km"] = [dist.loc[w, r] for w, r in zip(out.warehouse, out.store)]
    rows = []
    for w in plan["open"]:
        o = out[out.warehouse == w]
        chilled = o.loc[o["product"] == "Chilled", "units"].sum()
        rows.append(dict(
            warehouse=w, stores=o.store.nunique(), units=o.units.sum(),
            space_used=o.space.sum(), space_cap=wh.loc[w, "capacity"],
            space_util_pct=100 * o.space.sum() / wh.loc[w, "capacity"],
            cold_used=chilled, cold_cap=wh.loc[w, "cold_capacity"],
            cold_util_pct=(100 * chilled / wh.loc[w, "cold_capacity"]) if wh.loc[w, "cold_capacity"] else np.nan,
            fixed_cost=wh.loc[w, "fixed_cost"],
            avg_km=np.average(o.km, weights=o.units)))
    return pd.DataFrame(rows).set_index("warehouse").sort_values("units", ascending=False), out


def kpis(data, plan, costs, out):
    dem_total = data["demand"].sum().sum()
    total = sum(costs.values())
    return dict(
        total_cost=total, units=dem_total, cost_per_unit=total / dem_total,
        cost_per_store=total / len(data["stores"]),
        fixed_share=100 * costs["fixed"] / total,
        avg_km=np.average(out.km, weights=out.units), max_km=out.km.max(),
        pct_units_within_50km=100 * out.loc[out.km <= 50, "units"].sum() / out.units.sum())


def sourcing_table(plan):
    t = plan["inbound"].pivot_table(index="warehouse", columns=["supplier"], values="units", aggfunc="sum").fillna(0)
    return t.round(0)


# ---------------------------------------------------------------------- charts
def plot_map(data, plan, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s, w, r = data["suppliers"], data["warehouses"], data["stores"]
    open_w = plan["open"]
    colors = {k: c for k, c in zip(open_w, plt.cm.tab10(np.linspace(0, 1, 10))[:len(open_w)])}
    fig, ax = plt.subplots(figsize=(12, 8))
    # outbound lines (store -> its warehouse)
    for st, wn in plan["assign"].items() if plan.get("assign") else []:
        ax.plot([w.loc[wn, "lon"], r.loc[st, "lon"]], [w.loc[wn, "lat"], r.loc[st, "lat"]],
                color=colors[wn], lw=1.0, alpha=.7, zorder=1)
    # inbound lines (supplier -> warehouse), width ~ volume
    inb = plan["inbound"].groupby(["supplier", "warehouse"]).units.sum().reset_index()
    mx = inb.units.max()
    for _, row in inb.iterrows():
        ax.plot([s.loc[row.supplier, "lon"], w.loc[row.warehouse, "lon"]],
                [s.loc[row.supplier, "lat"], w.loc[row.warehouse, "lat"]],
                color="green", lw=0.6 + 4 * row.units / mx, alpha=.35, ls="--", zorder=0)
    for st in r.index:
        wn = plan["assign"][st]
        ax.scatter(r.loc[st, "lon"], r.loc[st, "lat"], s=25 + 25 * r.loc[st, "size"], color=colors[wn],
                   edgecolor="k", lw=.4, zorder=3)
    closed = [x for x in w.index if x not in open_w]
    ax.scatter(w.loc[closed, "lon"], w.loc[closed, "lat"], marker="X", s=90, color="lightgrey",
               edgecolor="grey", zorder=2, label="Closed candidate site")
    for wn in open_w:
        ax.scatter(w.loc[wn, "lon"], w.loc[wn, "lat"], marker="s", s=230, color=colors[wn],
                   edgecolor="k", lw=1.5, zorder=4)
        ax.annotate(wn, (w.loc[wn, "lon"], w.loc[wn, "lat"]), xytext=(7, 7), textcoords="offset points",
                    fontsize=8, fontweight="bold")
    for sn in s.index:
        ax.scatter(s.loc[sn, "lon"], s.loc[sn, "lat"], marker="^", s=170, color="green", edgecolor="k", zorder=4)
        ax.annotate(sn, (s.loc[sn, "lon"], s.loc[sn, "lat"]), xytext=(6, -12), textcoords="offset points",
                    fontsize=8, color="darkgreen")
    ax.scatter([], [], marker="s", s=120, color="white", edgecolor="k", label="Open warehouse (colour = its stores)")
    ax.scatter([], [], marker="^", s=120, color="green", label="Supplier (dashed = inbound)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(f"Optimal network: {len(open_w)} open warehouses and the stores each one serves")
    ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_costs_and_util(costs, wtab, out_cost_path, out_util_path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    labels = [k.capitalize() for k in costs]
    vals = list(costs.values())
    ax.pie(vals, labels=[f"{l}\nAED {v / 1000:,.0f}k" for l, v in zip(labels, vals)], autopct="%1.0f%%",
           startangle=90, colors=["#4C72B0", "#55A868", "#C44E52", "#CCB974"],
           wedgeprops=dict(width=.45, edgecolor="w"), pctdistance=.78)
    ax.set_title(f"Optimal monthly cost: AED {sum(vals) / 1000:,.0f}k")
    fig.tight_layout(); fig.savefig(out_cost_path, dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(wtab)); wd = .38
    ax.bar(x - wd / 2, wtab.space_util_pct, wd, label="Space utilisation", color="#4C72B0")
    ax.bar(x + wd / 2, wtab.cold_util_pct.fillna(0), wd, label="Cold-storage utilisation", color="#55A868")
    ax.axhline(100, color="red", ls="--", lw=1); ax.text(len(wtab) - .5, 101.5, "capacity limit", color="red", ha="right", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(wtab.index, rotation=25, ha="right")
    ax.set_ylabel("% of capacity used"); ax.set_ylim(0, 115)
    ax.set_title("Warehouse utilisation in the optimal network"); ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out_util_path, dpi=160); plt.close(fig)


# ------------------------------------------------------------------------- main
if __name__ == "__main__":
    data = generate_data()
    opt, total, costs, plan = get_optimal_plan(data)
    plan["assign"] = opt["assign"]

    meth = step5_methodology(data, opt["total"])

    print("\n" + "=" * 78 + "\nSTEP 5/6: OPTIMAL SOLUTION\n" + "=" * 78)
    ok = verify_plan(data, plan)
    print(f"Status: {opt['status']} | total monthly cost: AED {total:,.0f}")
    print("Open warehouses:", ", ".join(plan["open"]))
    for k, v in costs.items():
        print(f"  {k:9s}: AED {v:>9,.0f}  ({100 * v / total:4.1f}%)")

    wtab, out = warehouse_table(data, plan)
    print("\nWarehouse summary:")
    print(wtab.round(1).to_string())

    k = kpis(data, plan, costs, out)
    print("\nKPIs:")
    print(f"  Cost per unit delivered      : AED {k['cost_per_unit']:.2f}")
    print(f"  Cost per store per month     : AED {k['cost_per_store']:,.0f}")
    print(f"  Demand-weighted avg distance : {k['avg_km']:.1f} km (max {k['max_km']:.0f} km)")
    print(f"  Share of units within 50 km  : {k['pct_units_within_50km']:.0f}%")

    by_city = (pd.Series(plan["assign"]).rename("warehouse").to_frame()
               .join(data["stores"]["city"]).groupby(["city", "warehouse"]).size().rename("stores").reset_index())
    print("\nWhich warehouse serves which city:")
    print(by_city.to_string(index=False))

    src = sourcing_table(plan)
    print("\nInbound units by supplier -> warehouse:")
    print(src.to_string())
    sup_used = plan["inbound"].groupby(["supplier", "product"]).units.sum().unstack()
    print("\nSupplier utilisation (% of availability):")
    print((100 * sup_used / data["supply"]).round(0).to_string())

    # per-product view
    prod_cost = out.assign(c=[data["products"].loc[p, "cost_per_unit_km"] * km + data["warehouses"].loc[w, "handling"]
                              for p, km, w in zip(out["product"], out.km, out.warehouse)]
                           ).assign(cost=lambda d: d.c * d.units).groupby("product").agg(units=("units", "sum"), cost=("cost", "sum"))
    prod_cost["cost_per_unit"] = prod_cost.cost / prod_cost.units
    print("\nOutbound + handling cost by product:")
    print(prod_cost.round(2).to_string())

    # bottleneck flags (feeds Step 8)
    tight = wtab[(wtab.space_util_pct > 90) | (wtab.cold_util_pct > 90)]
    print("\nPotential bottlenecks (>90% of space or cold capacity):",
          list(tight.index) if len(tight) else "none")

    # ---- save everything
    wtab.round(2).to_csv(RES / "warehouse_summary.csv")
    out.drop(columns="space").round(2).to_csv(RES / "shipping_plan_outbound.csv", index=False)
    plan["inbound"].round(2).to_csv(RES / "shipping_plan_inbound.csv", index=False)
    by_city.to_csv(RES / "city_to_warehouse.csv", index=False)
    plot_map(data, plan, RES / "optimal_network_map.png")
    plot_costs_and_util(costs, wtab, RES / "cost_breakdown.png", RES / "warehouse_utilization.png")

    # ---- auto-written findings for the report
    top_fixed = costs["fixed"] / total * 100
    md = f"""# Key findings (auto-generated - check the numbers against your own run)

- The optimal network opens **{len(plan['open'])} of 12** candidate sites: {', '.join(plan['open'])}.
- Total modelled cost is **AED {total:,.0f} per month** (AED {k['cost_per_unit']:.2f} per unit delivered).
- **Fixed costs are {top_fixed:.0f}%** of the total, so network design (which sites to open) matters more than routing.
- Stores are served from an average of **{k['avg_km']:.0f} km** (max {k['max_km']:.0f} km); {k['pct_units_within_50km']:.0f}% of units travel under 50 km.
- LP relaxation bound is AED {meth['lp_bound']:,.0f}, i.e. {meth['gap_pct']:.1f}% below the optimum, which is why branch-and-bound is required.
- Highly utilised sites (>90% space or cold): {', '.join(tight.index) if len(tight) else 'none'}.
"""
    (RES / "key_findings.md").write_text(md)
    print("\nSaved: warehouse_summary.csv, shipping_plan_*.csv, city_to_warehouse.csv, "
          "optimal_network_map.png, cost_breakdown.png, warehouse_utilization.png, key_findings.md")