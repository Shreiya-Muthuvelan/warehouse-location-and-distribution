"""
STEP 7: What-if / sensitivity analysis.

For every scenario we compute
  (1) the RE-OPTIMISED network (full MILP re-solve, 1% optimality gap)
  (2) the UNCHANGED network: keep the base-case open sites, only re-assign stores/flows
      -> the gap between (1) and (2) is the VALUE OF ADAPTING the network
  (3) for key scenarios, the greedy-drop heuristic (Baseline C) -> does the heuristic keep up?

Everything is cached in results/scenarios_cache.json, so the script is RESUMABLE:
if it stops (or you press Ctrl+C), run it again and it continues where it left off.

Run:  python scenario_analysis.py            (~20-40 min the first time)
      python scenario_analysis.py --quick    (only 6 core scenarios, ~8 min)
Out:  results/scenario_results.csv + 4 charts
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_generation import generate_data
from model import build_model, solve, extract_plan, verify_plan
from baselines import optimal, cost_of_open_set, greedy_drop

RES = Path("results"); RES.mkdir(exist_ok=True)
CACHE = RES / "scenarios_cache.json"
GAP, TLIM = 0.01, 400          # 1% optimality gap, 400 s per solve

# name -> (group, model parameters)
SCENARIOS = {
    "Base case":                  ("base",      {}),
    # ---- demand
    "Demand -20%":                ("demand",    dict(demand_mult=0.8)),
    "Demand +10%":                ("demand",    dict(demand_mult=1.1)),
    "Demand +20%":                ("demand",    dict(demand_mult=1.2)),
    "Demand +30%":                ("demand",    dict(demand_mult=1.3)),
    "Demand +10%, max 12 sites":  ("demand_relaxed", dict(demand_mult=1.1, max_open=12)),
    "Demand +20%, max 12 sites":  ("demand_relaxed", dict(demand_mult=1.2, max_open=12)),
    "Demand +30%, max 12 sites":  ("demand_relaxed", dict(demand_mult=1.3, max_open=12)),
    # ---- transport (fuel) cost
    "Transport cost +30%":        ("transport", dict(transport_mult=1.3)),
    "Transport cost +60%":        ("transport", dict(transport_mult=1.6)),
    # ---- fixed (rent) cost
    "Fixed cost x0.25":           ("fixed",     dict(fixed_mult=0.25)),
    "Fixed cost x0.5":            ("fixed",     dict(fixed_mult=0.5)),
    "Fixed cost x0.75":           ("fixed",     dict(fixed_mult=0.75)),
    "Fixed cost x1.5":            ("fixed",     dict(fixed_mult=1.5)),
    "Fixed cost x2":              ("fixed",     dict(fixed_mult=2.0)),
    # ---- disruptions: full loss, partial loss, mitigation
    "Disruption: JAFZA closed":   ("disruption", dict(closed=["JAFZA Jebel Ali"])),
    "Disruption: Dubai South closed": ("disruption", dict(closed=["Dubai South"])),
    "Disruption: KIZAD closed":   ("disruption", dict(closed=["KIZAD Abu Dhabi"])),
    "Disruption: JAFZA + Dubai South closed": ("disruption", dict(closed=["JAFZA Jebel Ali", "Dubai South"])),
    "Partial outage: JAFZA -50% capacity":       ("partial", dict(cap_factor={"JAFZA Jebel Ali": 0.5})),
    "Partial outage: Dubai South -50% capacity": ("partial", dict(cap_factor={"Dubai South": 0.5})),
    "Partial outage: KIZAD -50% capacity":       ("partial", dict(cap_factor={"KIZAD Abu Dhabi": 0.5})),
    "Mitigation: JAFZA closed + Dubai Inv. Park gets cold storage":
        ("mitigation", dict(closed=["JAFZA Jebel Ali"], make_cold=["Dubai Investment Pk"])),
    "Mitigation: Dubai South closed + Dubai Inv. Park gets cold storage":
        ("mitigation", dict(closed=["Dubai South"], make_cold=["Dubai Investment Pk"])),
    # ---- service level
    "Service limit 150 km (base)": ("service_base", {}),
    "Service limit 130 km":       ("service",   dict(d_max=130)),
    "Service limit 100 km":       ("service",   dict(d_max=100)),
    "Service limit 125 km":       ("service",   dict(d_max=125)),
    # ---- growth plans: what must change to absorb demand growth?
    "Growth: demand +20%, Dubai Inv. Park cold, max 8 sites":
        ("growth", dict(demand_mult=1.2, make_cold=["Dubai Investment Pk"])),
    "Growth: demand +20%, Dubai Inv. Park cold, max 12 sites":
        ("growth", dict(demand_mult=1.2, make_cold=["Dubai Investment Pk"], max_open=12)),
    "Growth: demand +30%, Dubai Inv. Park + Ajman cold, max 12 sites":
        ("growth", dict(demand_mult=1.3, make_cold=["Dubai Investment Pk", "Ajman Industrial"], max_open=12)),
    # ---- network size
    "Max 6 warehouses":           ("network",   dict(max_open=6)),
    "Max 7 warehouses":           ("network",   dict(max_open=7)),
    # ---- combined stress
    "Combined: demand +10%, transport +30%": ("combined", dict(demand_mult=1.1, transport_mult=1.3)),
    "Combined: demand +20%, transport +30%, max 12 sites":
        ("combined", dict(demand_mult=1.2, transport_mult=1.3, max_open=12)),
}
SCENARIOS.pop("Service limit 150 km (base)")      # identical to base case; listed only for clarity
QUICK = ["Base case", "Demand +10%", "Transport cost +30%", "Fixed cost x1.5",
         "Partial outage: JAFZA -50% capacity", "Service limit 130 km"]
HEURISTIC_ON = ["Demand +10%", "Growth: demand +20%, Dubai Inv. Park cold, max 12 sites", "Transport cost +30%", "Partial outage: JAFZA -50% capacity",
                "Service limit 130 km", "Fixed cost x0.25"]

MODEL_KEYS = ("demand_mult", "transport_mult", "fixed_mult", "d_max", "max_open", "min_open", "closed")


def scenario_data(data, params):
    """Apply data-level changes (partial outages, converting a site to cold storage)."""
    wh = data["warehouses"].copy()
    for w, f in params.get("cap_factor", {}).items():
        wh.loc[w, "capacity"] = round(wh.loc[w, "capacity"] * f)
        wh.loc[w, "cold_capacity"] = round(wh.loc[w, "cold_capacity"] * f)
    for w in params.get("make_cold", []):
        wh.loc[w, "cold"] = True
        wh.loc[w, "cold_capacity"] = round(0.30 * wh.loc[w, "capacity"])
        wh.loc[w, "fixed_cost"] = round(wh.loc[w, "fixed_cost"] * 1.15)
    d = dict(data); d["warehouses"] = wh
    return d


def model_params(params):
    return {k: v for k, v in params.items() if k in MODEL_KEYS}


def no_site_in_range(data, d_max, closed):
    """True if some store has no open-able cold-capable site within d_max -> trivially infeasible."""
    wh = data["warehouses"]
    ok_sites = [w for w in wh.index if wh.loc[w, "cold"] and w not in closed]
    return not (data["d_wr"].loc[ok_sites] <= d_max).any(axis=0).all()


def run_scenario(data0, name, params0, base_open):
    data = scenario_data(data0, params0)
    params = model_params(params0)
    d_max = params.get("d_max", data["params"]["d_max"])
    out = dict(scenario=name, status="Infeasible", total=np.nan, open=[], costs={}, seconds=0.0,
               unchanged_total=np.nan)
    if no_site_in_range(data, d_max, params.get("closed", ())):
        out["status"] = "Infeasible (store out of range)"
        return out

    # (1) re-optimised network
    prob = build_model(data, single_sourcing=True, **params)
    t0 = time.time()
    r = solve(prob, time_limit=TLIM, gap=GAP)
    out["seconds"] = round(time.time() - t0, 1)
    if r["status"] == "Optimal":
        plan = extract_plan(prob)
        if verify_plan(data, plan, d_max=d_max, demand_mult=params.get("demand_mult", 1.0), verbose=False):
            out.update(status="Optimal" if out["seconds"] < TLIM - 2 else "Optimal (time limit hit)",
                       total=r["total"], open=r["open"], costs=r["costs"])
        else:
            out["status"] = "Failed verification"

    # (2) unchanged base network (only if none of its sites was disrupted)
    mk = {k: v for k, v in params.items() if k in ("demand_mult", "transport_mult", "fixed_mult", "d_max")}
    if base_open and not set(base_open) & set(params.get("closed", ())):
        v = cost_of_open_set(data, base_open, time_limit=TLIM, gap=GAP, **mk)
        out["unchanged_total"] = v if np.isfinite(v) else np.nan
        out["unchanged_feasible"] = bool(np.isfinite(v))
    else:
        out["unchanged_feasible"] = False      # a base site is disrupted -> base network impossible
    return out


def run_heuristic(data0, params0):
    data = scenario_data(data0, params0)
    params = model_params(params0)
    mk = {k: v for k, v in params.items() if k in ("demand_mult", "transport_mult", "fixed_mult", "d_max")}
    closed = set(params.get("closed", ()))
    start = [w for w in data["warehouses"].index if w not in closed]
    t0 = time.time()
    s = greedy_drop(data, max_open=params.get("max_open", 8), verbose=False, start=start, **mk)
    v = cost_of_open_set(data, s, time_limit=TLIM, gap=GAP, **mk)
    return dict(heur_total=v if np.isfinite(v) else np.nan, heur_open=s, heur_seconds=round(time.time() - t0, 1))


def main(quick=False):
    data = generate_data()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    names = [n for n in SCENARIOS if (not quick or n in QUICK)]
    base_open = None
    for i, name in enumerate(names, 1):
        group, params = SCENARIOS[name]
        if name not in cache:
            print(f"[{i}/{len(names)}] {name} ...", flush=True)
            if name == "Base case":
                opt = optimal(data)                      # cached exact optimum from baselines.py
                res = dict(scenario=name, status="Optimal", total=opt["total"], open=opt["open"],
                           costs=opt["costs"], seconds=opt["seconds"], unchanged_total=opt["total"],
                           unchanged_feasible=True)
            else:
                res = run_scenario(data, name, params, cache["Base case"]["open"])
            if name in HEURISTIC_ON and res["status"].startswith("Optimal"):
                print("      running greedy-drop heuristic ...", flush=True)
                res.update(run_heuristic(data, params))
            res["group"] = group
            cache[name] = res
            CACHE.write_text(json.dumps(cache, indent=1, default=float))
            tot = res["total"]
            print(f"      -> {res['status']} | cost {tot:,.0f} | {len(res['open'])} sites | {res['seconds']} s"
                  if np.isfinite(tot) else f"      -> {res['status']}", flush=True)
        if name == "Base case":
            base_open = cache[name]["open"]
    report(data, cache, names)


# ------------------------------------------------------------------- reporting
def report(data, cache, names):
    base = cache["Base case"]
    rows = []
    for n in names:
        c = cache[n]
        row = dict(scenario=n, group=c["group"], status=c["status"], total=c["total"],
                   change_pct=(c["total"] / base["total"] - 1) * 100 if np.isfinite(c["total"]) else np.nan,
                   n_open=len(c["open"]),
                   opened=", ".join(sorted(set(c["open"]) - set(base["open"]))),
                   closed=", ".join(sorted(set(base["open"]) - set(c["open"]))),
                   fixed=c["costs"].get("fixed", np.nan), inbound=c["costs"].get("inbound", np.nan),
                   outbound=c["costs"].get("outbound", np.nan), handling=c["costs"].get("handling", np.nan),
                   unchanged_total=c.get("unchanged_total", np.nan),
                   unchanged_feasible=c.get("unchanged_feasible", np.nan),
                   heuristic_total=c.get("heur_total", np.nan), solve_s=c["seconds"])
        row["value_of_adapting_pct"] = ((row["unchanged_total"] / row["total"] - 1) * 100
                                        if np.isfinite(row["unchanged_total"]) and np.isfinite(row["total"]) else np.nan)
        row["heuristic_excess_pct"] = ((row["heuristic_total"] / row["total"] - 1) * 100
                                       if np.isfinite(row["heuristic_total"]) and np.isfinite(row["total"]) else np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.round(2).to_csv(RES / "scenario_results.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    show = df[["scenario", "status", "total", "change_pct", "n_open", "unchanged_total",
               "value_of_adapting_pct", "heuristic_excess_pct", "solve_s"]].copy()
    print("\n" + "=" * 110 + "\nSCENARIO RESULTS (monthly cost, AED)\n" + "=" * 110)
    print(show.round(1).to_string(index=False))
    print("\nChanges in the open set vs base case:")
    for _, r in df.iterrows():
        if r.scenario != "Base case" and np.isfinite(r.total):
            print(f"  {r.scenario:42s} +[{r.opened or '-'}]  -[{r.closed or '-'}]")
    plots(data, cache, df, names)
    print("\nSaved results/scenario_results.csv and charts (scenario_*.png)")


def plots(data, cache, df, names):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = df[np.isfinite(df.total) & (df.scenario != "Base case")].copy()

    # 1. cost change: re-optimised vs unchanged network
    if len(ok):
        fig, ax = plt.subplots(figsize=(10, 0.45 * len(ok) + 2))
        y = np.arange(len(ok))
        ch_un = (ok.unchanged_total / cache["Base case"]["total"] - 1) * 100
        ax.barh(y + .2, ch_un.fillna(0), .38, color="#C44E52", alpha=.8, label="Keep base network (only re-route)")
        ax.barh(y - .2, ok.change_pct, .38, color="#4C72B0", label="Re-optimise network")
        for i, u in enumerate(ok.unchanged_total):
            if not np.isfinite(u):
                ax.text(0.5, i + .2, "base network not feasible here", va="center", fontsize=7.5, color="#C44E52")
        ax.set_yticks(y); ax.set_yticklabels(ok.scenario, fontsize=9); ax.invert_yaxis()
        ax.axvline(0, color="k", lw=.8); ax.set_xlabel("Change in monthly cost vs base case (%)")
        ax.set_title("Impact of each scenario on total cost"); ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", alpha=.3)
        fig.tight_layout(); fig.savefig(RES / "scenario_cost_impact.png", dpi=160); plt.close(fig)

    # 2. sweeps (demand, fixed cost, transport)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (g, key, xl, base_x) in zip(axes, [("demand", "demand_mult", "Demand multiplier", 1.0),
                                               ("fixed", "fixed_mult", "Fixed-cost multiplier", 1.0),
                                               ("transport", "transport_mult", "Transport-cost multiplier", 1.0)]):
        pts = [(1.0, cache["Base case"]["total"], len(cache["Base case"]["open"]))]
        for n in names:
            c = cache[n]
            if c["group"] == g and np.isfinite(c["total"]):
                pts.append((SCENARIOS[n][1][key], c["total"], len(c["open"])))
        pts.sort()
        xs, ys, ns = zip(*pts)
        ax.plot(xs, [v / 1000 for v in ys], "o-", color="#4C72B0", label="max 8 sites")
        if g == "demand":
            rel = [(1.0, cache["Base case"]["total"])] + [
                (SCENARIOS[n][1]["demand_mult"], cache[n]["total"]) for n in names
                if cache[n]["group"] == "demand_relaxed" and np.isfinite(cache[n]["total"])]
            rel.sort()
            ax.plot([p[0] for p in rel], [p[1] / 1000 for p in rel], "^--", color="#55A868", label="max 12 sites")
            ax.legend(fontsize=8, loc="upper left")
        ax.set_xlabel(xl); ax.set_ylabel("Monthly cost (AED thousand)"); ax.grid(alpha=.3)
        ax2 = ax.twinx(); ax2.step(xs, ns, "s--", where="mid", color="#C44E52", alpha=.8)
        ax2.set_ylabel("Open warehouses", color="#C44E52"); ax2.set_ylim(0, 12)
    fig.suptitle("Sensitivity sweeps: cost (blue) and number of open sites (red)")
    fig.tight_layout(); fig.savefig(RES / "scenario_sweeps.png", dpi=160); plt.close(fig)

    # 3. which sites are open in each scenario
    solved = [n for n in names if np.isfinite(cache[n]["total"])]
    sites = list(data["warehouses"].index)
    M = np.array([[1 if s in cache[n]["open"] else 0 for n in solved] for s in sites])
    fig, ax = plt.subplots(figsize=(0.55 * len(solved) + 4, 5.5))
    ax.imshow(M, cmap="Blues", aspect="auto", vmin=0, vmax=1.3)
    ax.set_yticks(range(len(sites))); ax.set_yticklabels(sites, fontsize=8)
    ax.set_xticks(range(len(solved))); ax.set_xticklabels(solved, rotation=60, ha="right", fontsize=7)
    for i in range(len(sites)):
        for j in range(len(solved)):
            if M[i, j]:
                ax.text(j, i, "●", ha="center", va="center", color="white", fontsize=8)
    ax.set_title("Open sites by scenario (● = open)")
    fig.tight_layout(); fig.savefig(RES / "scenario_open_sites.png", dpi=160); plt.close(fig)

    # 4. heuristic vs optimal
    h = df[np.isfinite(df.heuristic_total)]
    if len(h):
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(h)); w = .38
        ax.bar(x - w / 2, h.total / 1000, w, label="Optimal MILP (1% gap)", color="#4C72B0")
        ax.bar(x + w / 2, h.heuristic_total / 1000, w, label="Greedy-drop heuristic", color="#CCB974")
        for i, (a, b) in enumerate(zip(h.total, h.heuristic_total)):
            ax.text(i + w / 2, b / 1000 + 3, f"+{(b / a - 1) * 100:.1f}%", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(h.scenario, rotation=15, ha="right", fontsize=8)
        ax.set_ylabel("Monthly cost (AED thousand)"); ax.legend(); ax.grid(axis="y", alpha=.3)
        ax.set_title("Does the simple heuristic keep up when conditions change?")
        fig.tight_layout(); fig.savefig(RES / "scenario_heuristic.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)