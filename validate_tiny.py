"""
STEP 3: Validate the formulation on a tiny instance.

Idea: build a network small enough to solve by exhaustive enumeration, solve it with
(a) our PuLP MILP and (b) an INDEPENDENT brute-force method (scipy linprog),
and check that the optimal costs match. If they do, the formulation is coded correctly,
and we can trust it on the full 12 x 40 instance.

Tiny instance: 2 suppliers, 4 warehouses, 6 stores, 2 products (Ambient, Chilled).

Brute force:
  multi-sourcing  -> for every subset of open warehouses, solve the shipping LP, add fixed costs
  single-sourcing -> additionally enumerate every store->warehouse assignment (4^6 max)

Run:  python validate_tiny.py
"""
import itertools
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from data_generation import road_distance_matrix
from model import build_model, solve


# ------------------------------------------------------------------ tiny data
def make_tiny():
    prod = pd.DataFrame({"product": ["Ambient", "Chilled"], "volume": [1.0, 1.5],
                         "cost_per_unit_km": [0.05, 0.09]}).set_index("product")
    sup = pd.DataFrame([("Jebel Ali Port", 25.01, 55.06), ("Khalifa Port", 24.81, 54.64)],
                       columns=["supplier", "lat", "lon"]).set_index("supplier")
    wh = pd.DataFrame([
        ("W1 Dubai South", 24.90, 55.16, 1400, 4.0, 1.7, True),
        ("W2 Sharjah",     25.30, 55.41, 1200, 3.5, 2.0, True),
        ("W3 Abu Dhabi",   24.35, 54.49, 1200, 3.8, 2.2, True),
        ("W4 Ajman",       25.40, 55.47, 800, 3.0, 2.0, False),
    ], columns=["warehouse", "lat", "lon", "capacity", "rent", "handling", "cold"]).set_index("warehouse")
    wh["cold_capacity"] = np.where(wh["cold"], wh["capacity"] * 0.3, 0)
    wh["fixed_cost"] = (wh["capacity"] * wh["rent"]).round()
    st = pd.DataFrame([
        ("Dubai-A", 25.20, 55.27), ("Dubai-B", 25.12, 55.20), ("Sharjah-A", 25.35, 55.40),
        ("Ajman-A", 25.41, 55.44), ("AbuDhabi-A", 24.45, 54.38), ("AbuDhabi-B", 24.40, 54.60),
    ], columns=["store", "lat", "lon"]).set_index("store")
    demand = pd.DataFrame({"Ambient": [300, 250, 200, 120, 280, 220],
                           "Chilled": [120, 100, 90, 60, 110, 90]}, index=st.index, dtype=float)
    supply = pd.DataFrame({"Ambient": [900, 700], "Chilled": [350, 300]}, index=sup.index, dtype=float)
    return dict(products=prod, suppliers=sup, warehouses=wh, stores=st, demand=demand, supply=supply,
                d_sw=road_distance_matrix(sup, wh), d_wr=road_distance_matrix(wh, st),
                params=dict(inbound_discount=0.6, d_max=150))


# ------------------------------------------------- independent brute-force code
def inbound_lp(data, load):
    """Cheapest supplier->warehouse shipping for given warehouse loads (linprog)."""
    S, W, P = list(data["suppliers"].index), list(data["warehouses"].index), list(data["products"].index)
    idx = {(s, w, p): i for i, (s, w, p) in enumerate(itertools.product(S, W, P))}
    c = np.zeros(len(idx))
    for (s, w, p), i in idx.items():
        c[i] = data["products"].loc[p, "cost_per_unit_km"] * data["params"]["inbound_discount"] * data["d_sw"].loc[s, w]
    A_eq, b_eq, A_ub, b_ub = [], [], [], []
    for w in W:
        for p in P:
            row = np.zeros(len(idx))
            for s in S:
                row[idx[s, w, p]] = 1
            A_eq.append(row); b_eq.append(load[w, p])
    for s in S:
        for p in P:
            row = np.zeros(len(idx))
            for w in W:
                row[idx[s, w, p]] = 1
            A_ub.append(row); b_ub.append(data["supply"].loc[s, p])
    res = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=(0, None), method="highs")
    return res.fun if res.status == 0 else np.inf


def multi_source_cost(data, open_set):
    """Best total VARIABLE cost for a fixed open set when stores may be split (full LP)."""
    S, R, P = list(data["suppliers"].index), list(data["stores"].index), list(data["products"].index)
    W = list(open_set)
    d_max = data["params"]["d_max"]
    wh, prod, dem = data["warehouses"], data["products"], data["demand"]
    xi = {k: i for i, k in enumerate((w, r, p) for w in W for r in R for p in P if data["d_wr"].loc[w, r] <= d_max)}
    fi = {k: i + len(xi) for i, k in enumerate(itertools.product(S, W, P))}
    n = len(xi) + len(fi)
    c = np.zeros(n)
    for (w, r, p), i in xi.items():
        c[i] = prod.loc[p, "cost_per_unit_km"] * data["d_wr"].loc[w, r] + wh.loc[w, "handling"]
    for (s, w, p), i in fi.items():
        c[i] = prod.loc[p, "cost_per_unit_km"] * data["params"]["inbound_discount"] * data["d_sw"].loc[s, w]
    Aeq, beq, Aub, bub = [], [], [], []
    for r in R:
        for p in P:
            row = np.zeros(n)
            for w in W:
                if (w, r, p) in xi: row[xi[w, r, p]] = 1
            Aeq.append(row); beq.append(dem.loc[r, p])
    for w in W:
        for p in P:
            row = np.zeros(n)
            for s in S: row[fi[s, w, p]] = 1
            for r in R:
                if (w, r, p) in xi: row[xi[w, r, p]] = -1
            Aeq.append(row); beq.append(0)
        row = np.zeros(n)                                       # space capacity
        for (ww, r, p), i in xi.items():
            if ww == w: row[i] = prod.loc[p, "volume"]
        Aub.append(row); bub.append(wh.loc[w, "capacity"])
        row = np.zeros(n)                                       # cold capacity
        for (ww, r, p), i in xi.items():
            if ww == w and p == "Chilled": row[i] = 1
        Aub.append(row); bub.append(wh.loc[w, "cold_capacity"])
    for s in S:
        for p in P:
            row = np.zeros(n)
            for w in W: row[fi[s, w, p]] = 1
            Aub.append(row); bub.append(data["supply"].loc[s, p])
    res = linprog(c, A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq, bounds=(0, None), method="highs")
    return res.fun if res.status == 0 else np.inf


def single_source_cost(data, open_set):
    """Best variable cost for a fixed open set when each store has ONE warehouse (enumerate assignments)."""
    R, P = list(data["stores"].index), list(data["products"].index)
    wh, prod, dem = data["warehouses"], data["products"], data["demand"]
    d_max = data["params"]["d_max"]
    options = [[w for w in open_set if data["d_wr"].loc[w, r] <= d_max] for r in R]
    best = np.inf
    for assign in itertools.product(*options):
        load = {(w, p): 0.0 for w in data["warehouses"].index for p in P}
        out = 0.0
        for r, w in zip(R, assign):
            for p in P:
                q = dem.loc[r, p]
                load[w, p] += q
                out += q * (prod.loc[p, "cost_per_unit_km"] * data["d_wr"].loc[w, r] + wh.loc[w, "handling"])
        if any(sum(prod.loc[p, "volume"] * load[w, p] for p in P) > wh.loc[w, "capacity"] + 1e-9 for w in open_set):
            continue
        if any(load[w, "Chilled"] > wh.loc[w, "cold_capacity"] + 1e-9 for w in open_set):
            continue
        best = min(best, out + inbound_lp(data, load))
    return best


def brute_force(data, single):
    W = list(data["warehouses"].index)
    best, best_set = np.inf, None
    for k in range(1, len(W) + 1):
        for subset in itertools.combinations(W, k):
            var = single_source_cost(data, subset) if single else multi_source_cost(data, subset)
            total = var + data["warehouses"].loc[list(subset), "fixed_cost"].sum()
            if total < best - 1e-6:
                best, best_set = total, subset
    return best, best_set


# ------------------------------------------------------------------------ main
if __name__ == "__main__":
    data = make_tiny()
    print("TINY INSTANCE: 2 suppliers, 4 warehouses, 6 stores, 2 products\n")
    all_ok = True
    for single in (False, True):
        label = "single-sourcing" if single else "multi-sourcing "
        res = solve(build_model(data, single_sourcing=single, min_open=1, max_open=4))
        bf_cost, bf_set = brute_force(data, single)
        ok = abs(res["total"] - bf_cost) < 1e-3 * max(1, bf_cost)
        all_ok &= ok
        print(f"[{label}] MILP (PuLP) : AED {res['total']:,.2f}  open = {sorted(res['open'])}")
        print(f"[{label}] Brute force : AED {bf_cost:,.2f}  open = {sorted(bf_set)}")
        print(f"[{label}] MATCH: {'YES' if ok else 'NO  <-- formulation bug!'}\n")
    print("VALIDATION PASSED: the model matches the independent solver." if all_ok
          else "VALIDATION FAILED: check the formulation.")