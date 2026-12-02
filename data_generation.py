"""
STEP 1: Scenario + data generation
UAE retail distribution network design (multi-product, two-echelon, capacitated)

All numbers are ASSUMED / ESTIMATED (realistic order of magnitude, not company data).
State this clearly in your report. A fixed random seed makes results reproducible.

Run:  python data_generation.py
Out:  data/*.csv  and  network_map.png
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROAD_FACTOR = 1.3          # road distance ~ 1.3 x straight-line distance
D_MAX_DEFAULT = 150        # service-level: max warehouse->store road distance (km)
INBOUND_DISCOUNT = 0.6     # inbound is full-truckload, so cheaper per unit-km

# --------------------------------------------------------------------------
# Products: volume (space units per unit), transport cost (AED per unit-km)
# --------------------------------------------------------------------------
PRODUCTS = pd.DataFrame({
    "product": ["Ambient", "Chilled", "Bulky"],
    "volume": [1.0, 1.5, 3.0],            # space a unit takes in a warehouse
    "cost_per_unit_km": [0.05, 0.09, 0.12],  # chilled = reefer truck, bulky = low load factor
    "base_demand": [600, 250, 80],        # monthly units for an average store
}).set_index("product")

# --------------------------------------------------------------------------
# Suppliers / entry points  (name, lat, lon)
# --------------------------------------------------------------------------
SUPPLIERS = pd.DataFrame([
    ("Jebel Ali Port",        25.0118, 55.0610),
    ("Khalifa Port",          24.8100, 54.6400),
    ("Sharjah Local Factory", 25.3000, 55.4300),
], columns=["supplier", "lat", "lon"]).set_index("supplier")

# share of TOTAL product demand each supplier can provide (sums to 1.5 -> slack)
SUPPLY_SHARE = pd.DataFrame(
    {"Ambient": [0.70, 0.50, 0.30],
     "Chilled": [0.70, 0.50, 0.40],
     "Bulky":   [0.70, 0.50, 0.30]},
    index=SUPPLIERS.index,
)

# --------------------------------------------------------------------------
# Candidate warehouses
# name, lat, lon, capacity (space units/month), rent AED per space unit/month,
# handling AED/unit, cold-storage capable?
# --------------------------------------------------------------------------
_WH = [
    ("JAFZA Jebel Ali",    25.0050, 55.0900, 14000, 4.5, 1.8, True),
    ("Dubai South",        24.9000, 55.1600, 16000, 4.0, 1.7, True),
    ("Dubai Investment Pk", 24.9700, 55.1700, 9000, 4.2, 1.9, False),
    ("Al Quoz Dubai",      25.1400, 55.2300,  7000, 6.0, 2.6, True),
    ("Ras Al Khor Dubai",  25.1800, 55.3400,  8000, 5.5, 2.5, True),
    ("Sharjah Industrial", 25.3000, 55.4100, 10000, 3.5, 2.0, True),
    ("Ajman Industrial",   25.4000, 55.4700,  6000, 3.0, 2.0, False),
    ("KIZAD Abu Dhabi",    24.8000, 54.6800, 15000, 3.3, 1.8, True),
    ("Mussafah Abu Dhabi", 24.3500, 54.4900,  8000, 3.8, 2.2, True),
    ("Al Ain Industrial",  24.2200, 55.7500,  7000, 2.8, 2.3, True),
    ("RAK RAKEZ",          25.7000, 55.8000,  6000, 2.5, 2.4, False),
    ("Fujairah Free Zone", 25.1200, 56.3400,  5000, 2.8, 2.4, False),
]
WAREHOUSES = pd.DataFrame(_WH, columns=[
    "warehouse", "lat", "lon", "capacity", "rent", "handling", "cold"]).set_index("warehouse")
CAP_SCALE = 0.6           # shrink capacities so that capacity becomes a real constraint
WAREHOUSES["capacity"] = (WAREHOUSES["capacity"] * CAP_SCALE).round()
COLD_FRACTION = 0.30      # share of capacity usable for chilled goods (units)
COLD_PREMIUM = 1.15       # cold-capable sites cost 15% more
WAREHOUSES["cold_capacity"] = np.where(WAREHOUSES["cold"], WAREHOUSES["capacity"] * COLD_FRACTION, 0).round()
WAREHOUSES["fixed_cost"] = (WAREHOUSES["capacity"] * WAREHOUSES["rent"]
                            * np.where(WAREHOUSES["cold"], COLD_PREMIUM, 1.0)).round(0)  # AED/month

# --------------------------------------------------------------------------
# Store clusters: city, lat, lon, #stores, spread (deg), demand scale
# --------------------------------------------------------------------------
CITIES = [
    ("Dubai",     25.20, 55.27, 14, 0.07, 1.10),
    ("Abu Dhabi", 24.45, 54.38,  8, 0.06, 1.05),
    ("Sharjah",   25.35, 55.40,  6, 0.04, 1.00),
    ("Ajman",     25.41, 55.44,  2, 0.02, 0.90),
    ("Al Ain",    24.21, 55.76,  4, 0.04, 0.90),
    ("RAK",       25.79, 55.95,  3, 0.04, 0.85),
    ("Fujairah",  25.12, 56.33,  2, 0.03, 0.80),
    ("UAQ",       25.56, 55.55,  1, 0.01, 0.75),
]


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def road_distance_matrix(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Approximate road distance (km). Replace with a Google Maps matrix if you want real data."""
    M = np.array([[haversine_km(ra.lat, ra.lon, rb.lat, rb.lon) * ROAD_FACTOR
                   for rb in b.itertuples()] for ra in a.itertuples()])
    return pd.DataFrame(M.round(1), index=a.index, columns=b.index)


def generate_data(seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)

    # ---- stores ----
    rows = []
    for city, lat, lon, n, spread, scale in CITIES:
        for i in range(n):
            size = rng.choice([0.6, 1.0, 1.6], p=[0.4, 0.4, 0.2])  # convenience / supermarket / hypermarket
            rows.append((f"{city}-{i + 1:02d}", city,
                         lat + rng.normal(0, spread), lon + rng.normal(0, spread), size, scale))
    stores = pd.DataFrame(rows, columns=["store", "city", "lat", "lon", "size", "city_scale"]).set_index("store")

    # ---- demand (units/month) ----
    demand = pd.DataFrame(index=stores.index, columns=PRODUCTS.index, dtype=float)
    for p in PRODUCTS.index:
        noise = rng.uniform(0.85, 1.15, len(stores))
        demand[p] = (PRODUCTS.loc[p, "base_demand"] * stores["size"] * stores["city_scale"] * noise).round()

    # ---- supply (units/month) ----
    supply = (SUPPLY_SHARE * demand.sum()).round()

    # ---- distances ----
    d_sw = road_distance_matrix(SUPPLIERS, WAREHOUSES)   # supplier -> warehouse
    d_wr = road_distance_matrix(WAREHOUSES, stores)      # warehouse -> store

    return dict(products=PRODUCTS, suppliers=SUPPLIERS, warehouses=WAREHOUSES,
                stores=stores, demand=demand, supply=supply, d_sw=d_sw, d_wr=d_wr,
                params=dict(inbound_discount=INBOUND_DISCOUNT, d_max=D_MAX_DEFAULT))


def validate(data: dict) -> None:
    """Sanity checks: the instance must be feasible before we hand it to a solver."""
    dem, sup, wh = data["demand"], data["supply"], data["warehouses"]
    prod = data["products"]
    d_max = data["params"]["d_max"]

    # 1. supply >= demand for each product
    assert (sup.sum() >= dem.sum()).all(), "Total supply < total demand"
    # 2. total warehouse space >= total space needed
    need = (dem * prod["volume"]).sum().sum()
    assert wh["capacity"].sum() >= need, "Total warehouse capacity too small"
    # 3. every store has at least one eligible warehouse within d_max
    ok = (data["d_wr"] <= d_max).any(axis=0)
    assert ok.all(), f"Stores with no warehouse within {d_max} km: {list(ok[~ok].index)}"
    # 4. every store with chilled demand has a cold-capable warehouse within d_max
    cold_ok = (data["d_wr"].loc[wh["cold"]] <= d_max).any(axis=0)
    assert cold_ok.all(), "Some store has no cold-capable warehouse in range"
    # 5. cold capacity is enough overall
    assert wh["cold_capacity"].sum() >= dem["Chilled"].sum(), "Not enough cold capacity"

    print("Validation passed.")
    print(f"  Total space needed / total capacity : {need:,.0f} / {wh['capacity'].sum():,.0f} "
          f"({need / wh['capacity'].sum():.0%} utilisation if all sites open)")


def summary(data: dict) -> None:
    dem = data["demand"]
    n_s, n_w, n_r, n_p = (len(data[k]) for k in ("suppliers", "warehouses", "stores", "products"))
    elig = int((data["d_wr"] <= data["params"]["d_max"]).sum().sum())
    print(f"\nSuppliers {n_s} | Warehouses {n_w} | Stores {n_r} | Products {n_p}")
    print("Monthly demand (units):", dem.sum().astype(int).to_dict())
    print(f"Eligible warehouse-store pairs (<= {data['params']['d_max']} km): {elig} of {n_w * n_r}")
    n_x = elig * n_p
    n_f = n_s * n_w * n_p
    print(f"Decision variables: {n_x} outbound + {n_f} inbound continuous + {n_w} binary = {n_x + n_f + n_w}")
    print(f"Possible open/close combinations: 2^{n_w} = {2 ** n_w:,}")


def save_csvs(data: dict, folder="data") -> None:
    Path(folder).mkdir(exist_ok=True)
    for k in ("products", "suppliers", "warehouses", "stores", "demand", "supply", "d_sw", "d_wr"):
        data[k].to_csv(f"{folder}/{k}.csv")
    print(f"CSV files saved in ./{folder}/")


def plot_network(data: dict, path="network_map.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s, w, r = data["suppliers"], data["warehouses"], data["stores"]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(r.lon, r.lat, s=20 + 30 * r["size"], c="tab:blue", alpha=.6, label="Stores (size ~ demand)")
    ax.scatter(w.lon, w.lat, marker="s", s=90, c="tab:orange", label="Candidate warehouses")
    ax.scatter(s.lon, s.lat, marker="^", s=130, c="tab:green", label="Suppliers / ports")
    for n, row in w.iterrows():
        ax.annotate(n, (row.lon, row.lat), fontsize=7, xytext=(4, 4), textcoords="offset points")
    for n, row in s.iterrows():
        ax.annotate(n, (row.lon, row.lat), fontsize=7, color="green", xytext=(4, -9), textcoords="offset points")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("UAE retail distribution network: candidate sites and demand points")
    ax.legend(loc="upper right"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150)
    print(f"Map saved: {path}")


if __name__ == "__main__":
    data = generate_data()
    validate(data)
    summary(data)
    save_csvs(data)
    plot_network(data)
    print("\nWarehouses:\n", data["warehouses"][["capacity", "cold_capacity", "fixed_cost", "handling"]])
    print("\nFirst 5 stores' demand:\n", data["demand"].head())