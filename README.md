
# UAE Retail Distribution Network Design (MILP)

**MATH F212 Optimization, BITS Pilani Dubai Campus**

A mixed-integer linear program that decides **which warehouses to open** and **how to route three product families** (ambient, chilled, bulky) from 3 suppliers through up to 8 of 12 candidate warehouses to 40 stores across the UAE, at minimum monthly cost. Stores are single-sourced, chilled goods need cold-capable sites, and every store must be within a service-distance limit.

> **Data disclaimer:** all distances, demands, rents and costs are *assumed / estimated* (realistic orders of magnitude, fixed random seed), not real company data. Distances are straight-line x 1.3.

## Headline results

| | |
|---|---|
| Model size | 1,420 variables (337 binary), 1,531 constraints; 2^12 = 4,096 site combinations |
| Optimal design | **7 sites**: JAFZA, Dubai South, Ras Al Khor, Sharjah, KIZAD, Mussafah, Al Ain |
| Optimal cost | **AED 416,484 / month** (AED 12.56 per unit delivered), proven optimal |
| vs. nearest-warehouse rule, unused sites closed | **-6.3%** (AED 444,391) |
| vs. opening all 12 sites | **-15.9%** (AED 495,271) |
| LP-relaxation gap | 3.4% (why branch-and-bound is needed) |
| Fixed cost share | 51% of total, so network design matters more than routing |

**Main insights**
1. **Robust to prices, fragile to capacity.** Fuel +60% or rent x0.5 to x2 leave the same 7 sites open, but +10% demand already needs an 8th site, and the base network cannot absorb it.
2. **Cold-chain capacity is the real bottleneck.** Every store needs chilled goods, so only cold-capable sites can serve anyone; they hold just 18% slack. Losing JAFZA, Dubai South or KIZAD, or +20% demand, is *infeasible* even with all 12 sites allowed. Converting a cheap site (Dubai Investment Park) to cold storage restores feasibility.
3. **Shadow prices guide investment.** Extra space is worth building only at **Sharjah** (about AED 5.5 value vs 4.0 rent per unit); an exact MILP re-solve confirms +1,000 units nets about +AED 2,100/month. Non-cold sites add only their fixed cost if opened.
4. A well-built greedy heuristic landed within about 1% of the optimum in every scenario tested; the MILP's added value is the optimality proof and detecting infeasibility with its cause.
5. **Single sourcing has a price:** allowing stores to split deliveries across warehouses would cost AED 374,750 (11% less than 416,484), because the design can then use capacity more flexibly. For the fixed 7-site network alone the gap is only 0.8%.

## Repository structure

| File | Step | Purpose |
|---|---|---|
| `data_generation.py` | 1 | Scenario, data, validation checks, network map |
| `model.py` | 2 | MILP formulation (PuLP), scenario knobs, plan extraction, independent feasibility verifier |
| `validate_tiny.py` | 3 | Checks the model against brute force (scipy) on a 4-warehouse instance |
| `baselines.py` | 4 | Nearest-warehouse baselines, greedy-drop heuristic, exact optimum (cached) |
| `results_analysis.py` | 5-6 | Methodology numbers, optimal plan, KPIs, map and charts |
| `scenario_analysis.py` | 7 | 34 what-if scenarios (demand, fuel, rent, disruptions, service level, growth plans) |
| `shadow_prices.py` | 8 | Duals, expansion decision rule, cost-to-serve, closed-site values |
| `run_all.py` | all | Runs the pipeline end to end |
| `UAE_Network_Optimization.ipynb` | all | Executed notebook with formulation, results and charts |
| `data/`, `results/` | | Generated inputs and all outputs (CSVs, PNGs) |

## How to run

```bash
pip install -r requirements.txt        # PuLP must be < 4 (PuLP 4.x changed its API)
python run_all.py --quick              # ~15-20 min; drop --quick for all scenarios
# or step by step:
python data_generation.py && python validate_tiny.py && python baselines.py
python results_analysis.py && python scenario_analysis.py && python shadow_prices.py
```
The exact base-case solve takes about 1.5 to 5 minutes depending on the machine; results are cached in `results/`, and `scenario_analysis.py` is resumable.

## Mapping to the course requirements

| Required item | Where |
|---|---|
| 1 Problem statement, 2 decision variables, 3 objective, 4 constraints, 5 formulation | Notebook Step 2; `model.py` |
| 6 Methodology and tool | Notebook Step 5 (MILP, CBC branch-and-cut, LP relaxation) |
| 7 Implementation | `model.py` + scripts |
| 8 Optimal solution, 9 interpretation | `results_analysis.py`, `results/key_findings.md` |
| 10 What-if / sensitivity | `scenario_analysis.py`, `shadow_prices.py` |
| 11 Limitations | Notebook Step 9 |
| 12 Comparison with non-optimal solutions | `baselines.py` (A, B, C) |

## Validation approach
* **Tiny-instance brute force**: PuLP's optimum matches an independent enumeration to the cent (multi- and single-sourcing).
* **`verify_plan()`** independently re-checks every solution (demand, capacities, distance, single sourcing, flow conservation, supply) instead of trusting solver status. It caught a real bug during development, where a heuristic reported an "infeasible" set as cheaper than the optimum.
* **Dual check**: shadow prices match direct perturbation (+50 units, re-solve) with 0.0% error.

## Limitations
Assumed data and approximate road distances; deterministic single-period demand (no uncertainty, inventory or seasonality); linear costs; network design only (no vehicle routing); scenarios solved to a 1% gap (differences below about 1% are not meaningful); shadow prices are local; expansion capex and 3PL overflow are not modelled.

## Possible extensions
Stochastic demand scenarios, 3PL overflow capacity, per-product sourcing, multi-period inventory, real road-distance matrices.