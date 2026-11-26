"""Step 6 - CO2 -> CO derivation and decarbonisation potential (carbon capture and utilisation, CCU).

IDEA (plain words): the model predicts how much CO2 a facility emits. Part of that CO2 could be captured
and converted to CO (e.g. reverse water-gas shift: CO2 + H2 -> CO + H2O), and CO can be used as a fuel or
feedstock (syngas) in later energy/chemical processes.  We estimate (a) how much CO that gives, (b) how much
CO2 is avoided, (c) what that is as a % of emissions.

EVERY PARAMETER BELOW IS AN ASSUMPTION for the synthetic reconstruction, not a fact about your project.
"""
import json
import numpy as np, pandas as pd
from config import *

M_CO, M_CO2 = 28.01, 44.01
CO_PER_CO2 = M_CO / M_CO2            # 0.636 t CO per t CO2 at 100% conversion (1 mol CO per mol CO2)
CO_LHV_GJ_PER_T = 10.1               # lower heating value of CO, GJ per tonne
# share of a sector's CO2 that sits in concentrated streams where capture is realistic (ASSUMPTION)
CAPTURE_ELIGIBLE = {"cement": 0.60, "steel": 0.50, "chemicals": 0.70, "paper": 0.30, "textiles": 0.10}
CAPTURE_RATE = 0.90                  # fraction of eligible CO2 the capture unit catches (ASSUMPTION)


def ccu(df, conv_eff=0.70, penalty=0.25):
    """df has columns sector, pred_co2.  penalty = share of the CO2 saving cancelled by the
    emissions of making the H2 / electricity the conversion needs (grid dependent)."""
    d = df.copy()
    d["captured_t"] = d.pred_co2 * d.sector.map(CAPTURE_ELIGIBLE) * CAPTURE_RATE
    d["converted_t"] = d.captured_t * conv_eff                # CO2 turned into CO (after recycle)
    d["co_t"] = d.converted_t * CO_PER_CO2
    d["co_energy_gj"] = d.co_t * CO_LHV_GJ_PER_T
    d["net_avoided_t"] = d.converted_t * (1 - penalty)
    return d


def main():
    fac = pd.read_csv(DATA / "facilities.csv")
    pr = pd.read_csv(OUT / "test_predictions.csv")
    g = pr.groupby("facility_id").pred.sum().rename("pred_co2").reset_index().merge(fac[["facility_id", "sector"]])
    hot_ids = pd.read_csv(OUT / "hotspot_facilities.csv").facility_id.tolist()
    hot = g[g.facility_id.isin(hot_ids)]
    total_all, total_hot = g.pred_co2.sum(), hot.pred_co2.sum()

    rows = []
    for scope, d, tot in [("hotspots", hot, total_hot), ("all facilities", g, total_all)]:
        for conv in [0.5, 0.7, 0.9]:
            for pen, lbl in [(0.25, "today's grid"), (0.10, "cleaner grid")]:
                r = ccu(d, conv, pen)
                rows.append(dict(scope=scope, conversion_eff=conv, grid=lbl,
                                 co_produced_kt=round(r.co_t.sum() / 1e3, 1),
                                 co_energy_TJ=round(r.co_energy_gj.sum() / 1e3, 1),
                                 net_co2_avoided_pct=round(100 * r.net_avoided_t.sum() / tot, 2)))
    sens = pd.DataFrame(rows); sens.to_csv(OUT / "ccu_sensitivity.csv", index=False)

    base = ccu(hot)                                   # base case: hotspots, 70% conversion, today's grid
    base_pct = 100 * base.net_avoided_t.sum() / total_hot
    # contrast: same NUMBER of facilities chosen at random (average of 200 draws)
    rng = np.random.default_rng(0)
    rand = [100 * ccu(g.sample(len(hot), random_state=int(s))).net_avoided_t.sum() /
            g.sample(len(hot), random_state=int(s)).pred_co2.sum() for s in rng.integers(0, 10**6, 200)]
    lever_pct = 14.21                                  # from recommend.py (operational levers on hotspots)
    combined = lever_pct + (1 - lever_pct / 100) * base_pct
    res = {"co_per_co2_stoichiometry": round(CO_PER_CO2, 4), "hotspot_facilities": len(hot),
           "base_case": {"conversion_eff": 0.70, "penalty": 0.25, "co_produced_kt": round(base.co_t.sum() / 1e3, 1),
                         "co_energy_TJ": round(base.co_energy_gj.sum() / 1e3, 1),
                         "net_co2_avoided_pct_of_hotspot_co2": round(base_pct, 2)},
           "random_same_count_facilities_pct": round(float(np.mean(rand)), 2),
           "operational_levers_pct (recommend.py)": lever_pct,
           "levers_plus_ccu_combined_pct (approx, multiplicative)": round(combined, 2),
           "sensitivity_range_pct": [float(sens.net_co2_avoided_pct.min()), float(sens.net_co2_avoided_pct.max())]}
    (OUT / "ccu_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2)); print(sens.to_string(index=False))


if __name__ == "__main__":
    main()
