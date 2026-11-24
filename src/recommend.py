"""Step 5 - hotspot detection + what-if recommendation engine.

Idea: for each hotspot facility, change ONE operational lever in the RAW readings,
rebuild all features with the same SQL, re-predict with the trained model, and
measure the drop in predicted CO2.  Levers & sizes are ASSUMPTIONS.
"""
import numpy as np, pandas as pd, xgboost as xgb
from config import *
from build_features import build_feature_table, feature_columns
from train import time_split

LEVERS = {
    "coal_to_gas_switch (40% of coal)": "coal",
    "cut_idle_time (-30%)": "idle",
    "efficiency_upgrade (-5% energy)": "eff",
    "renewables (+5 pp share)": "renew",
}


def apply_lever(rd, kind, fids):
    rd = rd.copy()
    m = rd.facility_id.isin(fids)
    if kind == "coal":
        moved = rd.loc[m, "coal_share"] * 0.40
        rd.loc[m, "coal_share"] -= moved; rd.loc[m, "gas_share"] += moved
    elif kind == "idle":
        rd.loc[m, "idle_ratio"] *= 0.70
    elif kind == "eff":
        rd.loc[m, "energy_gj"] *= 0.95
    elif kind == "renew":
        rd.loc[m, "renewable_share"] = np.minimum(rd.loc[m, "renewable_share"] + 0.05, 1.0)
    elif kind == "all":
        for k in ["coal", "idle", "eff", "renew"]:
            rd = apply_lever(rd, k, fids)
    return rd


def main():
    fac = pd.read_csv(DATA / "facilities.csv"); rd = pd.read_csv(DATA / "readings.csv")
    df = pd.read_csv(DATA / "features.csv"); cols = feature_columns(df)
    _, _, te = time_split(df)
    model = xgb.XGBRegressor(); model.load_model(OUT / "xgb_model.json")
    test_start = te.date.min()

    # 1) Hotspots = highest predicted emission INTENSITY (tCO2 per unit produced) in test period
    te = te.copy(); te["pred"] = model.predict(te[cols])
    g = te.groupby("facility_id").agg(pred_co2=("pred", "sum"), actual_co2=(TARGET, "sum"),
                                      prod=("production_units", "sum"), sector=("sector", "first"))
    g["pred_intensity"] = g.pred_co2 / g["prod"]
    # compare within sector so heavy sectors (steel) don't swallow every hotspot slot
    g["intensity_rank_in_sector"] = g.groupby("sector").pred_intensity.rank(pct=True)
    hot = g[g.intensity_rank_in_sector >= HOTSPOT_QUANTILE].copy()
    hot_ids = hot.index.tolist()
    hot["flag"] = "HOTSPOT"
    print(f"hotspot facilities: {len(hot_ids)} of {len(g)}  (top 10% within each sector)")

    # 2) What-if scenarios for hotspot facilities (test period only)
    def total_pred(readings):
        feats = build_feature_table(readings, fac)
        feats = feats[(feats.facility_id.isin(hot_ids)) & (feats.date >= test_start)]
        return model.predict(feats[cols]).sum()

    base = total_pred(rd)
    rows = []
    for name, kind in {**LEVERS, "ALL_LEVERS_COMBINED": "all"}.items():
        k = kind if name != "ALL_LEVERS_COMBINED" else "all"
        new = total_pred(apply_lever(rd, k, hot_ids))
        rows.append((name, base, new, 100 * (1 - new / base)))
    rep = pd.DataFrame(rows, columns=["scenario", "baseline_pred_tCO2", "scenario_pred_tCO2", "reduction_pct"])
    rep.round(2).to_csv(OUT / "decarbonization_scenarios.csv", index=False)

    # Portfolio-wide combined scenario for comparison
    all_ids = g.index.tolist()
    feats = build_feature_table(rd, fac); feats = feats[feats.date >= test_start]
    b_all = model.predict(feats[cols]).sum()
    f2 = build_feature_table(apply_lever(rd, "all", all_ids), fac); f2 = f2[f2.date >= test_start]
    pct_all = 100 * (1 - model.predict(f2[cols]).sum() / b_all)

    hot["rank_in_sector_pct"] = hot.intensity_rank_in_sector.round(3)
    hot.sort_values("pred_intensity", ascending=False).round(3).drop(columns="intensity_rank_in_sector") \
       .to_csv(OUT / "hotspot_facilities.csv")
    print(rep.round(2).to_string(index=False))
    print(f"portfolio-wide, all levers combined: {pct_all:.1f}% reduction (model-estimated)")
    (OUT / "recommend_summary.txt").write_text(
        rep.round(2).to_string(index=False) + f"\nportfolio_all_levers_pct={pct_all:.2f}\n")


if __name__ == "__main__":
    main()
