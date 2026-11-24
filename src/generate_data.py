"""Step 1 - create SYNTHETIC industrial records (clearly NOT real data).

The target is built from physics-like rules (energy x fuel mix x emission factor
+ process emissions) plus noise, so the pipeline has something real to learn.
"""
import numpy as np
import pandas as pd
from config import *


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    sectors = list(SECTORS)
    fac_rows, read_rows = [], []
    dates = pd.date_range(START_DATE, periods=N_DAYS, freq="D")
    doy = dates.dayofyear.values

    for fid in range(N_FACILITIES):
        sec = sectors[fid % len(sectors)]
        p = SECTORS[sec]
        cap = rng.uniform(*p["cap"])
        age = rng.uniform(2, 40)
        region = REGIONS[rng.integers(len(REGIONS))]
        hidden_eff = rng.normal(1.0, 0.08)           # unobserved facility quirk
        fac_rows.append((fid, sec, region, round(cap, 1), round(age, 1)))

        # slowly drifting fuel mix, renewable share
        coal0 = np.clip(p["coal"] + rng.normal(0, 0.1), 0.02, 0.9)
        oil0 = rng.uniform(0.02, 0.15)
        coal = np.clip(coal0 + np.cumsum(rng.normal(0, 0.003, N_DAYS)), 0.01, 0.95)
        oil = np.clip(oil0 + np.cumsum(rng.normal(0, 0.002, N_DAYS)), 0.0, 0.3)
        gas = np.clip(1 - coal - oil, 0.0, 1)
        tot = coal + gas + oil
        coal, gas, oil = coal / tot, gas / tot, oil / tot
        renew = np.clip(rng.uniform(0, 0.25) + np.cumsum(rng.normal(0.0005, 0.004, N_DAYS)), 0, 0.6)

        temp_true = 15 + 12 * np.sin(2 * np.pi * (doy - 80) / 365) + rng.normal(0, 3, N_DAYS)
        hum = np.clip(60 + rng.normal(0, 12, N_DAYS), 15, 100)
        util = np.clip(0.75 + 0.1 * np.sin(2 * np.pi * doy / 365) + rng.normal(0, 0.09, N_DAYS)
                       + rng.normal(0, 0.05), 0.3, 1.0)
        prod = cap * util
        idle = np.clip(0.25 * (1 - util) + rng.normal(0.03, 0.02, N_DAYS), 0, 0.5)

        energy_true = (prod * p["spec"] * (1 + 0.4 * idle) * (1 + 0.004 * age)
                       * (1 + 0.004 * np.abs(temp_true - 18)) * hidden_eff)
        fuel_ef = coal * EF["coal"] + gas * EF["gas"] + oil * EF["oil"]
        proc = prod * p["proc"] * (1 + 0.3 * np.maximum(0, 0.7 - util))
        co2 = (energy_true * (1 - renew) * fuel_ef + proc) * rng.normal(1.0, 0.06, N_DAYS)
        energy_rec = energy_true * rng.lognormal(0, 0.04, N_DAYS)   # sensor noise

        for i in range(N_DAYS):
            read_rows.append((fid, dates[i].strftime("%Y-%m-%d"), prod[i], energy_rec[i],
                              coal[i], gas[i], oil[i], renew[i], idle[i], util[i],
                              temp_true[i], hum[i], co2[i]))

    fac = pd.DataFrame(fac_rows, columns=["facility_id", "sector", "region", "capacity", "age_years"])
    cols = ["facility_id", "date", "production_units", "energy_gj", "coal_share", "gas_share",
            "oil_share", "renewable_share", "idle_ratio", "load_factor", "temperature_c",
            "humidity", TARGET]
    rd = pd.DataFrame(read_rows, columns=cols)
    # Inject ~2.5% missing values in sensor-type columns (realistic dirt)
    for c in ["idle_ratio", "load_factor", "temperature_c", "humidity"]:
        rd.loc[rng.random(len(rd)) < 0.025, c] = np.nan
    return fac, rd


if __name__ == "__main__":
    fac, rd = generate()
    fac.to_csv(DATA / "facilities.csv", index=False)
    rd.to_csv(DATA / "readings.csv", index=False)
    rd.head(200).to_csv(DATA / "sample_readings_head.csv", index=False)
    print(f"[SYNTHETIC DATA] facilities={len(fac)} readings={len(rd):,} "
          f"missing cells={int(rd.isna().sum().sum()):,}")
