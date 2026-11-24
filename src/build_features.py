"""Step 2 - SQL feature engineering (SQLite window functions).

The SAME function is used for training and for what-if scenarios, so a feature
is defined in exactly one place (avoids train/serve skew).
"""
import sqlite3
import pandas as pd
from config import *

SECTOR_LIST = list(SECTORS)
METRICS = ["production_units", "energy_gj", "coal_share", "gas_share", "oil_share",
           "renewable_share", "idle_ratio", "load_factor", "temperature_c", "humidity",
           "specific_energy", "fossil_energy_gj"]
IMPUTE = ["idle_ratio", "load_factor", "temperature_c", "humidity"]


def make_sql():
    imp = ",\n    ".join(
        f"COALESCE(r.{c}, AVG(r.{c}) OVER w_prev, (SELECT AVG({c}) FROM readings)) AS {c}"
        for c in IMPUTE)
    feats = []
    for m in METRICS:
        feats += [
            f"{m}",
            f"LAG({m},1) OVER w AS {m}_lag1",
            f"LAG({m},7) OVER w AS {m}_lag7",
            f"AVG({m}) OVER w7 AS {m}_roll7_mean",
            f"SQRT(MAX(AVG({m}*{m}) OVER w7 - AVG({m}) OVER w7 * AVG({m}) OVER w7, 0)) AS {m}_roll7_std",
            f"AVG({m}) OVER w30 AS {m}_roll30_mean",
            f"SQRT(MAX(AVG({m}*{m}) OVER w30 - AVG({m}) OVER w30 * AVG({m}) OVER w30, 0)) AS {m}_roll30_std",
            f"{m} - AVG({m}) OVER w30 AS {m}_dev_roll30",
        ]
    onehots = [f"CASE WHEN sector='{s}' THEN 1 ELSE 0 END AS sector_{s}" for s in SECTOR_LIST]
    onehots += [f"CASE WHEN region='{g}' THEN 1 ELSE 0 END AS region_{g}" for g in REGIONS]
    cal = ["CAST(strftime('%m', date) AS INT) AS month",
           "CAST(strftime('%w', date) AS INT) AS dow",
           "SIN(2*3.14159265*CAST(strftime('%j', date) AS REAL)/365.0) AS doy_sin",
           "COS(2*3.14159265*CAST(strftime('%j', date) AS REAL)/365.0) AS doy_cos"]
    inter = ["production_units / capacity AS prod_per_capacity",
             "energy_gj / capacity AS energy_per_capacity",
             "coal_share * fossil_energy_gj AS coal_share_x_fossil",
             "gas_share * fossil_energy_gj AS gas_share_x_fossil",
             "oil_share * fossil_energy_gj AS oil_share_x_fossil",
             "fossil_energy_gj / NULLIF(production_units,0) AS fossil_per_unit",
             "idle_ratio * energy_gj AS idle_ratio_x_energy",
             "ABS(temperature_c - 18) * energy_gj AS temp_dev_x_energy",
             "AVG(energy_gj) OVER wexp AS energy_gj_expanding_mean",
             "MAX(production_units) OVER w30 AS production_units_roll30_max"]
    static = ["capacity", "age_years"]
    select_feats = ",\n  ".join(feats + onehots + cal + inter + static)
    return f"""
WITH clean AS (
  SELECT r.facility_id, r.date, f.sector, f.region, f.capacity, f.age_years,
    r.production_units, r.energy_gj, r.coal_share, r.gas_share, r.oil_share,
    r.renewable_share,
    {imp},
    r.{TARGET}
  FROM readings r JOIN facilities f ON f.facility_id = r.facility_id
  WINDOW w_prev AS (PARTITION BY r.facility_id ORDER BY r.date
                    ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING)
),
base AS (
  SELECT *,
    energy_gj / NULLIF(production_units,0) AS specific_energy,
    energy_gj * (1 - renewable_share)      AS fossil_energy_gj
  FROM clean
),
feat AS (
  SELECT facility_id, date, sector, {TARGET},
  ROW_NUMBER() OVER w AS rn,
  {select_feats}
  FROM base
  WINDOW w    AS (PARTITION BY facility_id ORDER BY date),
         w7   AS (PARTITION BY facility_id ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW),
         w30  AS (PARTITION BY facility_id ORDER BY date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW),
         wexp AS (PARTITION BY facility_id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
)
SELECT * FROM feat WHERE rn > 30   -- drop warm-up rows that lack 30 days of history
ORDER BY facility_id, date
"""


ID_COLS = ["facility_id", "date", "sector", TARGET, "rn"]


def build_feature_table(readings: pd.DataFrame, facilities: pd.DataFrame) -> pd.DataFrame:
    con = sqlite3.connect(":memory:")
    con.create_function("SQRT", 1, lambda x: None if x is None else x ** 0.5)
    import math
    con.create_function("SIN", 1, lambda x: None if x is None else math.sin(x))
    con.create_function("COS", 1, lambda x: None if x is None else math.cos(x))
    readings.to_sql("readings", con, index=False)
    facilities.to_sql("facilities", con, index=False)
    df = pd.read_sql_query(make_sql(), con)
    con.close()
    return df


def feature_columns(df):
    return [c for c in df.columns if c not in ID_COLS]


if __name__ == "__main__":
    fac = pd.read_csv(DATA / "facilities.csv")
    rd = pd.read_csv(DATA / "readings.csv")
    (OUT / "features_generated.sql").write_text(make_sql())
    df = build_feature_table(rd, fac)
    df.to_csv(DATA / "features.csv", index=False)
    n = len(feature_columns(df))
    print(f"feature table rows={len(df):,} engineered features={n}")
    assert n >= 120, "expected 120+ features"
