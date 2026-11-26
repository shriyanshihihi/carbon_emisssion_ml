"""Run everything end to end:  python src/run_pipeline.py"""
import generate_data, build_features, train, explain, recommend, co_conversion
import pandas as pd
from config import *

fac, rd = generate_data.generate()
fac.to_csv(DATA / "facilities.csv", index=False); rd.to_csv(DATA / "readings.csv", index=False)
rd.head(200).to_csv(DATA / "sample_readings_head.csv", index=False)
(OUT / "features_generated.sql").write_text(build_features.make_sql())
df = build_features.build_feature_table(rd, fac); df.to_csv(DATA / "features.csv", index=False)
print(f"[1-2] {len(df):,} rows, {len(build_features.feature_columns(df))} features")
train.main(); explain.main(); recommend.main(); co_conversion.main()
