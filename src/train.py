"""Step 3 - train XGBoost with a TIME-BASED split, compare baselines."""
import json
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from config import *
from build_features import feature_columns


def time_split(df):
    dates = np.sort(df["date"].unique())
    a = dates[int(len(dates) * TRAIN_FRAC)]
    b = dates[int(len(dates) * (TRAIN_FRAC + VAL_FRAC))]
    return df[df.date < a], df[(df.date >= a) & (df.date < b)], df[df.date >= b]


def metrics(y, p):
    return dict(r2=float(r2_score(y, p)), rmse=float(np.sqrt(mean_squared_error(y, p))),
                mae=float(mean_absolute_error(y, p)))


def new_model():
    return xgb.XGBRegressor(n_estimators=1500, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                            reg_lambda=1.0, early_stopping_rounds=50, random_state=SEED,
                            n_jobs=2, tree_method="hist")


def main():
    df = pd.read_csv(DATA / "features.csv")
    X_cols = feature_columns(df)
    tr, va, te = time_split(df)
    res = {"n_rows": len(df), "n_features": len(X_cols),
           "train_rows": len(tr), "val_rows": len(va), "test_rows": len(te)}

    model = new_model()
    model.fit(tr[X_cols], tr[TARGET], eval_set=[(va[X_cols], va[TARGET])], verbose=False)
    res["best_iteration"] = int(model.best_iteration)
    res["xgb_val"] = metrics(va[TARGET], model.predict(va[X_cols]))
    res["xgb_test_time_split"] = metrics(te[TARGET], model.predict(te[X_cols]))
    res["xgb_train"] = metrics(tr[TARGET], model.predict(tr[X_cols]))

    # Baseline 1: predict the training mean. Baseline 2: Ridge regression.
    res["baseline_mean_test"] = metrics(te[TARGET], np.full(len(te), tr[TARGET].mean()))
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(tr[X_cols], tr[TARGET])
    res["ridge_test"] = metrics(te[TARGET], ridge.predict(te[X_cols]))

    # Contrast: a RANDOM split (optimistic because neighbouring days leak into train)
    rtr, rte = train_test_split(df, test_size=0.2, random_state=SEED)
    m2 = new_model()
    rtr2, rva = train_test_split(rtr, test_size=0.15, random_state=SEED)
    m2.fit(rtr2[X_cols], rtr2[TARGET], eval_set=[(rva[X_cols], rva[TARGET])], verbose=False)
    res["xgb_test_random_split"] = metrics(rte[TARGET], m2.predict(rte[X_cols]))

    # Per-sector test R2 (shows where the model is weak)
    pred = model.predict(te[X_cols])
    res["test_r2_by_sector"] = {s: float(r2_score(g[TARGET], pred[te.index.get_indexer(g.index)]))
                                for s, g in te.groupby("sector")}

    model.save_model(OUT / "xgb_model.json")
    out = te[["facility_id", "date", "sector", TARGET]].copy()
    out["pred"] = pred
    out.to_csv(OUT / "test_predictions.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
