"""Step 4 - SHAP explainability (global + one local example)."""
import numpy as np, pandas as pd, shap, xgboost as xgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from build_features import feature_columns
from train import time_split


def family(name):
    """Group correlated engineered features back to their base signal."""
    for suf in ["_lag1", "_lag7", "_roll7_mean", "_roll7_std", "_roll30_mean",
                "_roll30_std", "_dev_roll30", "_roll30_max", "_expanding_mean"]:
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def main():
    df = pd.read_csv(DATA / "features.csv")
    cols = feature_columns(df)
    _, _, te = time_split(df)
    model = xgb.XGBRegressor(); model.load_model(OUT / "xgb_model.json")
    sample = te.sample(3000, random_state=SEED)
    sv = shap.TreeExplainer(model).shap_values(sample[cols])

    imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0)})
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(OUT / "shap_feature_importance.csv", index=False)
    imp["family"] = imp.feature.map(family)
    fam = imp.groupby("family").mean_abs_shap.sum().sort_values(ascending=False)
    fam.to_csv(OUT / "shap_family_importance.csv")

    shap.summary_plot(sv, sample[cols], max_display=15, show=False)
    plt.tight_layout(); plt.savefig(OUT / "shap_beeswarm.png", dpi=130); plt.close()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fam.head(10)[::-1].plot.barh(ax=ax, color="#2a7f62")
    ax.set_xlabel("sum of mean |SHAP| across derived features"); ax.set_title("SHAP importance by signal family")
    plt.tight_layout(); plt.savefig(OUT / "shap_family_bar.png", dpi=130); plt.close()

    # local explanation for one record
    i = int(np.argmax(sample[TARGET].values))
    base = float(np.ravel(shap.TreeExplainer(model).expected_value)[0])
    top = pd.Series(sv[i], index=cols).sort_values(key=abs, ascending=False).head(6)
    top.to_csv(OUT / "shap_local_example.csv", header=["shap_value"])
    print("SHAP family top 5:\n", fam.head(5).round(1))
    print("local example (base value %.1f, actual %.1f):\n%s" % (base, sample[TARGET].iloc[i], top.round(1)))


if __name__ == "__main__":
    main()
