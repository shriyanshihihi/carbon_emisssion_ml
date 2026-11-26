"""Draw architecture / workflow / split diagrams used in README and the PDF."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from config import ROOT

DOCS = ROOT / "docs"; DOCS.mkdir(exist_ok=True)
C = {"data": "#dbeafe", "sql": "#fef3c7", "ml": "#dcfce7", "xai": "#fce7f3", "rec": "#ede9fe", "out": "#e5e7eb"}


def box(ax, x, y, w, h, text, color, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#374151", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 lw=1.4, color="#111827"))


def architecture():
    fig, ax = plt.subplots(figsize=(11, 6.2)); ax.set_xlim(0, 11); ax.set_ylim(0, 6.2); ax.axis("off")
    ax.set_title("Carbon Emission Intelligence Engine - Architecture (reconstructed)", fontsize=13, fontweight="bold")
    box(ax, 0.2, 4.3, 2.3, 1.1, "RAW DATA\nreadings (60K rows)\nfacilities (300)\n[SYNTHETIC demo data]", C["data"])
    box(ax, 3.1, 4.3, 2.6, 1.1, "SQL LAYER (SQLite)\nclean + impute missing\nwindow features (lag,\nrolling mean/std)\n= 121 features", C["sql"])
    box(ax, 6.3, 4.3, 2.2, 1.1, "TRAIN\ntime-based split\nXGBoost + early\nstopping", C["ml"])
    box(ax, 9.0, 4.3, 1.8, 1.1, "model.json\nmetrics.json\ntest predictions", C["out"])
    arrow(ax, 2.5, 4.85, 3.1, 4.85); arrow(ax, 5.7, 4.85, 6.3, 4.85); arrow(ax, 8.5, 4.85, 9.0, 4.85)
    box(ax, 3.1, 2.3, 2.6, 1.1, "EXPLAIN (SHAP)\nTreeExplainer\nglobal + local drivers", C["xai"])
    box(ax, 6.3, 2.3, 2.4, 1.1, "HOTSPOT DETECTION\nrank predicted tCO2/unit\nwithin each sector", C["rec"])
    arrow(ax, 7.0, 4.3, 4.6, 3.4); arrow(ax, 7.5, 4.3, 7.5, 3.4)
    box(ax, 6.3, 0.3, 2.4, 1.3, "WHAT-IF LEVERS\nchange RAW inputs ->\nrerun same SQL ->\nre-predict -> % saved", C["rec"])
    arrow(ax, 7.5, 2.3, 7.5, 1.6)
    box(ax, 9.0, 0.3, 1.8, 1.3, "REPORTS\nhotspots.csv\nscenarios.csv\nSHAP plots", C["out"])
    arrow(ax, 8.7, 0.95, 9.0, 0.95)
    box(ax, 3.1, 0.3, 2.6, 1.3, "CO2 -> CO (CCU)\ncapture share x conversion\nx 28/44 stoichiometry\n= CO tonnes, net CO2 avoided", C["sql"])
    arrow(ax, 7.0, 2.3, 5.7, 1.5)
    ax.text(0.3, 1.5, "Same SQL is reused for\nwhat-if scenarios\n(one definition of every feature)",
            fontsize=8.5, style="italic", color="#374151")
    fig.savefig(DOCS / "architecture.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def workflow():
    fig, ax = plt.subplots(figsize=(11, 3.4)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4); ax.axis("off")
    ax.set_title("End-to-end workflow", fontsize=13, fontweight="bold")
    steps = [("1 Collect\nrecords", C["data"]), ("2 Clean +\nimpute", C["sql"]), ("3 Engineer\n121 features", C["sql"]),
             ("4 Time\nsplit", C["ml"]), ("5 Train\nXGBoost", C["ml"]), ("6 Evaluate\nR2/RMSE", C["ml"]),
             ("7 SHAP\nexplain", C["xai"]), ("8 Hotspots\n+ what-if", C["rec"])]
    w = 1.15
    for i, (t, c) in enumerate(steps):
        x = 0.1 + i * 1.35
        box(ax, x, 1.4, w, 1.1, t, c, fs=8.5)
        if i < len(steps) - 1:
            arrow(ax, x + w, 1.95, x + 1.35, 1.95)
    ax.text(0.1, 0.7, "Input: daily facility readings (production, energy, fuel mix, weather)     "
            "Output: predicted CO2, reasons (SHAP), hotspot list, % reduction per lever", fontsize=8.5)
    fig.savefig(DOCS / "workflow.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def split():
    fig, ax = plt.subplots(figsize=(10, 2.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.6); ax.axis("off")
    ax.set_title("Time-based split (what we do) - the model never sees the future", fontsize=12, fontweight="bold")
    for x, w, t, c in [(0.2, 5.4, "TRAIN  (first 60% of days)", "#bbf7d0"), (5.6, 1.8, "VALIDATION\n(early stop)", "#fde68a"),
                       (7.4, 2.4, "TEST (last 20%)\nnever touched", "#fecaca")]:
        box(ax, x, 0.9, w, 0.9, t, c)
    arrow(ax, 0.2, 0.5, 9.8, 0.5); ax.text(5, 0.15, "time", ha="center", fontsize=9)
    fig.savefig(DOCS / "time_split.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def whiteboard():
    fig, ax = plt.subplots(figsize=(10, 3.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")
    ax.set_title("Whiteboard version (draw this in 60 seconds)", fontsize=12, fontweight="bold")
    xs = [0.1, 2.1, 4.1, 6.1, 8.1]
    labels = ["DATA\n50K+ rows", "SQL\n120+ features", "XGBoost\n(CO2)", "SHAP\n'why?'", "WHAT-IF\n'how much\ncan we cut?'"]
    for i, (x, l) in enumerate(zip(xs, labels)):
        box(ax, x, 1.0, 1.7, 1.4, l, "white", fs=10, bold=True)
        if i < 4:
            arrow(ax, x + 1.7, 1.7, xs[i + 1], 1.7)
    ax.text(0.1, 0.4, "Say: data -> features -> predict -> explain -> act.  Mention the time split under XGBoost.", fontsize=9)
    fig.savefig(DOCS / "whiteboard.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    architecture(); workflow(); split(); whiteboard(); print("diagrams written")
