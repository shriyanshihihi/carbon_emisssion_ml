"""Central settings. Everything here is a SYNTHETIC-DATA assumption, not a CV fact."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

SEED = 42
N_FACILITIES = 300
N_DAYS = 200            # 300 x 200 = 60,000 raw rows -> ~51,000 after the 30-day warm-up
START_DATE = "2025-01-01"

# Time-based split (fractions of the calendar, NOT random rows)
TRAIN_FRAC, VAL_FRAC = 0.60, 0.20   # remaining 20% = untouched test period

# Emission factors, tCO2 per GJ of fuel burned (approximate textbook values)
EF = {"coal": 0.0946, "gas": 0.0561, "oil": 0.0741}

# Sector parameters: GJ per tonne, process CO2 per tonne, typical coal share
SECTORS = {
    "cement":    dict(spec=3.5,  proc=0.52, coal=0.55, cap=(400, 2000)),
    "steel":     dict(spec=20.0, proc=0.40, coal=0.60, cap=(200, 1500)),
    "chemicals": dict(spec=12.0, proc=0.30, coal=0.25, cap=(150, 1200)),
    "paper":     dict(spec=10.0, proc=0.05, coal=0.20, cap=(100, 800)),
    "textiles":  dict(spec=6.0,  proc=0.02, coal=0.15, cap=(50, 400)),
}
REGIONS = ["north", "south", "east", "west"]

TARGET = "co2_tonnes"
HOTSPOT_QUANTILE = 0.90   # top 10% highest emission-intensity facilities
