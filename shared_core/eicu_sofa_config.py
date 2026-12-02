"""
PRISM-eICU pipeline configuration  (Step 1a).

Maps eICU-CRD 2.0 table columns -> SOFA subscores and the EHRSHOT feature
schema.  The SOFA thresholds and the 184-feature measurement schema are kept
*byte-identical* to ``prism_pipeline_v2/config.py`` so that models trained on
EHRSHOT and eICU share a feature space (the whole point of external
validation).  eICU-only additions (GCS/CNS organ, dose-based cardiovascular
scoring, urine output) are layered on top.

All eICU event time columns are MINUTE-OFFSETS from ICU (unit) admission
(offset 0 = admit, negatives = pre-ICU).  We convert offsets to a synthetic
wall-clock timestamp so the dataset-agnostic SOFA / feature code (which expects
``pd.Timestamp`` and uses ``.dt.normalize()`` for day bucketing) runs unchanged:

    time = EPOCH + visit_base_days(visit) + offset_minutes
    icu_day = floor(offset_minutes / 1440)

``visit_base_days`` separates a single patient's multiple ICU stays by
VISIT_GAP_DAYS (>> any LOS and > the 365-day pre-admission baseline window) so
they never collide on the timeline.  Different patients may overlap on the
timeline harmlessly -- every downstream step groups by subject_id first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

import pandas as pd

_BASE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Synthetic-time constants
# ---------------------------------------------------------------------------

EPOCH = pd.Timestamp("2000-01-01")
VISIT_GAP_DAYS = 500          # spacing between a patient's successive ICU stays
MINUTES_PER_DAY = 1440

# ---------------------------------------------------------------------------
# Measurement short-names (drive the EHRSHOT-identical feature schema)
# ---------------------------------------------------------------------------
# 20 measures shared with EHRSHOT (-> 20*9 + 4 static = 184 features) +
# 'gcs' (eICU-only, +9 features; NaN in EHRSHOT).

# SOFA-driving measures (match prism_pipeline_v2 SOFA_LOINC short names)
SOFA_MEASURES = [
    "pao2", "fio2", "spo2",     # respiratory
    "platelets",                # coagulation
    "bilirubin",                # liver
    "map",                      # cardiovascular
    "creatinine", "urine_output",  # renal
    "gcs",                      # CNS  (eICU-only)
]

# Extra feature measures (match prism_pipeline_v2 FEATURE_LOINC short names)
FEATURE_MEASURES = [
    "hr", "sbp", "dbp", "rr", "temp",
    "glucose", "potassium", "sodium",
    "hematocrit", "hemoglobin", "albumin", "wbc",
]

# Measures that exist in EHRSHOT (the 184-feature shared schema). 'gcs' is the
# only eICU-only measurement; it is appended so EHRSHOT-shared columns keep the
# exact same names.
EHRSHOT_SHARED_MEASURES = sorted(set(SOFA_MEASURES + FEATURE_MEASURES) - {"gcs"})
ALL_MEASURE_NAMES = sorted(set(SOFA_MEASURES + FEATURE_MEASURES))  # incl. gcs

# ---------------------------------------------------------------------------
# eICU lab.csv  ->  measure   (validated labname strings, see discovery)
# ---------------------------------------------------------------------------

LAB_NAME_TO_MEASURE: dict[str, str] = {
    "platelets x 1000": "platelets",
    "creatinine":       "creatinine",
    "total bilirubin":  "bilirubin",
    "paO2":             "pao2",
    "FiO2":             "fio2",
    "Hgb":              "hemoglobin",
    "Hct":              "hematocrit",
    "WBC x 1000":       "wbc",
    "albumin":          "albumin",
    "sodium":           "sodium",
    "potassium":        "potassium",
    "glucose":          "glucose",
    "bedside glucose":  "glucose",   # point-of-care glucose folded in
}

# Sanity bounds (drop physiologically impossible values before scoring).
MEASURE_BOUNDS: dict[str, tuple[float, float]] = {
    "platelets":    (0, 1500),
    "bilirubin":    (0, 60),
    "creatinine":   (0, 30),
    "pao2":         (0, 700),
    "fio2":         (0, 100),     # percent (16-100 typical); fractions handled in scorer
    "spo2":         (0, 100),
    "map":          (0, 250),
    "urine_output": (0, 5000),    # per charting event, mL
    "gcs":          (3, 15),
    "hr":           (0, 350),
    "sbp":          (0, 300),
    "dbp":          (0, 250),
    "rr":           (0, 90),
    "temp":         (50, 113),    # deg F  (eICU Celsius -> F before bounding)
    "glucose":      (0, 2000),
    "potassium":    (0, 12),
    "sodium":       (80, 200),
    "hematocrit":   (0, 75),
    "hemoglobin":   (0, 30),
    "albumin":      (0, 8),
    "wbc":          (0, 300),
}

# ---------------------------------------------------------------------------
# eICU vitalPeriodic.csv (wide) -> measure
# ---------------------------------------------------------------------------

VITALPERIODIC_COLS: dict[str, str] = {
    "systemicmean":     "map",
    "sao2":             "spo2",
    "heartrate":        "hr",
    "respiration":      "rr",
    "temperature":      "temp",   # Celsius -> converted to F in loader
    "systemicsystolic": "sbp",
    "systemicdiastolic": "dbp",
}
VITALPERIODIC_TEMP_COL = "temperature"   # needs C->F conversion

# eICU vitalAperiodic.csv (wide) -> measure   (noninvasive BP backups)
VITALAPERIODIC_COLS: dict[str, str] = {
    "noninvasivemean":      "map",
    "noninvasivesystolic":  "sbp",
    "noninvasivediastolic": "dbp",
}

# ---------------------------------------------------------------------------
# GCS  (nurseCharting.csv) and urine output (intakeOutput.csv) string matches
# ---------------------------------------------------------------------------

GCS_VALLABEL = "glasgow coma score"   # nursingchartcelltypevallabel (lowercased)
GCS_TOTAL_NAMES = {"gcs total"}        # nursingchartcelltypevalname (lowercased)
GCS_COMPONENT_NAMES = {"eyes", "verbal", "motor"}  # summed if total absent

URINE_LABEL_MATCH = "urine"            # intakeOutput celllabel (lowercased) contains
URINE_LABEL_EXCLUDE = "urinary"        # ... but not 'urinary sodium/creatinine'

# ---------------------------------------------------------------------------
# Vasopressors / inotropes  (infusionDrug.csv drugname parsing)
# ---------------------------------------------------------------------------
# drugname carries the agent and its unit, e.g. "Norepinephrine (mcg/kg/min)".

VASOPRESSOR_KEYS: dict[str, str] = {
    "norepinephrine": "norepinephrine",
    "levophed":       "norepinephrine",
    "epinephrine":    "epinephrine",
    "adrenaline":     "epinephrine",
    "dopamine":       "dopamine",
    "dobutamine":     "dobutamine",
    "vasopressin":    "vasopressin",
    "phenylephrine":  "phenylephrine",
    "neosynephrine":  "phenylephrine",
    "neo-synephrine": "phenylephrine",
    "milrinone":      "milrinone",
}

# Recognised dose units in drugname parentheses.
DOSE_UNIT_MCG_KG_MIN = "mcg/kg/min"
DOSE_UNIT_MCG_MIN = "mcg/min"

# ---------------------------------------------------------------------------
# SOFA scoring thresholds  (identical to prism_pipeline_v2 where shared)
# ---------------------------------------------------------------------------

SOFA_THRESHOLDS: dict[str, list[tuple[float, int]]] = {
    # Respiratory: PaO2/FiO2 ratio (mmHg). Lower = worse.
    "resp":  [(100, 4), (200, 3), (300, 2), (400, 1)],
    # Coagulation: platelets x10^3/uL. Lower = worse.
    "coag":  [(20, 4), (50, 3), (100, 2), (150, 1)],
    # Liver: bilirubin mg/dL. Higher = worse.
    "liver": [(12.0, 4), (6.0, 3), (2.0, 2), (1.2, 1)],
    # Renal: creatinine mg/dL. Higher = worse.
    "renal": [(5.0, 4), (3.5, 3), (2.0, 2), (1.2, 1)],
    # CNS: GCS. Lower = worse  (eICU-only; EHRSHOT had no GCS).
    "cns":   [(6, 4), (10, 3), (13, 2), (15, 1)],   # score = first GCS < threshold
}

# Renal urine-output thresholds (mL/day) -- secondary renal scoring.
RENAL_UO_THRESHOLDS = [(200, 4), (500, 3)]

# Respiratory: with confirmed mechanical ventilation, P/F 200-299 -> 2,
# <200 -> 3, <100 -> 4.  Without vent the lower scores still apply per the
# table above (the vent flag only gates the >=2 ventilation rider).

# Cardiovascular: MAP + dose-based vasopressor scoring (true SOFA).
#   0: MAP >= 70, no pressor
#   1: MAP < 70, no pressor
#   2: dopamine <= 5  OR  any dobutamine
#   3: dopamine >5..15 OR epinephrine <= 0.1 OR norepinephrine <= 0.1
#   4: dopamine > 15   OR epinephrine > 0.1  OR norepinephrine > 0.1
# Doses in mcg/kg/min. Agents without a usable dose (ml/hr, vasopressin,
# phenylephrine) contribute a presence floor of 3 (moderate-dose equivalent),
# flagged as a limitation.
CARDIO_MAP_THRESHOLD = 70
VASO_PRESENCE_FLOOR = 3
VASO_DOPAMINE_LOW = 5
VASO_DOPAMINE_HIGH = 15
VASO_CATECHOLAMINE_CUT = 0.1   # norepi / epi mcg/kg/min boundary between 3 and 4

# ---------------------------------------------------------------------------
# Organ systems
# ---------------------------------------------------------------------------

ORGAN_SYSTEMS = ["resp", "coag", "liver", "cardio", "renal", "cns"]
DYSFUNCTION_THRESHOLD = 2
ORGAN_DYSFUNCTION_THRESHOLD = {o: 2 for o in ORGAN_SYSTEMS}

# Vasopressors define the cardiovascular label -> excluded from cardio features.
CARDIO_LEAKAGE_FEATURES = ["vaso_active", "vaso_norepi", "vaso_epi",
                           "vaso_dopamine", "vaso_dobutamine",
                           "vaso_vasopressin", "vaso_phenylephrine"]

FORWARD_FILL_LIMIT_DAYS = 2

# ---------------------------------------------------------------------------
# EHRSHOT reference results (for the side-by-side comparison table)
# ---------------------------------------------------------------------------

EHRSHOT_RESULTS = {
    "coag":   {"auroc": 0.926, "event_rate": 0.035},
    "liver":  {"auroc": 0.859, "event_rate": 0.021},
    "resp":   {"auroc": 0.694, "event_rate": 0.0094},
    "renal":  {"auroc": 0.661, "event_rate": 0.0720},
    "cardio": {"auroc": 0.60,  "event_rate": 0.048},
    "cns":    {"auroc": None,  "event_rate": None},   # absent in EHRSHOT
}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

@dataclass
class Paths:
    raw_dir: str = field(default_factory=lambda: os.environ.get(
        "EICU_RAW_DIR",
        "/home/harry/Downloads/eicu-collaborative-research-database-2.0"))
    tidy_dir: str = field(default_factory=lambda: str(_BASE / "eicu_tidy"))
    out_dir: str = field(default_factory=lambda: str(_BASE))
    results_dir: str = field(default_factory=lambda: str(_BASE / "eicu_results"))

    def raw(self, name: str) -> str:
        return str(Path(self.raw_dir) / f"{name}.csv.gz")


PATHS = Paths()
