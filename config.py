"""Central configuration, feature metadata, and clinical reference ranges for CKD."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RAW_DATA_PATH = DATASET_DIR / "uci_ckd_raw.csv"
COHORT_DATA_PATH = DATASET_DIR / "ckd_cohort_20000.csv"
COHORT_SIZE = 20000

NUMERIC_FEATURES = [
    "age", "bp", "sg", "al", "su",
    "bgr", "bu", "sc", "sod", "pot",
    "hemo", "pcv", "wbcc", "rbcc",
]

CATEGORICAL_FEATURES = [
    "rbc", "pc", "pcc", "ba",
    "htn", "dm", "cad", "appet", "pe", "ane",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "classification"

# Binary encoding map for clinical categorical flags (1 = abnormal / risk-positive)
CATEGORY_MAP = {
    "rbc": {"normal": 0, "abnormal": 1},
    "pc": {"normal": 0, "abnormal": 1},
    "pcc": {"notpresent": 0, "present": 1},
    "ba": {"notpresent": 0, "present": 1},
    "htn": {"no": 0, "yes": 1},
    "dm": {"no": 0, "yes": 1},
    "cad": {"no": 0, "yes": 1},
    "appet": {"good": 0, "poor": 1},
    "pe": {"no": 0, "yes": 1},
    "ane": {"no": 0, "yes": 1},
}

CATEGORY_OPTIONS = {
    "rbc": ["normal", "abnormal"],
    "pc": ["normal", "abnormal"],
    "pcc": ["notpresent", "present"],
    "ba": ["notpresent", "present"],
    "htn": ["no", "yes"],
    "dm": ["no", "yes"],
    "cad": ["no", "yes"],
    "appet": ["good", "poor"],
    "pe": ["no", "yes"],
    "ane": ["no", "yes"],
}

FEATURE_META = {
    "age":   {"label": "Age",                    "group": "Demographics",   "unit": "yrs",       "normal": [18, 65],     "min": 2,    "max": 95,    "step": 1,     "default": 48},
    "bp":    {"label": "Blood Pressure (Diast.)","group": "Vitals",         "unit": "mmHg",      "normal": [60, 80],     "min": 50,   "max": 180,   "step": 1,     "default": 78},
    "sg":    {"label": "Specific Gravity",       "group": "Urinalysis",     "unit": "ratio",     "normal": [1.015,1.025],"min": 1.005,"max": 1.025, "step": 0.005, "default": 1.020},
    "al":    {"label": "Albumin (Urine)",        "group": "Urinalysis",     "unit": "grade 0–5", "normal": [0, 0],       "min": 0,    "max": 5,     "step": 1,     "default": 0},
    "su":    {"label": "Sugar (Urine)",          "group": "Urinalysis",     "unit": "grade 0–5", "normal": [0, 0],       "min": 0,    "max": 5,     "step": 1,     "default": 0},
    "rbc":   {"label": "Red Blood Cells (Urine)","group": "Urinalysis",     "unit": "status",    "normal": "normal",     "default": "normal"},
    "pc":    {"label": "Pus Cells (Urine)",      "group": "Urinalysis",     "unit": "status",    "normal": "normal",     "default": "normal"},
    "pcc":   {"label": "Pus Cell Clumps",        "group": "Urinalysis",     "unit": "status",    "normal": "notpresent", "default": "notpresent"},
    "ba":    {"label": "Bacteria (Urine)",       "group": "Urinalysis",     "unit": "status",    "normal": "notpresent", "default": "notpresent"},
    "bgr":   {"label": "Blood Glucose Random",   "group": "Renal Labs",     "unit": "mg/dL",     "normal": [70, 140],    "min": 22,   "max": 490,   "step": 1,     "default": 112},
    "bu":    {"label": "Blood Urea",             "group": "Renal Labs",     "unit": "mg/dL",     "normal": [15, 45],     "min": 1.5,  "max": 391,   "step": 1,     "default": 32},
    "sc":    {"label": "Serum Creatinine",       "group": "Renal Labs",     "unit": "mg/dL",     "normal": [0.6, 1.2],   "min": 0.4,  "max": 18.0,  "step": 0.1,   "default": 1.0},
    "sod":   {"label": "Serum Sodium",           "group": "Electrolytes",   "unit": "mEq/L",     "normal": [135, 145],   "min": 104,  "max": 163,   "step": 1,     "default": 139},
    "pot":   {"label": "Serum Potassium",        "group": "Electrolytes",   "unit": "mEq/L",     "normal": [3.5, 5.0],   "min": 2.5,  "max": 9.0,   "step": 0.1,   "default": 4.2},
    "hemo":  {"label": "Haemoglobin",            "group": "Hematology",     "unit": "g/dL",      "normal": [12.0, 17.0], "min": 3.1,  "max": 17.8,  "step": 0.1,   "default": 14.2},
    "pcv":   {"label": "Packed Cell Volume",     "group": "Hematology",     "unit": "%",         "normal": [36, 50],     "min": 9,    "max": 54,    "step": 1,     "default": 43},
    "wbcc":  {"label": "WBC Count",              "group": "Hematology",     "unit": "cells/µL",  "normal": [4000, 11000],"min": 2200, "max": 26400, "step": 100,   "default": 7800},
    "rbcc":  {"label": "RBC Count",              "group": "Hematology",     "unit": "M/µL",      "normal": [4.2, 5.8],   "min": 2.1,  "max": 8.0,   "step": 0.1,   "default": 4.9},
    "htn":   {"label": "Hypertension",           "group": "History",        "unit": "flag",      "normal": "no",         "default": "no"},
    "dm":    {"label": "Diabetes Mellitus",      "group": "History",        "unit": "flag",      "normal": "no",         "default": "no"},
    "cad":   {"label": "Coronary Artery Disease","group": "History",        "unit": "flag",      "normal": "no",         "default": "no"},
    "appet": {"label": "Appetite",               "group": "Symptoms",       "unit": "status",    "normal": "good",       "default": "good"},
    "pe":    {"label": "Pedal Edema",            "group": "Symptoms",       "unit": "flag",      "normal": "no",         "default": "no"},
    "ane":   {"label": "Anemia",                 "group": "Symptoms",       "unit": "flag",      "normal": "no",         "default": "no"},
}

KEY_LABS = ["sc", "hemo", "bp", "bgr", "bu", "al", "pcv", "sod"]
