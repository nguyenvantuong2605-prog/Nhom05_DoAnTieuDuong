"""Cấu hình trung tâm cho dự án Dự đoán nguy cơ bệnh tiểu đường (V2)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_CLEAN_DIR = BASE_DIR / "data" / "clean"
MODELS_DIR = BASE_DIR / "models"
RESULTS_TABLES_DIR = BASE_DIR / "results" / "tables"
RESULTS_CHARTS_DIR = BASE_DIR / "results" / "charts"

RAW_EARLY_STAGE_PATH = DATA_RAW_DIR / "diabetes_data_upload.csv"
RAW_CDC_PATH = DATA_RAW_DIR / "diabetes_binary_5050split_health_indicators_BRFSS2015.csv"

CLEAN_EARLY_STAGE_PATH = DATA_CLEAN_DIR / "early_stage_clean.csv"
CLEAN_CDC_PATH = DATA_CLEAN_DIR / "cdc_survey_clean.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
DECISION_THRESHOLD = 0.50
CDC_TARGET_SAMPLE_SIZE = None

MISSING_MARKERS = ["", " ", "?", "NA", "N/A", "null", "None", "NaN"]

# Dataset 1: Early Stage UCI (16 đặc trưng thuần triệu chứng sớm)
EARLY_STAGE_TARGET = "class"
EARLY_STAGE_NUM_COLS = ["Age"]
EARLY_STAGE_CAT_COLS = [
    "Gender",
    "Polyuria",
    "Polydipsia",
    "sudden weight loss",
    "weakness",
    "Polyphagia",
    "Genital thrush",
    "visual blurring",
    "Itching",
    "Irritability",
    "delayed healing",
    "partial paresis",
    "muscle stiffness",
    "Alopecia",
    "Obesity",
]
EARLY_STAGE_FEATURES = EARLY_STAGE_NUM_COLS + EARLY_STAGE_CAT_COLS

# Dataset 2: CDC BRFSS 2015 (21 đặc trưng tách rõ 7 cột số/thứ bậc & 14 cột nhị phân 0/1)
CDC_TARGET = "Diabetes_binary"
CDC_NUM_COLS = [
    "BMI",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "Age",
    "Education",
    "Income",
]
CDC_BIN_COLS = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]
CDC_FEATURES = CDC_NUM_COLS + CDC_BIN_COLS
