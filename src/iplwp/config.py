from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

# Ball-by-ball data comes from Cricsheet via ritesh-ojha/IPL-DATASET.
# Pinned to a commit so the numbers in the README can be reproduced.
DATA_COMMIT = "5c638d9225efe8c37ef84eea147ac2e54d123c92"
DATA_BASE_URL = f"https://raw.githubusercontent.com/ritesh-ojha/IPL-DATASET/{DATA_COMMIT}/csv"
DATA_FILES = ["Match_Info.csv", "Ball_By_Ball_Match_Data.csv"]

# season splits used everywhere (train / validation / test)
TRAIN_END = 2022      # 2008-2022
VAL_SEASON = 2023     # used for early stopping + calibration
TEST_START = 2024     # 2024-2026 never touched until the end

IMPACT_PLAYER_FROM = 2023

SEED = 7
