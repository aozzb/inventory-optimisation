"""Project-wide settings. Every script reads dates and scope from here."""

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "m5.duckdb"
SQL_DIR = ROOT / "sql"
REPORTS_DIR = ROOT / "reports"

# M5 runs from 2011-01-29 to 2016-05-22. The validation and test periods are
# 26 whole weeks each, to match the weekly ordering cycle.
TRAIN_END = date(2015, 5, 24)
VALID_START = date(2015, 5, 25)
VALID_END = date(2015, 11, 22)
TEST_START = date(2015, 11, 23)
TEST_END = date(2016, 5, 22)

# An order placed today must cover the weekly review plus the 7-day lead time.
REVIEW_DAYS = 7
LEAD_TIME_DAYS = 7
HORIZON_DAYS = REVIEW_DAYS + LEAD_TIME_DAYS

PRODUCTS_PER_TYPE = 100
RANDOM_SEED = 42
