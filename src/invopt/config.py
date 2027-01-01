"""Project-wide settings. Every script reads dates and scope from here."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "m5.duckdb"
SQL_DIR = ROOT / "sql"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "data" / "models"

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

# Business assumptions. M5 has none of these, so all results are simulated.
GROSS_MARGIN = 0.30  # unit cost = price x (1 - margin)
HOLDING_RATE = 0.25  # yearly cost of holding stock, as a share of its cost

# The simulation starts 8 weeks early so that starting stock does not affect scores.
WARMUP_DAYS = 56

# The last 26 weeks of training are held out to tune the forecast and measure its
# errors for safety stock. Validation is only used to compare finished policies.
CALIB_START = date(2014, 11, 24)
TRAIN_ORIGINS = 104  # weekly training examples per product-store (2 years)


@dataclass(frozen=True)
class Period:
    """One evaluation: where errors are measured, where policies are scored.

    `early_model` has not seen the calibration period; `late_model` has.
    """

    calib_start: date
    calib_end: date
    score_start: date
    score_end: date
    table: str
    early_model: str
    late_model: str


VALIDATION = Period(CALIB_START, TRAIN_END, VALID_START, VALID_END, "sales_dev", "early", "final")
# The same procedure 26 weeks later. Used only by final_test.py.
TEST = Period(VALID_START, VALID_END, TEST_START, TEST_END, "sales", "final", "test")
