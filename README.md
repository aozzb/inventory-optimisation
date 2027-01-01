# Inventory Optimisation

**With a limited inventory budget, how much of each product should each store hold to minimise stockouts and cost?**

This project forecasts demand for 300 Walmart products in 4 California stores, turns the forecasts into ordering decisions, and will measure those decisions in a simulation against a simple "hold N days of stock" rule.

## Status

- [x] Data in DuckDB, product selection, baseline forecast
- [ ] Inventory simulator with the days-of-stock rule
- [ ] LightGBM forecast and safety stock policy
- [ ] Budget optimisation
- [ ] Streamlit dashboard

## Baseline results

Seasonal-naive forecast (repeat last week), scored on the validation period: 25 weekly forecasts of 14 days for 1,200 product-store series. The test period has not been used.

| Product type | Daily WAPE | Daily MASE | 14-day total WAPE | 14-day bias |
|---|---|---|---|---|
| Fast | 58.8% | 1.04 | 24.5% | +0.1% |
| Slow | 95.8% | 1.04 | 41.3% | -0.2% |
| Intermittent | 136.1% | 1.18 | 64.4% | -0.8% |
| **All** | **69.1%** | **1.09** | **29.4%** | **0.0%** |

The 14-day total matters most here, because an order must cover a 7-day review cycle plus an assumed 7-day lead time.

Daily WAPE misleads for intermittent products: always forecasting zero would score 100% and look better, but would be useless for stocking.

## Method

| Period | Dates | Use |
|---|---|---|
| Training | 2011-01-29 to 2015-05-24 | Selecting products, fitting models |
| Validation | 2015-05-25 to 2015-11-22 | Comparing and tuning models |
| Test | 2015-11-23 to 2016-05-22 | Final evaluation only |

Products are a repeatable random sample of 100 per type, chosen from training data only. Types depend on how often a product sells: fast (more than about 5 days a week), slow (2 to 5) and intermittent (2 or fewer). Products had to be on sale in all four stores for the whole last year of training.

## Limitations

- M5 records sales, not demand. A zero can mean no demand or an empty shelf.
- M5 has no stock levels, lead times or holding costs. These will be assumed, documented and varied, so any savings are simulated.
- New and seasonal products are excluded by the selection rule.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

1. Download the data from the [M5 Forecasting Accuracy competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) on Kaggle and extract the CSVs into `data/raw/`. The data is not included in this repo.
2. Run:

```
uv sync
uv run python -m invopt.load_data
uv run python -m invopt.select_products
uv run python -m invopt.baseline
uv run pytest
```
