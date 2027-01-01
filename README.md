# Inventory Optimisation

**With a limited inventory budget, how much of each product should each store hold to minimise stockouts and cost?**

This project forecasts demand for 300 Walmart products in 4 California stores, turns the forecasts into ordering decisions, and will measure those decisions in a simulation against a simple "hold N days of stock" rule.

## Status

- [x] Data in DuckDB, product selection, baseline forecast
- [x] Inventory simulator with the days-of-stock rule
- [ ] LightGBM forecast and safety stock policy
- [ ] Budget optimisation
- [ ] Streamlit dashboard

## Forecast baseline

Seasonal-naive forecast (repeat last week), scored on the validation period: 25 weekly forecasts of 14 days for 1,200 product-store series. The test period has not been used.

| Product type | Daily WAPE | Daily MASE | 14-day total WAPE | 14-day bias |
|---|---|---|---|---|
| Fast | 58.8% | 1.04 | 24.5% | +0.1% |
| Slow | 95.8% | 1.04 | 41.3% | -0.2% |
| Intermittent | 136.1% | 1.18 | 64.4% | -0.8% |
| **All** | **69.1%** | **1.09** | **29.4%** | **0.0%** |

The 14-day total matters most here, because an order must cover a 7-day review cycle plus an assumed 7-day lead time.

Daily WAPE misleads for intermittent products: always forecasting zero would score 100% and look better, but would be useless for stocking.

## Stocking baseline: hold N days of stock

Simulated over the 26 validation weeks. Each Monday, every store orders each product up to N times its average daily sales over the last 28 days.

| Days of stock | Fill rate | Lost sales | Average stock value | Holding cost | Lost margin | Total cost |
|---|---|---|---|---|---|---|
| 14 | 86.2% | $207,676 | $30,647 | $3,820 | $62,303 | $66,123 |
| 21 | 96.7% | $49,222 | $68,544 | $8,544 | $14,767 | $23,311 |
| **29 (cheapest)** | **99.0%** | **$13,466** | **$117,908** | **$14,698** | **$4,040** | **$18,738** |
| 35 | 99.5% | $6,258 | $155,320 | $19,362 | $1,877 | $21,239 |
| 42 | 99.8% | $2,954 | $200,016 | $24,934 | $886 | $25,820 |

The cheapest rule serves product types unevenly: 99.4% of demand for fast products, 97.9% for slow and 96.7% for intermittent. Later policies will be compared with this rule at equal average stock value.

The best N depends on the assumptions. It ranges from 19 to 41 days across lead times of 3 to 14 days and holding costs of 15% to 35% (see `reports/days_of_stock_sensitivity.csv`).

### Simulation assumptions

- Orders are placed every Monday morning and arrive 7 days later, before the store opens.
- Unmet demand is a lost sale, costing the 30% gross margin.
- Holding stock costs 25% of its value per year. Stock is valued at cost, and stock in transit is not counted.
- There are no order costs, minimum orders, case packs, shelf limits or spoilage. Spoilage matters most for food, so real costs of holding food would be higher.
- Every policy sees the full M5 sales history, including demand that its own simulated stockouts would have hidden.
- The simulation starts 8 weeks before the scored period so that starting stock does not affect the results.

## Method

| Period | Dates | Use |
|---|---|---|
| Training | 2011-01-29 to 2015-05-24 | Selecting products, fitting models |
| Validation | 2015-05-25 to 2015-11-22 | Comparing and tuning models |
| Test | 2015-11-23 to 2016-05-22 | Final evaluation only |

Products are a repeatable random sample of 100 per type, chosen from training data only. Types depend on how often a product sells: fast (more than about 5 days a week), slow (2 to 5) and intermittent (2 or fewer). Products had to be on sale in all four stores for the whole last year of training.

## Limitations

- M5 records sales, not demand. A zero can mean no demand or an empty shelf.
- M5 has no stock levels, lead times or holding costs. These are assumed, so all costs and savings are simulated.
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
uv run python -m invopt.days_of_stock
uv run pytest
```
