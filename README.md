# Inventory Optimisation

**[Open the live dashboard](https://aozz-inventory.streamlit.app/)** (if it is asleep, click to wake it)

**With a limited inventory budget, how much of each product should each store hold to minimise stockouts and cost?**

This project forecasts demand for 300 Walmart products in 4 California stores, turns the forecasts into ordering decisions, and measures those decisions in a simulation against a simple "hold N days of stock" rule.

## Final result

On 26 weeks of data kept unused until the end, a LightGBM forecast with safety stock matched the fill rate of a "hold 29 days of stock" rule with **23% less stock** (95% interval 19% to 28%). Holding the same stock value instead, it cut lost sales by **55%** (42% to 68%).

These results are simulated, using assumed margins, holding costs and lead times.

| Policy | Fill rate | Average stock value | Lost sales | Total cost |
|---|---|---|---|---|
| 29 days of stock | 99.2% | $110,464 | $12,248 | $17,445 |
| **LightGBM, same fill rate** | **99.2%** | **$84,591** | **$11,684** | **$14,050** |
| **LightGBM, same stock value** | **99.6%** | **$110,459** | **$5,505** | **$15,421** |
| LightGBM, fixed 98.5% service level | 99.4% | $90,348 | $9,485 | $14,108 |

With every setting fixed in advance (last row), total cost was 19% lower than the rule's (15% to 23%).

The [test rules](docs/final_test_rules.md) were committed before the test was run, and it was run once. Validation had shown a 24% stock reduction.

### What else the test showed

- **Forecast:** 14-day total WAPE was 22.9%, against 25.2% for the 28-day average and 29.0% for repeating last week.
- **Weak spot:** for intermittent products, LightGBM's daily error was slightly worse than the 28-day average (120.4% against 118.9%), though its 14-day total was better (46.8% against 49.3%).
- **Trade-off:** at the same fill rate, fast products were served slightly less well than under the rule (99.2% against 99.5%), and slow and intermittent products better.
- **Optimiser:** with equal margins, choosing service levels product by product gave no measurable saving over one shared level. With made-up mixed margins it saved 4.9% at the tightest budget, and nothing measurable at larger ones.

## Dashboard

Use the [live version](https://aozz-inventory.streamlit.app/), or run it locally:

```
uv sync
uv run streamlit run dashboard/app.py
```

It runs on small result files in `dashboard/results/`, so the M5 data is not needed.

- **Overview:** stock, demand met, lost sales and cost for both policies, by store and by week.
- **Diagnosis:** which products and stores lose sales, and the likely cause.
- **Scenario planner:** set a stock budget, a share of demand to meet or the lowest cost, change the lead time, holding cost and margin, and download the updated order levels.

Planner scenarios replay the test period as what-ifs. They are not part of the final test.

## Status

- [x] Data in DuckDB, product selection, baseline forecast
- [x] Inventory simulator with the days-of-stock rule
- [x] LightGBM forecast and safety stock policy
- [x] Budget optimisation
- [x] Final evaluation on the test period
- [x] Streamlit dashboard

The sections below show how the policies were built, using validation data only.

## Forecast baseline

Seasonal-naive forecast (repeat last week), scored on the validation period: 25 weekly forecasts of 14 days for 1,200 product-store series.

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

## LightGBM forecast

One model covers all 1,200 series, using recent sales, same-weekday averages, last year's sales, price, events and SNAP days.

| Forecast | Daily WAPE | 14-day total WAPE | 14-day bias |
|---|---|---|---|
| Repeat last week | 69.1% | 29.4% | 0.0% |
| Average of last 28 days | 59.1% | 27.1% | -0.3% |
| **LightGBM** | **54.2%** | **23.3%** | **-3.1%** |

LightGBM forecasts about 3% too low overall. For intermittent products its daily error is no better than the 28-day average, but its 14-day total is (48.7% against 51.1%).

Settings were tuned on the last 26 weeks of training, not on validation. Prices, events and SNAP days for the next 14 days are treated as known in advance. Using only the last known price instead gives a 14-day WAPE of 23.5%.

## Safety stock policy

Each order brings stock up to the 14-day forecast plus safety stock. Safety stock comes from the forecast's actual errors in the last 26 weeks of training, with no normal distribution assumed. All products share one service level in this section.

Compared with the best days-of-stock rule (29 days):

| Policy | Fill rate | Average stock value | Lost sales | Total cost |
|---|---|---|---|---|
| 29 days of stock | 99.0% | $117,908 | $13,466 | $18,738 |
| 28-day average + safety stock, same fill rate | 99.0% | $120,281 | $11,005 | $18,295 |
| **LightGBM + safety stock, same fill rate** | **99.0%** | **$89,290** | **$10,328** | **$14,229** |
| **LightGBM + safety stock, same stock value** | **99.6%** | **$117,899** | **$4,091** | **$15,924** |
| LightGBM + safety stock, cheapest setting | 98.9% | $85,379 | $11,787 | $14,179 |

The stock saving comes from the better forecast: the same safety stock method with a simple 28-day average saves none.

At the same overall fill rate, LightGBM serves slow (98.4%) and intermittent (99.2%) products better than the rule, and fast products slightly worse (99.1% against 99.4%).

Safety stock covers slightly less than it promises at high service levels: asking for 99% covered 98.3% of 14-day periods. The policy has only been tested with the 7-day lead time.

## Budget optimisation

An integer program picks one of 19 service levels for each of the 1,200 product-store pairs. It minimises expected lost margin plus holding cost, while keeping expected stock within a budget. Expected costs come from training data only.

Total cost over the validation period, with all three policies holding the same simulated stock:

| Stock budget | Days of stock | One shared service level | Optimised levels | Optimiser saving vs shared level (95% interval) |
|---|---|---|---|---|
| $50,000 | $30,223 | $21,706 | $21,583 | $123 (-$86 to $347) |
| $60,000 | $25,209 | $17,125 | $17,045 | $80 (-$38 to $199) |
| $70,000 | $22,195 | $14,956 | $14,848 | $108 (-$41 to $287) |
| $80,000 | $20,478 | $14,243 | $14,145 | $99 ($38 to $162) |

**The optimiser saves less than 1% over one shared service level.** This is expected: every product is assumed to earn the same 30% margin, so each dollar of stock protects about the same profit wherever it goes.

To test when it would matter, a second scenario uses made-up margins of 20% for food, 35% for household and 45% for hobbies. The optimiser then saves 3.0% at the tightest budget ($625, interval $15 to $1,230), and nothing measurable at larger ones.

Above about $87,000, extra budget goes unused, because more stock would cost more to hold than it saves. Actual stock ran 2% to 7% over the planned budget, mainly because demand grew after the plan was made.

Full results are in `reports/optimiser_validation.csv`.

## Method

| Period | Dates | Use |
|---|---|---|
| Training | 2011-01-29 to 2015-05-24 | Selecting products, fitting and tuning models, sizing safety stock |
| Validation | 2015-05-25 to 2015-11-22 | Comparing policies |
| Test | 2015-11-23 to 2016-05-22 | Final evaluation, run once |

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
uv run python -m invopt.forecast
uv run python -m invopt.safety_stock
uv run python -m invopt.optimise
uv run python -m invopt.final_test --rehearse
uv run python -m invopt.export_dashboard  # needs the model saved by the final test
uv run pytest
```

To reproduce the final test, delete `reports/final_test_*.csv` and run `uv run python -m invopt.final_test --run-once`.
