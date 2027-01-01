# Final test rules

Written and committed before the test period (2015-11-23 to 2016-05-22) was used. The test is run once. Whatever it shows is reported, and nothing is tuned afterwards.

## Fixed settings

| Item | Setting | Source |
|---|---|---|
| Products | The same 300 products in 4 stores | Chosen from training data |
| Simple rule | 29 days of stock | Cheapest on validation |
| Forecast model | LightGBM, Poisson, 127 leaves, 400 rounds | Tuned inside training |
| LightGBM policy | One shared service level of 98.5% | Matched the 29-day rule's fill rate on validation |
| Optimiser | 19 service levels; budgets of $50,000, $60,000, $70,000 and $80,000 | As on validation |
| Costs | 30% margin, 25% yearly holding cost, 7-day lead time, weekly orders | Project assumptions |

## Procedure

The test repeats the validation procedure, moved 26 weeks later:

- The model is retrained once, with the same settings, on the two years ending 2015-11-22. It is not retrained during the test.
- Safety stock uses forecast errors from the validation period, made by the model that had not seen it.
- Every order uses only sales from before the order date. Prices, events and SNAP days for the next 14 days count as known in advance.
- If a product is not on sale on some days, those days have no demand and are left out of forecast accuracy. Any stock left over still costs money to hold, valued at its last price.

## Main result

**How much less stock does LightGBM with one shared service level need to match the 29-day rule's fill rate?** On validation this was 24%.

The service level is solved on the test data to match the fill rate exactly, as on validation. A 95% interval comes from resampling products.

## Other results, always reported

1. Both policies at their fixed settings (29 days and 98.5%), with no matching: fill rate, stock, lost sales and total cost.
2. Lost sales when LightGBM holds the same stock value as the 29-day rule.
3. Forecast accuracy against repeating last week and the 28-day average.
4. The optimiser against one shared service level at each budget. Less than a 1% saving is expected with equal margins.
