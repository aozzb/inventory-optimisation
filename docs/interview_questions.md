# Interview questions and short answers

Learn the reasoning, not the wording. All savings are **simulated**, so say that every time.

**Six numbers to remember**

| What | Value |
|---|---|
| Scope | 300 products × 4 stores = 1,200 product-store pairs |
| Main result | Same 99.2% fill rate with 23% less stock (95% interval 19% to 28%) |
| At the same stock value | 55% lower lost sales (42% to 68%) |
| 14-day forecast error (WAPE) | 22.9%, against 25.2% for a 28-day average and 29.0% for repeating last week |
| Simple rule to beat | Hold 29 days of stock |
| Final test | 26 weeks, run once, with the rules committed beforehand |

## The opener

**Tell me about this project.**
Stores must decide how much of each product to hold. Too little loses sales and too much ties up cash. I forecast demand for 1,200 product-store pairs, turned the forecasts into weekly orders, and tested those orders in a simulator. On 26 unseen weeks, my policy matched a 29-days-of-stock rule's 99.2% fill rate with 23% less stock.

**What was your most interesting finding?**
The forecast created the savings, not the optimiser. With equal margins, choosing a service level product by product gave no measurable gain over one shared level.

## Business questions

**What business problem does this solve?**
It balances two costs: holding stock and losing sales. It answers three questions: what to order, how much, and where money is being lost.

**Who would use it?**
Inventory planners for the weekly order levels, store or category managers for the diagnosis page, and finance for setting the stock budget.

**What does 23% less stock mean in money?**
Average stock fell from about $110,500 to $84,600, which frees about $26,000 of cash for these 300 products. Total simulated cost over 26 weeks fell from about $17,400 to $14,100.

**Is that saving real?**
No, it is simulated. Sales, prices and events are real. The 30% margin, 25% yearly holding cost and 7-day lead time are my assumptions. I would want a pilot before promising savings.

**Why did you choose those assumptions?**
They are round, plausible starting values, not Walmart's figures. On validation data I varied lead time from 3 to 14 days and holding cost from 15% to 35%. The best simple rule moved between 19 and 41 days, so a real business must use its own numbers.

**What is the difference between fill rate and service level?**
Fill rate is the share of demand served from stock. Service level here is the chance that stock lasts until the next delivery. A 98% service level gave a 99.2% fill rate, because most shortages are small.

**Why not aim for 100%?**
Each extra point costs more stock than the last. Past a certain point, holding the extra stock costs more than the sales it saves.

**How do you find the best service level?**
Compare the cost of being one unit short with the cost of one unit too many. Here a lost sale costs 30% of the price, and holding a unit for a week costs about 0.34% of it. That points to roughly 99%. In the simulation, costs were lowest at about 98%.

**Why compare with a days-of-stock rule?**
It is simple and easy to explain, so a business could realistically use it. I also made it a fair opponent by testing every value from 14 to 60 days and using the cheapest.

**Where are sales being lost?**
Only 231 of 1,200 product-store pairs lost any sales, and the 20 worst account for 52% of the value. So a planner should start with a short list, not every product.

**Did anything get worse?**
Yes. At the same overall fill rate, fast products dropped from 99.5% to 99.2%, while slow and intermittent products improved. A business that cares most about its best sellers could set a higher level for them.

**How would you roll this out?**
Run it alongside the current process without acting on it, then pilot it in a few stores against similar stores. Track fill rate, stock value and planner overrides, and expand only if the gain holds.

**What would you need from a real company?**
Actual stock levels, supplier lead times and how much they vary, margins by product, case sizes, minimum orders, shelf limits and spoilage.

**What about perishable food?**
Spoilage is not included, so the cost of holding food is understated. I would add shelf life and waste costs, which would lower the best stock level for fresh items.

## Data questions

**What data did you use?**
The M5 Walmart dataset: daily sales from January 2011 to May 2016, with prices, events and SNAP (food benefit) days. I used the four California stores.

**How did you pick the 300 products?**
A repeatable random sample of 100 fast, 100 slow and 100 intermittent sellers. I used only training data, so later results could not influence the choice.

**What is an intermittent product?**
One that sells on few days, with many zeros between. I measured the average gap between selling days. Under 1.32 is fast, 1.32 to 3.5 is slow, and 3.5 or more is intermittent. The 1.32 cut-off is standard; 3.5 was my choice.

**What is the biggest weakness in the data?**
It records sales, not demand. A zero could mean nobody wanted the product or the shelf was empty, so true demand is probably understated.

**Does your product selection cause bias?**
Yes. Products had to be on sale in all four stores for the whole last year of training. The results don't cover new or seasonal products.

**Why DuckDB?**
It runs SQL quickly on a laptop with no server. I reshaped the sales into about 23.7 million rows, one per product, store and day.

## Forecasting and machine learning questions

**Why LightGBM?**
It handles many features, non-linear effects and missing values, and trains quickly. One model for all products also lets slow sellers learn from similar ones.

**How does gradient boosting work?**
It builds small decision trees one after another. Each new tree corrects the errors left by the earlier ones, and a learning rate keeps each correction small.

**Why one model instead of 1,200?**
Many products have too little sales history to train on alone. One model shares patterns across them and is easier to maintain.

**Why use a Poisson objective?**
Sales are counts that cannot be negative, and their variation grows with volume. It also aims for the average, which is what ordering needs.

**Which features mattered most?**
Recent average sales. The 28-, 14- and 56-day averages made up about 80% of the model's total gain. Price, events and last year's sales helped much less.

**How did you split the data?**
By time, never randomly. Training ran to May 2015, validation covered the next 26 weeks, and the final test covered the 26 weeks after that.

**Why not normal cross-validation?**
Random splits would let the model learn from the future. I tested forecasts made week by week, each using only earlier data.

**How did you prevent data leakage?**
Every sales feature stops the day before the forecast. I also replaced all later sales with false values and confirmed the forecasts did not change. Tuning used only training data.

**You used future prices. Isn't that leakage?**
I assumed a retailer knows its prices and events two weeks ahead. To check, I used only the last known price instead. On validation, error moved from 23.3% to 23.5%, so it hardly matters.

**Why WAPE and not MAPE?**
MAPE divides by actual sales, so it breaks when sales are zero. WAPE divides total error by total sales.

**Is WAPE always a good measure?**
No. For intermittent products, always predicting zero scores 100%, which beats some real forecasts but is useless for ordering. That is why I also looked at bias, 14-day totals and the cost of the resulting orders.

**Why focus on the 14-day total?**
An order must last through the 7-day lead time plus the 7 days until the next order arrives. Errors on single days matter less than the total.

**Where does the model fail?**
On intermittent products, its daily error was slightly worse than a 28-day average (120.4% against 118.9%), although its 14-day total was better. It also forecast about 1.6% too low overall in the final test.

**How did you tune it?**
I compared 16 combinations of objective, tree size and number of trees on the last 26 weeks of training. I picked the one with the best error on 14-day totals.

**Would deep learning be better?**
Possibly, with more products and data. I would try it only if it lowered inventory cost, not just forecast error, because it is harder to run and explain.

## Inventory and optimisation questions

**How do you set the order quantity?**
Every Monday, order enough to bring stock on hand plus stock on order up to a target. The target is the 14-day forecast plus safety stock.

**How did you calculate safety stock?**
From the model's real past errors on data it had not seen. I scaled them for each product, grouped them by product type, and took the percentile for the chosen service level.

**Why not use the usual z-score formula?**
It assumes errors follow a normal curve. Slow products have many zeros and occasional spikes, so real errors fit better.

**Was the safety stock accurate?**
Close, but slightly short at the top. In the final test, asking for 95% coverage gave 94.6%, and asking for 99% gave 98.6%.

**How does the simulator work?**
Each day, deliveries arrive, orders are placed if it is Monday, and demand is served from stock. Unmet demand is a lost sale. It starts 8 weeks early so that starting stock does not affect the scores.

**How do you know the simulator is correct?**
I wrote a second, slower version that follows one product at a time. Both gave the same results on random data and on the real data.

**What does the optimiser do?**
It is an integer program. For each product-store pair it picks one of 19 service levels, to minimise expected lost margin plus holding cost within a total stock budget.

**Why didn't the optimiser help?**
Every product had the same assumed margin, so each dollar of stock protected about the same profit anywhere. One shared service level was already close to the best answer.

**When would it help?**
When margins differ and the budget is tight. With made-up margins of 20% to 45%, it saved 4.9% at the smallest budget in the final test, and nothing measurable at larger ones.

**So why keep it in the project?**
It answered a real question: is the extra complexity worth it? Here it wasn't, so I would use the simpler policy until real margins show otherwise.

## Testing and engineering questions

**How do you know the result isn't luck?**
The final test used 26 weeks I had not touched, and its 23% was close to the 24% on validation. The 95% interval, from resampling products, was 19% to 28%. It is still only one 26-week period in four stores.

**Why write the test rules first?**
So I could not change settings after seeing the answer. The commit with the rules comes before the commit with the results.

**What would you do if the test had failed?**
Report it and explain why. Tuning until it passed would have turned the test into another validation set.

**Why does the dashboard use saved files?**
It loads quickly, needs no model on the server, and avoids publishing the raw dataset. The downside is that it shows a fixed period, not live data.

**How would you put this into production?**
Load new sales daily, create forecasts and orders weekly, and retrain on a schedule. I would monitor bias, error and fill rate, and fall back to the simple rule if something breaks.

**What was the hardest bug or mistake?**
My first optimiser run used about 16% more stock than its budget. Part of the cause was stock left over when forecasts fell. I measured that effect on earlier data and corrected for it, which cut the overshoot to between 2% and 7% on validation.

**What would you improve next?**
Use real margins and lead times, add spoilage, handle new products, and estimate the demand hidden by empty shelves.

**Did you use AI tools?**
Answer this truthfully. Say what the tools did, which decisions were yours, and how you checked the work. Be ready to open any file and explain it.

## Questions to ask the interviewer

- How do you set stock levels today, and where does that go wrong?
- Do you measure lost sales, or only recorded sales?
- Who can override a system's order, and how often do they?
