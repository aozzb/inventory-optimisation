"""LightGBM demand forecast.

uv run python -m invopt.forecast --tune   compare settings inside training data
uv run python -m invopt.forecast          train, save and score the chosen model
"""

import sys
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

from invopt import config
from invopt.baseline import score_forecast, seasonal_naive
from invopt.features import (
    CATEGORICAL, Panel, build_features, load_model_panel, origins_between, targets,
)
from invopt.metrics import bias, seasonal_scale, wape

# Chosen with --tune; see reports/lightgbm_tuning.csv.
OBJECTIVE = {"objective": "poisson"}
NUM_LEAVES = 127
ROUNDS = 400


def fit(panel: Panel, train_end, objective: dict, num_leaves: int, rounds: int) -> lgb.Booster:
    """Train one model for all products on the two years ending at `train_end`."""
    last = panel.dates.get_loc(pd.Timestamp(train_end)) - config.HORIZON_DAYS + 1
    origins = list(range(last, last - 7 * config.TRAIN_ORIGINS, -7))[::-1]
    x, y = build_features(panel, origins), targets(panel, origins).ravel()
    known = ~np.isnan(y)
    data = lgb.Dataset(x[known], y[known], categorical_feature=CATEGORICAL)
    params = {
        **objective, "num_leaves": num_leaves, "learning_rate": 0.05, "min_data_in_leaf": 200,
        "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1, "max_bin": 127,
        "seed": config.RANDOM_SEED, "deterministic": True, "force_row_wise": True, "verbose": -1,
    }
    return lgb.train(params, data, num_boost_round=rounds)


def predict(model: lgb.Booster, panel: Panel, origins: list[int], rounds: int | None = None) -> np.ndarray:
    flat = model.predict(build_features(panel, origins), num_iteration=rounds)
    return flat.reshape(len(origins), config.HORIZON_DAYS, -1)


def train_and_save(panel: Panel) -> dict[str, lgb.Booster]:
    """`early` has not seen the calibration period; `final` uses all training data."""
    models = {}
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, end in (("early", config.CALIB_START - timedelta(1)), ("final", config.TRAIN_END)):
        models[name] = fit(panel, end, OBJECTIVE, NUM_LEAVES, ROUNDS)
        models[name].save_model(config.MODELS_DIR / f"{name}.txt")
    return models


def load_models() -> dict[str, lgb.Booster]:
    paths = {name: config.MODELS_DIR / f"{name}.txt" for name in ("early", "final")}
    if not all(p.exists() for p in paths.values()):
        raise SystemExit("No saved models. Run: uv run python -m invopt.forecast")
    return {name: lgb.Booster(model_file=p) for name, p in paths.items()}


def recent_average(panel: Panel, origins: list[int], days: int = 28) -> np.ndarray:
    """Flat forecast: the average of the last 28 days, as the days-of-stock rule uses."""
    means = np.stack([panel.units[o - days : o].mean(axis=0) for o in origins])
    return np.repeat(means[:, None, :], config.HORIZON_DAYS, axis=1)


def poisson_deviance(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Rewards getting the average right, unlike WAPE, which favours low forecasts."""
    f = np.maximum(forecast, 1e-6)
    log_term = np.where(actual > 0, actual * np.log(np.maximum(actual, 1e-9) / f), 0)
    return float(2 * np.nanmean(log_term - actual + f))


def tune(panel: Panel) -> pd.DataFrame:
    """Train on data before the calibration period, then compare settings on it."""
    origins = origins_between(panel, config.CALIB_START, config.TRAIN_END)
    actual = targets(panel, origins).sum(axis=1)
    rows = []
    for name, objective in (
        ("poisson", {"objective": "poisson"}),
        ("tweedie_1.2", {"objective": "tweedie", "tweedie_variance_power": 1.2}),
    ):
        for leaves in (31, 127):
            model = fit(panel, config.CALIB_START - timedelta(1), objective, leaves, 400)
            for rounds in (100, 200, 300, 400):
                total = predict(model, panel, origins, rounds).sum(axis=1)
                rows.append({
                    "objective": name, "num_leaves": leaves, "rounds": rounds,
                    "total_14d_deviance": poisson_deviance(actual, total),
                    "total_14d_wape": wape(actual, total), "total_14d_bias": bias(actual, total),
                })
    return pd.DataFrame(rows).sort_values("total_14d_deviance")


def main() -> None:
    panel = load_model_panel()
    if "--tune" in sys.argv:
        result, name = tune(panel), "lightgbm_tuning"
    else:
        origins = origins_between(panel, config.VALID_START, config.VALID_END)
        model = train_and_save(panel)["final"]
        actual = targets(panel, origins)
        scale = seasonal_scale(panel.demand[panel.dates <= pd.Timestamp(config.TRAIN_END)])
        forecasts = {
            "seasonal_naive": np.stack(
                [seasonal_naive(panel.units[:o], config.HORIZON_DAYS) for o in origins]
            ),
            "recent_average": recent_average(panel, origins),
            "lightgbm": predict(model, panel, origins),
        }
        result = pd.concat(
            [score_forecast(actual, f, scale, panel.types).assign(model=k) for k, f in forecasts.items()]
        )
        result.insert(0, "model", result.pop("model"))
        name = "forecast_validation"
        gain = pd.Series(model.feature_importance("gain"), model.feature_name())
        print((gain / gain.sum()).sort_values(ascending=False).head(12).round(3).to_string(), "\n")
    result.to_csv(
        config.REPORTS_DIR / f"{name}.csv", index=False, float_format="%.4f", lineterminator="\n"
    )
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
