"""Forecasts with strictly earlier demand and known calendar features."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .data import WeeklyDemand

MODELS = ("last_week", "trailing_mean", "ridge", "boosting")
MIN_HISTORY = 8


def features(data: WeeklyDemand, t: int) -> np.ndarray:
    """One row per day/segment. Only the target week's calendar is visible."""
    if t < MIN_HISTORY or t >= len(data.dates):
        raise ValueError("origin outside available feature calendar")
    past = data.demand[:t]
    dates = pd.date_range(data.dates[t], periods=7, freq="D")
    # Calendar fields are known before the allocation. No realized weather.
    day_of_year = np.array([d.dayofyear for d in dates])
    day_angle = 2 * np.pi * day_of_year / 365.25
    slot = np.eye(14)
    cal = np.column_stack([np.repeat(np.sin(day_angle), 2),
                           np.repeat(np.cos(day_angle), 2),
                           np.repeat(data.holidays[t], 2),
                           np.full(14, t / 52.0)])
    stats = np.column_stack([past[-1], past[-2], past[-4], past[-8],
                             past[-4:].mean(axis=0), past[-8:].mean(axis=0),
                             past[-8:].std(axis=0),
                             past[-1] - past[-2]])
    return np.column_stack([slot, cal, stats])


def training_rows(data: WeeklyDemand, t: int):
    if t <= MIN_HISTORY:
        raise ValueError("insufficient historical labels")
    origins = range(MIN_HISTORY, t)
    return np.concatenate([features(data, j) for j in origins]), data.demand[MIN_HISTORY:t].ravel()


def predict_all(data: WeeklyDemand, t: int) -> dict[str, np.ndarray]:
    X, y = training_rows(data, t)
    x = features(data, t)
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=15.0)),
        "boosting": HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15,
                      learning_rate=0.08, min_samples_leaf=20, l2_regularization=2.0,
                      random_state=42),
    }
    out = {"last_week": data.demand[t-1].copy(),
           "trailing_mean": data.demand[t-4:t].mean(axis=0)}
    for name, model in models.items():
        out[name] = np.maximum(model.fit(X, y).predict(x), 0.)
    return out


@dataclass(frozen=True)
class ForecastRecord:
    origin: int
    points: dict[str, np.ndarray]
    scenarios: np.ndarray  # joint residual scenarios from earlier forecast origins
    scenario_origins: tuple[int, ...]


def rolling_forecasts(data: WeeklyDemand, start: int, stop: int, residual_window: int = 20):
    """Prequential residuals: a prediction is made before its label is observed.

    Later test outcomes can be used after their week has elapsed (online backtest).
    There is no fit on the current/future week's targets.
    """
    if not (MIN_HISTORY + 4 <= start < stop <= len(data.dates)) or residual_window < 2:
        raise ValueError("invalid rolling forecast window")
    history: list[tuple[int, np.ndarray]] = []
    for t in range(start, stop):
        points = predict_all(data, t)
        available = history[-residual_window:]
        if available:
            scenarios = np.maximum(points["ridge"] + np.stack([r for _, r in available]), 0.)
            yield ForecastRecord(t, points, scenarios, tuple(j for j, _ in available))
        # The outcome is added only after emitting this origin.
        history.append((t, data.demand[t] - points["ridge"]))
