"""Chronological data contracts and fixed Monday–Sunday windows."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

SEGMENTS = ("casual", "registered")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
SLOTS = tuple(f"{day}-{segment}" for day in DAYS for segment in SEGMENTS)

@dataclass(frozen=True)
class WeeklyDemand:
    dates: pd.DatetimeIndex
    counts: np.ndarray  # [week, day, segment], original rentals
    holidays: np.ndarray  # known calendar [week, day]
    unit: float = 100.0

    @property
    def demand(self):
        return self.counts.reshape(-1, 14) / self.unit


def load_weekly(path: str | Path, unit: float = 100.0) -> WeeklyDemand:
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("unit must be positive and finite")
    df = pd.read_csv(path, parse_dates=["date"])
    if set(df.columns) != {"date", "casual", "registered", "holiday"}:
        raise ValueError("expected date, casual, registered, holiday")
    if df.empty or df.isna().any().any() or df.date.duplicated().any():
        raise ValueError("missing or duplicated observations")
    df = df.sort_values("date").reset_index(drop=True)
    if not (df.date.diff().iloc[1:] == pd.Timedelta(days=1)).all():
        raise ValueError("expected a complete daily calendar")
    a = df[list(SEGMENTS)].to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a < 0).any() or not np.equal(a, np.floor(a)).all():
        raise ValueError("rental counts must be nonnegative integers")
    if not df.holiday.isin([0, 1]).all():
        raise ValueError("holiday must be binary")
    start = int((7 - df.date.iloc[0].weekday()) % 7)
    end = start + ((len(df) - start) // 7) * 7
    if end <= start:
        raise ValueError("no complete weeks")
    return WeeklyDemand(pd.DatetimeIndex(df.date.iloc[start:end:7]),
                        a[start:end].reshape(-1, 7, 2),
                        df.holiday.to_numpy()[start:end].reshape(-1, 7), unit)
