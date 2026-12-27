from typing import Optional
import numpy as np
import pandas as pd


def compute_rest_features(
    team_dates: np.ndarray, target_date: str
) -> tuple[float, int, int]:
    """
    Given sorted YYYYMMDD dates a team played, returns (rest_days, is_b2b, games_last_7d)
    strictly before target_date.
    """
    end_idx = int(np.searchsorted(team_dates, target_date, side="left"))
    if end_idx <= 0:
        return 3.0, 0, 0

    cur_ts = pd.Timestamp(target_date)
    prev_ts = pd.Timestamp(str(team_dates[end_idx - 1]))
    rest_days = float(max(0, (cur_ts - prev_ts).days - 1))
    is_b2b = 1 if rest_days == 0 else 0

    cutoff = (cur_ts - pd.Timedelta(days=7)).strftime("%Y%m%d")
    start_idx = int(np.searchsorted(team_dates[:end_idx], cutoff, side="left"))
    games_last_7d = end_idx - start_idx
    return min(rest_days, 10.0), is_b2b, games_last_7d
