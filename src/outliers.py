"""Outlier detection step: flag anomalous observations in the time series.

Method (and the reasoning behind it):

1. We do NOT apply outlier detection to the raw levels. Payment volumes
   trend upward over time, so on levels a z-score would mostly flag the
   most recent (highest) observations - the trend itself, not anomalies.

2. Instead we compute PERIOD-ON-PERIOD GROWTH RATES for each individual
   series (one series = one country x instrument combination). Growth
   rates are roughly stable around a small positive mean, so a sudden
   drop or spike stands out clearly.

3. On the growth rates we offer two simple, standard rules:
   - z-score: flag observations more than `threshold` standard deviations
     from the mean growth of that series (default 3.0, a common choice).
   - IQR: flag observations outside [Q1 - k*IQR, Q3 + k*IQR] (default
     k = 1.5, the classic boxplot rule). IQR is more robust because the
     mean and standard deviation are themselves distorted by big outliers.

Both are controlled by one threshold parameter, so sensitivity is easy to
tune and easy to explain.
"""

import numpy as np
import pandas as pd


def add_growth_rates(df: pd.DataFrame, value_col: str = "txn_count_millions") -> pd.DataFrame:
    """Add a period-on-period growth rate column for each individual series.

    The data must be sorted by period within each (country, instrument)
    group; pct_change() then compares each observation with the previous
    period of the SAME series. The first observation of each series has no
    previous period, so its growth rate is NaN (and is never flagged).
    """
    df = df.sort_values(["country", "instrument", "period"]).copy()
    df["growth_rate"] = (
        df.groupby(["country", "instrument"])[value_col].pct_change()
    )
    return df


def flag_outliers_zscore(values: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Return a boolean Series: True where |z-score| exceeds the threshold.

    z = (x - mean) / standard deviation. NaN inputs are never flagged.
    """
    mean = values.mean()
    std = values.std()
    if std == 0 or pd.isna(std):
        # A constant (or too short) series has no meaningful z-scores.
        return pd.Series(False, index=values.index)
    z_scores = (values - mean) / std
    return z_scores.abs() > threshold


def flag_outliers_iqr(values: pd.Series, k: float = 1.5) -> pd.Series:
    """Return a boolean Series: True where a value is outside the IQR fences.

    Fences: [Q1 - k*IQR, Q3 + k*IQR], with IQR = Q3 - Q1. This is the
    standard boxplot rule; it is robust because quartiles are barely
    affected by extreme values.
    """
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return (values < lower) | (values > upper)


def detect_outliers(
    df: pd.DataFrame,
    value_col: str = "txn_count_millions",
    method: str = "zscore",
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Flag anomalous observations, series by series.

    Parameters
    ----------
    df : long-format payments DataFrame (total_payments rows are excluded,
        because an anomaly in a component would be flagged twice otherwise).
    value_col : which measure to analyse.
    method : "zscore" or "iqr".
    threshold : the z-score cut-off, or the IQR multiplier k.

    Returns
    -------
    The input DataFrame plus two columns:
        growth_rate  - period-on-period growth of each series
        is_outlier   - True where the growth rate is anomalous
    """
    if method not in ("zscore", "iqr"):
        raise ValueError("method must be 'zscore' or 'iqr'")

    # Work on component instruments only.
    df = df[df["instrument"] != "total_payments"].copy()
    df = add_growth_rates(df, value_col)

    # Apply the chosen rule within each individual series. Looping over
    # groups is deliberate: it is slower than vectorised tricks but very
    # easy to read and debug.
    flags = []
    for _, group in df.groupby(["country", "instrument"]):
        if method == "zscore":
            group_flags = flag_outliers_zscore(group["growth_rate"], threshold)
        else:
            group_flags = flag_outliers_iqr(group["growth_rate"], threshold)
        flags.append(group_flags)

    df["is_outlier"] = pd.concat(flags).sort_index()
    # A NaN growth rate (first period of a series) is never an outlier.
    df.loc[df["growth_rate"].isna(), "is_outlier"] = False
    return df


def outlier_report(df_flagged: pd.DataFrame) -> pd.DataFrame:
    """Return a small table of the flagged observations, for easy review."""
    columns = [
        "period",
        "country",
        "instrument",
        "txn_count_millions",
        "growth_rate",
    ]
    report = df_flagged[df_flagged["is_outlier"]][columns].copy()
    report["growth_rate"] = (report["growth_rate"] * 100).round(1)
    report = report.rename(columns={"growth_rate": "growth_rate_pct"})
    return report.sort_values(["period", "country"]).reset_index(drop=True)


if __name__ == "__main__":
    from ingest import load_raw, prepare_ecb_data

    data = prepare_ecb_data(load_raw())
    flagged = detect_outliers(data, method="iqr", threshold=3.0)
    print(outlier_report(flagged))
