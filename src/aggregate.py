"""Aggregation step: summary statistics by payment instrument and period.

Produces the kind of tables a payments-statistics team publishes:
- euro-area totals per instrument per period,
- period-on-period growth (vs previous half-year),
- year-on-year growth (vs same half-year of the previous year).

With semi-annual data, "one year earlier" means two periods earlier -
that is why the year-on-year computation uses a shift of 2.
"""

import pandas as pd


def aggregate_by_instrument(
    df: pd.DataFrame, value_col: str = "txn_count_millions"
) -> pd.DataFrame:
    """Sum a measure across countries, per (instrument, period).

    total_payments rows are excluded first, so components are not counted
    twice; the aggregate total can always be recomputed as the sum of the
    instrument columns.
    """
    components = df[df["instrument"] != "total_payments"]
    totals = (
        components.groupby(["instrument", "period"], as_index=False)[value_col]
        .sum()
        .round(2)
    )
    return totals


def add_growth_columns(
    totals: pd.DataFrame, value_col: str = "txn_count_millions"
) -> pd.DataFrame:
    """Add period-on-period and year-on-year growth rates (in percent).

    Growth is computed within each instrument, ordered by period. Period
    labels like '2020-H1' sort correctly as plain text, which keeps the
    code simple (no date parsing needed).
    """
    totals = totals.sort_values(["instrument", "period"]).copy()
    grouped = totals.groupby("instrument")[value_col]

    # Growth vs the previous half-year.
    totals["growth_pop_pct"] = (grouped.pct_change(1) * 100).round(2)
    # Growth vs the same half-year one year earlier (= 2 periods back).
    totals["growth_yoy_pct"] = (grouped.pct_change(2) * 100).round(2)
    return totals


def summary_table(df: pd.DataFrame, value_col: str = "txn_count_millions") -> pd.DataFrame:
    """One-call convenience: aggregate across countries, then add growth rates."""
    totals = aggregate_by_instrument(df, value_col)
    return add_growth_columns(totals, value_col)


def latest_period_snapshot(summary: pd.DataFrame) -> pd.DataFrame:
    """Return the summary rows for the most recent period only.

    Handy 'headline' table: latest level, latest period-on-period and
    year-on-year growth per instrument.
    """
    latest = summary["period"].max()  # text sort works: '2025-H2' is the max
    return summary[summary["period"] == latest].reset_index(drop=True)


if __name__ == "__main__":
    from ingest import load_raw, prepare_ecb_data

    data = prepare_ecb_data(load_raw())
    summary = summary_table(data)
    print(summary.tail(8))
    print("\nLatest period snapshot:")
    print(latest_period_snapshot(summary))
