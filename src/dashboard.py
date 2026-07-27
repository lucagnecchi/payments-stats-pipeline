"""Dashboard step: a simple Plotly chart of trends with outliers highlighted.

One figure, two ingredients:
- lines: euro-area total per instrument over time (from the aggregate step),
- red X markers: the individual observations flagged as outliers (from the
  outlier step), drawn at the aggregate level of their instrument so both
  layers share the same scale.

We use plotly.graph_objects (not plotly.express) because adding a second
layer of markers on top of lines is more explicit and easier to control.
"""

import pandas as pd
import plotly.graph_objects as go


def build_dashboard(
    summary: pd.DataFrame,
    flagged: pd.DataFrame,
    value_col: str = "txn_count_millions",
) -> go.Figure:
    """Build the trends chart with outliers highlighted.

    Parameters
    ----------
    summary : output of aggregate.summary_table() - one row per
        (instrument, period) with the euro-area total.
    flagged : output of outliers.detect_outliers() - country-level rows
        with an is_outlier column.
    value_col : the measure being plotted.

    Returns
    -------
    A Plotly Figure (show it in a notebook with fig.show(), or save it
    with save_dashboard()).
    """
    fig = go.Figure()

    # One line per instrument.
    for instrument in summary["instrument"].unique():
        series = summary[summary["instrument"] == instrument]
        fig.add_trace(
            go.Scatter(
                x=series["period"],
                y=series[value_col],
                mode="lines+markers",
                name=instrument,
            )
        )

    # Red X markers where an outlier was detected. The outlier flags are at
    # country level, so we mark the (instrument, period) point on the
    # aggregate line and say which country triggered it in the hover text.
    outlier_rows = flagged[flagged["is_outlier"]]
    if len(outlier_rows) > 0:
        marks = outlier_rows.merge(
            summary[["instrument", "period", value_col]],
            on=["instrument", "period"],
            suffixes=("_country", ""),
        )
        hover_text = (
            "Outlier: " + marks["country"]
            + ", " + marks["instrument"]
            + ", " + marks["period"]
            + "<br>growth: " + (marks["growth_rate"] * 100).round(1).astype(str) + "%"
        )
        fig.add_trace(
            go.Scatter(
                x=marks["period"],
                y=marks[value_col],
                mode="markers",
                name="outlier detected",
                marker=dict(symbol="x", size=14, color="red"),
                text=hover_text,
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title="Payments by instrument (euro-area total)",
        xaxis_title="Period",
        yaxis_title="Transactions (millions)",
        legend_title="Instrument",
        template="plotly_white",
    )
    return fig


def save_dashboard(fig: go.Figure, path: str = "dashboard.html") -> None:
    """Save the figure as a standalone HTML file you can open in a browser."""
    fig.write_html(path)
    print(f"Dashboard saved to {path}")


if __name__ == "__main__":
    from ingest import load_raw, prepare_ecb_data
    from validate import clean_data
    from outliers import detect_outliers
    from aggregate import summary_table

    data = clean_data(prepare_ecb_data(load_raw()))
    flagged = detect_outliers(data, method="iqr", threshold=3.0)
    summary = summary_table(data)
    figure = build_dashboard(summary, flagged)
    save_dashboard(figure, "dashboard.html")
