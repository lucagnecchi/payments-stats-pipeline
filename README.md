# Payments Statistics Mini-Pipeline

A small, fully reproducible end-to-end pipeline for producing payments
statistics in Python: **ingest → validate → detect outliers → aggregate →
dashboard**. Built as a portfolio project mirroring the core tasks of a
statistical production team (data validation, outlier detection,
compilation of aggregates and growth rates, statistical dashboards).

The pipeline runs on **real ECB Payments Statistics**, and its consistency
checks surfaced a genuine, documented finding (see below).

## Data

Public ECB Payments Statistics from the
[ECB Data Portal](https://data.ecb.europa.eu), dataset `PAY` — euro area
(U2), semi-annual, 2022-H1 to 2025-H2, all published payment instruments
in number (PN) and value (EUR), fetched from the portal's REST API with
series key `PAY.H.U2.W0..1._Z.N.`.

A raw extract is committed in `data/ecb_pay_raw.csv`, so the project runs
**offline, on a frozen vintage of the data** — results are reproducible
even if the API is unavailable or the dataset is revised. Re-download the
latest data at any time with `load_raw(refresh=True)`.


## Methodology (short version)

- **Ingest** maps the source data onto one internal 5-column format in a
  single place (`prepare_ecb_data`), so all downstream steps are
  independent of the source layout: instruments and units are filtered,
  values rescaled by `UNIT_MULT`, and counts (PN) and values (EUR) —
  published as separate rows — are pivoted side by side.
- **Validation** reports (never silently fixes): missing values, column
  types, duplicated keys, negative values, and internal consistency of
  reported totals vs the sum of their components — a classic check in
  official statistics, and the one that produced the finding above.
- **Outlier detection** works on **period-on-period growth rates** per
  individual series, not on raw levels, because levels trend upward and
  a z-score on levels would flag the trend itself. Two standard rules
  are available, both threshold-controlled: z-score (default cut-off
  3.0) and the IQR / boxplot rule (recommended, default k = 3), which
  is robust because quartiles are barely affected by the outliers
  themselves. Known limitation: with 8 semi-annual periods per series
  and seasonal half-yearly growth, flags are sparse by construction;
  with longer series, year-on-year growth (`pct_change(2)`) would
  remove seasonality before flagging.
- **Aggregation** compiles euro-area totals per instrument and period,
  with period-on-period and year-on-year growth (with semi-annual data,
  year-on-year = 2 periods back).
- **Dashboard**: one Plotly chart of the aggregate trends with flagged
  outliers marked as red X, exportable to standalone HTML.

## Install and run

```bash
pip install -r requirements.txt

# Run the full pipeline from the command line:
cd src
python dashboard.py          # writes dashboard.html

# Or open the demo notebook (recommended):
jupyter notebook notebooks/demo_pipeline.ipynb
```

Each module in `src/` also runs standalone (`python validate.py`, etc.)
and prints a small self-demonstration on the committed extract.

## Project structure

```
payments-stats-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── ecb_pay_raw.csv       # frozen raw ECB extract (offline default)
├── notebooks/
│   └── demo_pipeline.ipynb   # full pipeline end-to-end, with outputs
└── src/
    ├── ingest.py             # API fetch / cached extract + prepare_ecb_data
    ├── validate.py           # data-quality checks + printed report
    ├── outliers.py           # z-score & IQR on growth rates
    ├── aggregate.py          # totals and growth rates per instrument
    └── dashboard.py          # Plotly chart with outliers highlighted
```

## Reproducing the pipeline

1. `raw = load_raw()` loads the committed extract (or re-downloads it
   from the ECB Data Portal REST API with `refresh=True`; the
   trailing/empty positions in the series key are wildcards).
2. `df = prepare_ecb_data(raw)` produces the standard 5-column table:
   `period, country, instrument, txn_count_millions, txn_value_eur_bn`.
3. Everything downstream (validation, outliers, aggregation, dashboard)
   runs unchanged on `df`.

## Requirements

Python 3.10+ and the packages in `requirements.txt`
(pandas, numpy, plotly, requests, jupyter).