"""Validation step: basic data-quality checks with a printed report.

Each check is a small, separate function that returns a DataFrame of
problem rows (empty = no problem). run_validation() runs them all and
prints a human-readable report.

Why this design: in statistical production you rarely want validation to
crash the pipeline - you want a clear report of what is wrong so a
statistician can decide what to do. So the checks REPORT issues, they do
not silently fix them or raise exceptions.
"""

import pandas as pd

# Columns that must never be missing for a row to be usable.
KEY_COLUMNS = ["period", "country", "instrument"]

# Numeric measure columns.
VALUE_COLUMNS = ["txn_count_millions", "txn_value_eur_bn"]

# Tolerance (in the data's own units) when comparing reported totals with
# recomputed totals. A small tolerance absorbs rounding differences.
TOTALS_TOLERANCE = 0.5


def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows that have a missing value in any key or measure column."""
    columns_to_check = KEY_COLUMNS + VALUE_COLUMNS
    mask = df[columns_to_check].isna().any(axis=1)
    return df[mask]


def check_types(df: pd.DataFrame) -> list[str]:
    """Return a list of messages about columns with an unexpected type.

    We expect the measure columns to be numeric. If a CSV contains e.g. a
    stray text value, pandas silently loads the whole column as text - this
    check catches that early.
    """
    problems = []
    for col in VALUE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"Column '{col}' is not numeric (dtype: {df[col].dtype})")
    return problems


def check_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows that share the same (period, country, instrument) key.

    In this dataset one key must identify exactly one observation, so any
    duplicated key means the same record was reported twice.
    keep=False marks ALL copies, so the report shows the full group.
    """
    mask = df.duplicated(subset=KEY_COLUMNS, keep=False)
    return df[mask].sort_values(KEY_COLUMNS)


def check_negative_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with a negative count or value.

    Transaction counts and values cannot be negative, so any negative
    number is a data error by definition.
    """
    mask = (df[VALUE_COLUMNS] < 0).any(axis=1)
    return df[mask]


def check_totals_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Check that each reported 'total_payments' equals the sum of instruments.

    For every (period, country) we recompute the total from the component
    instruments and compare it with the reported total row. Rows where the
    difference exceeds TOTALS_TOLERANCE are returned.

    This mirrors a classic check in official statistics: aggregates must
    be internally consistent with their breakdowns.
    """
    components = df[df["instrument"] != "total_payments"]
    reported = df[df["instrument"] == "total_payments"]

    # Recompute totals from the components.
    recomputed = components.groupby(["period", "country"], as_index=False)[
        VALUE_COLUMNS
    ].sum()

    # Put reported and recomputed side by side.
    merged = reported.merge(
        recomputed,
        on=["period", "country"],
        suffixes=("_reported", "_recomputed"),
    )

    # Absolute differences for both measures.
    diff_count = (
        merged["txn_count_millions_reported"] - merged["txn_count_millions_recomputed"]
    ).abs()
    diff_value = (
        merged["txn_value_eur_bn_reported"] - merged["txn_value_eur_bn_recomputed"]
    ).abs()

    mask = (diff_count > TOTALS_TOLERANCE) | (diff_value > TOTALS_TOLERANCE)
    problem_rows = merged[mask].copy()
    problem_rows["count_difference"] = diff_count[mask].round(2)
    return problem_rows


def run_validation(df: pd.DataFrame) -> dict:
    """Run all checks and print a clear validation report.

    Returns a dictionary with the results of each check, so the caller can
    also inspect the problem rows programmatically (e.g. in the notebook).
    """
    results = {
        "missing_values": check_missing_values(df),
        "type_problems": check_types(df),
        "duplicates": check_duplicates(df),
        "negative_values": check_negative_values(df),
        "totals_inconsistencies": check_totals_consistency(df),
    }

    print("=" * 60)
    print("DATA VALIDATION REPORT")
    print("=" * 60)
    print(f"Rows checked: {len(df)}")
    print("-" * 60)

    n_missing = len(results["missing_values"])
    print(f"[{'FAIL' if n_missing else 'OK'}] Missing values: {n_missing} row(s)")

    n_types = len(results["type_problems"])
    print(f"[{'FAIL' if n_types else 'OK'}] Column types: {n_types} problem(s)")
    for message in results["type_problems"]:
        print(f"       - {message}")

    n_dups = len(results["duplicates"])
    print(f"[{'FAIL' if n_dups else 'OK'}] Duplicated keys: {n_dups} row(s)")

    n_neg = len(results["negative_values"])
    print(f"[{'FAIL' if n_neg else 'OK'}] Negative values: {n_neg} row(s)")

    n_tot = len(results["totals_inconsistencies"])
    print(f"[{'FAIL' if n_tot else 'OK'}] Totals consistency: {n_tot} mismatch(es)")

    print("-" * 60)
    total_issues = n_missing + n_types + n_dups + n_neg + n_tot
    if total_issues == 0:
        print("RESULT: all checks passed.")
    else:
        print(f"RESULT: {total_issues} issue(s) found - see details above/below.")
    print("=" * 60)

    return results


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply minimal, transparent fixes so the pipeline can continue.

    We only fix what is unambiguous:
    - drop exact duplicate rows (keeping the first occurrence),
    - drop rows with missing measures (documented loss, not silent filling).
    Anything judgemental (like the totals mismatch) is left for a human -
    in real production that would trigger a query to the reporting agent.
    """
    before = len(df)
    df = df.drop_duplicates(subset=KEY_COLUMNS, keep="first")
    df = df.dropna(subset=VALUE_COLUMNS)
    after = len(df)
    print(f"clean_data: removed {before - after} row(s) ({before} -> {after}).")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    from ingest import load_raw, prepare_ecb_data

    data = prepare_ecb_data(load_raw())
    run_validation(data)
    clean_data(data)
