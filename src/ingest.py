"""Ingest step: load payments data into a pandas DataFrame.

Three ways to get data, from simplest to most realistic:
1. load_csv(path)      -> a CSV file from the ECB Data Portal 
3. fetch_ecb_data(key) -> live download from the ECB Data Portal API

"""
import io
import os
import pandas as pd
import requests

# Path of the committed raw ECB extract, used as offline fallback.
CACHED_RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ecb_pay_raw.csv")


def load_raw(refresh: bool = False) -> pd.DataFrame:
    """Load the raw ECB extract: from the API if refresh=True, else from
    the committed CSV cache.

    The cache makes the project reproducible offline and freezes the
    exact vintage of the data the results were produced on.
    """
    if refresh:
        raw = fetch_ecb_data("PAY", "H.U2.W0..1._Z.N.")
        raw.to_csv(CACHED_RAW_PATH, index=False)
        return raw
    return pd.read_csv(CACHED_RAW_PATH)

# Columns every downstream step expects
EXPECTED_COLUMNS = [
    "period",
    "country",
    "instrument",
    "txn_count_millions",
    "txn_value_eur_bn",
]

# Base URL of the ECB Data Portal REST API (SDMX 2.1).
ECB_API_URL = "https://data-api.ecb.europa.eu/service/data"


def load_csv(path: str) -> pd.DataFrame:
    """Load a payments dataset from a local CSV file.

    Use this after downloading a CSV export from data.ecb.europa.eu.
    The function only reads the file; any renaming of ECB column names to
    our standard columns should be done right after, in one place.
    """
    df = pd.read_csv(path)
    return df


def fetch_ecb_data(flow: str, series_key: str, timeout: int = 30) -> pd.DataFrame:
    """Download one or more series from the ECB Data Portal API as a DataFrame.

    Parameters
    ----------
    flow : the dataset identifier, e.g. "PAY" for payments statistics.
    series_key : the dotted series key from the portal. On any series page
        of data.ecb.europa.eu you can copy the key and split it as
        FLOW.KEY (everything after the first dot is the key). Wildcards
        are allowed by leaving a dimension empty, e.g. "H.U2.....".
    timeout : seconds to wait before giving up on the request.

    Returns
    -------
    """
    url = f"{ECB_API_URL}/{flow}/{series_key}"
    response = requests.get(url, params={"format": "csvdata"}, timeout=timeout)
    response.raise_for_status()  # stop with a clear error if the request failed
    df = pd.read_csv(io.StringIO(response.text))
    return df


def check_expected_columns(df: pd.DataFrame) -> bool:
    """Return True if the DataFrame has all columns the pipeline needs.

    A tiny gate-keeping helper used at the start of the pipeline: it is
    much better to fail loudly at ingest time than to get confusing errors
    three steps later.
    """
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        print(f"ERROR: missing expected columns: {missing}")
        return False
    return True


def prepare_ecb_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Reshape the ECB csvdata layout (dataset PAY) into the pipeline's
    standard 5-column format.

    In the ECB layout, one row = one measure of one observation: the same
    (period, area, instrument) cell arrives as separate rows for counts,
    values, and derived indicators, distinguished by UNIT_MEASURE. The
    pipeline expects one row = one complete observation, with counts and
    values side by side. This function is the only place where the source
    format is known; everything downstream works on the standard columns.
    """
    df = raw.copy()

    # 1. Instrument codes to keep, mapped to readable names. TOTL1 becomes
    #    "total_payments" so the totals-consistency check recognises it.
    #    All published components are kept, so the check compares the total
    #    against the COMPLETE sum. CW1 (cash withdrawals) is excluded on
    #    purpose: withdrawals are not payments and are not part of TOTL1
    #    (verified: TOTL = TOTL1 + CW1 holds exactly).
    instrument_names = {
        "TOTL1": "total_payments",
        "CT0":  "credit_transfers",
        "DD":   "direct_debits",
        "CP0":  "card_payments",
        "EMP0": "e_money",
        "CHQ":  "cheques",
        "MREM": "money_remittances",
        "SER":  "other_services",
    }
    df = df[df["TYP_TRNSCTN"].isin(instrument_names.keys())]

    # 2. Keep only counts (PN) and values (EUR). This drops the derived
    #    indicators - shares of total (_R_TT), per capita (_R_POP) and
    #    average values (_R_PNT) - which are the same series in different
    #    units and would otherwise become extra columns in the pivot.
    df = df[df["UNIT_MEASURE"].isin(["PN", "EUR"])]

    # 3. Rescale to plain units before pivoting: UNIT_MULT is the power
    #    of ten of the publication unit (e.g. 6 = "figures in millions"),
    #    and PN and EUR come with different multipliers.
    df["obs_scaled"] = df["OBS_VALUE"] * (10.0 ** df["UNIT_MULT"])

    # 4. Counts and values sit on separate rows: pivot UNIT_MEASURE into
    #    columns, so each (period, area, instrument) becomes one row with
    #    a PN column and an EUR column.
    wide = df.pivot_table(
        index=["TIME_PERIOD", "REF_AREA", "TYP_TRNSCTN"],
        columns="UNIT_MEASURE",
        values="obs_scaled",
    ).reset_index()
    wide.columns.name = None  # drop the leftover "UNIT_MEASURE" axis label

    # 5. Rename to the pipeline's standard columns and rescale to the
    #    pipeline's units (millions of transactions, EUR billions).
    wide = wide.rename(columns={
        "TIME_PERIOD": "period",
        "REF_AREA": "country",
        "TYP_TRNSCTN": "instrument",
        "PN": "txn_count_millions",
        "EUR": "txn_value_eur_bn",
    })
    wide["txn_count_millions"] = wide["txn_count_millions"] / 1e6
    wide["txn_value_eur_bn"] = wide["txn_value_eur_bn"] / 1e9

    # 6. Readable instrument names and period labels: 2022-S1 -> 2022-H1.
    wide["instrument"] = wide["instrument"].map(instrument_names)
    wide["period"] = wide["period"].str.replace("S", "H")

    return wide[["period", "country", "instrument",
                 "txn_count_millions", "txn_value_eur_bn"]].sort_values(
        ["country", "instrument", "period"]).reset_index(drop=True)

if __name__ == "__main__":
    data = prepare_ecb_data(load_raw())
    print(data.head())
    print("Columns OK:", check_expected_columns(data))