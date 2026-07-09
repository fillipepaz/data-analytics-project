"""Download and cleaning utilities for the Online Retail II dataset."""

import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
RAW_FILENAME = "online_retail_ii.parquet"

RAW_COLUMNS = {
    "Invoice": "invoice_no",
    "InvoiceNo": "invoice_no",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "unit_price",
    "UnitPrice": "unit_price",
    "Customer ID": "customer_id",
    "CustomerID": "customer_id",
    "Country": "country",
}


def fetch_raw(raw_dir: Path) -> pd.DataFrame:
    """Load the Online Retail II dataset, downloading the official UCI zip on first use.

    The zip contains a single .xlsx with two sheets (one per year). Both are
    concatenated. The result is cached as a parquet file under `raw_dir` so
    subsequent calls don't hit the network.
    """
    raw_dir = Path(raw_dir)
    cache_path = raw_dir / RAW_FILENAME
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "online_retail_ii.zip"
    urlretrieve(DATASET_URL, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        xlsx_name = next(name for name in archive.namelist() if name.endswith(".xlsx"))
        with archive.open(xlsx_name) as xlsx_file:
            sheets = pd.read_excel(xlsx_file, sheet_name=None)

    df = pd.concat(sheets.values(), ignore_index=True)
    df = df.rename(columns=RAW_COLUMNS)
    df["invoice_no"] = df["invoice_no"].astype(str)
    df["stock_code"] = df["stock_code"].astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    df["country"] = df["country"].astype(str)

    df.to_parquet(cache_path, index=False)
    zip_path.unlink()
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning rules agreed in the project plan.

    - drop cancelled invoices (invoice_no starting with 'C')
    - drop rows without a customer_id
    - drop non-positive quantity/unit_price
    """
    df = df.copy()
    df["invoice_no"] = df["invoice_no"].astype(str)

    df = df[~df["invoice_no"].str.startswith("C")]
    df = df.dropna(subset=["customer_id"])
    df = df[(df["quantity"] > 0) & (df["unit_price"] > 0)]

    df["customer_id"] = df["customer_id"].astype(int).astype(str)
    df["stock_code"] = df["stock_code"].astype(str)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])

    return df.reset_index(drop=True)
