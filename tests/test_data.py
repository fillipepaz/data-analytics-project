import pandas as pd

from graph_reco.data import clean_transactions


def _raw_df():
    return pd.DataFrame(
        {
            "invoice_no": ["536365", "536366", "C536367", "536368"],
            "stock_code": ["A1", "A2", "A3", "A4"],
            "description": ["widget", "gadget", "gizmo", "doohickey"],
            "quantity": [3, 2, 1, -5],
            "invoice_date": pd.to_datetime(["2010-01-01"] * 4),
            "unit_price": [1.5, 2.0, 3.0, 4.0],
            "customer_id": [1001.0, None, 1003.0, 1004.0],
            "country": ["UK"] * 4,
        }
    )


def test_clean_transactions_drops_cancellations():
    cleaned = clean_transactions(_raw_df())
    assert "C536367" not in cleaned["invoice_no"].values


def test_clean_transactions_drops_missing_customer():
    cleaned = clean_transactions(_raw_df())
    assert cleaned["customer_id"].notna().all()
    assert "A2" not in cleaned["stock_code"].values


def test_clean_transactions_drops_non_positive_quantity():
    cleaned = clean_transactions(_raw_df())
    assert (cleaned["quantity"] > 0).all()
    assert "A4" not in cleaned["stock_code"].values


def test_clean_transactions_keeps_valid_rows():
    cleaned = clean_transactions(_raw_df())
    assert list(cleaned["stock_code"]) == ["A1"]
    assert cleaned["customer_id"].iloc[0] == "1001"
