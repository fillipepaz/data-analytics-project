import numpy as np
import pandas as pd

from graph_reco.als_baseline import (
    build_interaction_matrix,
    evaluate_full_catalog,
    score_restricted_candidates,
    train_als,
)
from graph_reco.graph_build import product_node


def _transactions_df():
    return pd.DataFrame(
        {
            "customer_id": ["1", "1", "2", "2", "3"],
            "stock_code": ["A", "B", "A", "B", "C"],
            "quantity": [2, 1, 3, 1, 5],
        }
    )


class _FakeModel:
    """Duck-typed stand-in for AlternatingLeastSquares: only .user_factors/.item_factors are used."""

    def __init__(self, user_factors, item_factors):
        self.user_factors = np.asarray(user_factors, dtype=float)
        self.item_factors = np.asarray(item_factors, dtype=float)


def test_build_interaction_matrix_sums_quantity_per_pair():
    matrix, customer_to_idx, product_to_idx = build_interaction_matrix(_transactions_df())
    assert matrix.shape == (3, 3)
    assert matrix[customer_to_idx["1"], product_to_idx["A"]] == 2
    assert matrix[customer_to_idx["1"], product_to_idx["B"]] == 1
    assert matrix[customer_to_idx["3"], product_to_idx["A"]] == 0


def test_train_als_produces_factors_for_every_customer_and_product():
    matrix, customer_to_idx, product_to_idx = build_interaction_matrix(_transactions_df())
    model = train_als(matrix, factors=4, iterations=2)
    assert model.user_factors.shape == (len(customer_to_idx), 4)
    assert model.item_factors.shape == (len(product_to_idx), 4)


def test_score_restricted_candidates_matches_dot_product():
    customer_to_idx = {"1": 0, "2": 1}
    product_to_idx = {"A": 0, "B": 1}
    model = _FakeModel(user_factors=[[1.0, 0.0], [0.0, 1.0]], item_factors=[[2.0, 0.0], [0.0, 3.0]])

    feature_table = pd.DataFrame({"customer_id": ["1", "2"], "stock_code": [product_node("A"), product_node("B")]})
    scores = score_restricted_candidates(model, customer_to_idx, product_to_idx, feature_table)

    assert scores.iloc[0] == 2.0  # user [1,0] . item A [2,0]
    assert scores.iloc[1] == 3.0  # user [0,1] . item B [0,3]


def test_score_restricted_candidates_cold_start_ranks_last():
    customer_to_idx = {"1": 0}
    product_to_idx = {"A": 0}
    model = _FakeModel(user_factors=[[1.0]], item_factors=[[1.0]])

    feature_table = pd.DataFrame(
        {"customer_id": ["1", "unknown"], "stock_code": [product_node("A"), product_node("Z")]}
    )
    scores = score_restricted_candidates(model, customer_to_idx, product_to_idx, feature_table)

    assert scores.iloc[0] == 1.0
    assert scores.iloc[1] == float("-inf")


def test_evaluate_full_catalog_excludes_owned_from_recommendations():
    customer_to_idx = {"1": 0}
    product_to_idx = {"A": 0, "B": 1, "C": 2}
    # customer "1" scores B highest, then A, then C -- but A is already owned, so it
    # must never appear in the top-k or in the pooled label/score arrays.
    model = _FakeModel(user_factors=[[1.0]], item_factors=[[3.0], [5.0], [1.0]])

    owned_before = {"1": {product_node("A")}}
    labelled_after = {"1": {product_node("B")}}

    metrics = evaluate_full_catalog(model, customer_to_idx, product_to_idx, owned_before, labelled_after, k=1)

    assert metrics["n_customers_evaluated"] == 1
    assert metrics["precision_at_1"] == 1.0  # top-1 excluding owned A is B, which is the positive
    assert metrics["recall_at_1"] == 1.0
    assert metrics["coverage_at_1"] == 1 / 3
