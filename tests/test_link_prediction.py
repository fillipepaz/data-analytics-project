import pandas as pd

from graph_reco.graph_build import build_bipartite_graph, product_node, project_product_graph
from graph_reco.link_prediction import (
    build_feature_table,
    customer_products,
    evaluate,
    generate_candidates,
    penalize_popularity,
    score_table,
    temporal_split,
    train_classifier,
)


def _transactions_df():
    # Customers 1 and 2 buy A and B together (A<->B similar); customer 3 only buys C.
    return pd.DataFrame(
        {
            "customer_id": ["1", "1", "2", "2", "3"],
            "stock_code": ["A", "B", "A", "B", "C"],
            "description": ["widget", "gadget", "widget", "gadget", "gizmo"],
            "quantity": [2, 1, 3, 1, 5],
            "invoice_date": pd.to_datetime(
                ["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-01", "2020-01-01"]
            ),
        }
    )


def test_temporal_split_respects_cutoff():
    df = pd.DataFrame({"invoice_date": pd.to_datetime(["2020-01-01", "2020-02-01"])})
    train, test = temporal_split(df, test_days=10)
    assert len(train) == 1 and len(test) == 1


def test_customer_products_uses_product_graph_node_ids():
    products = customer_products(_transactions_df())
    assert products["1"] == {product_node("A"), product_node("B")}


def test_generate_candidates_excludes_owned():
    graph = build_bipartite_graph(_transactions_df())
    product_graph = project_product_graph(graph)
    owned = {product_node("A")}
    candidates = generate_candidates(product_graph, owned)
    assert candidates == {product_node("B")}


def test_build_feature_table_and_classifier_end_to_end():
    graph = build_bipartite_graph(_transactions_df())
    product_graph = project_product_graph(graph)

    owned_before = {"1": {product_node("A")}}
    labelled_after = {"1": {product_node("B")}}

    table = build_feature_table(product_graph, owned_before, labelled_after, n_negatives=0)
    assert len(table) == 1
    assert table.iloc[0]["label"] == 1

    # need both classes present for a usable classifier; duplicate with a synthetic negative
    table_with_negative = pd.concat(
        [table, table.assign(label=0, jaccard=0.0, adamic_adar=0.0)], ignore_index=True
    )
    model = train_classifier(table_with_negative)
    scores = score_table(model, table_with_negative)
    metrics = evaluate(table_with_negative, scores, k=1)
    assert "auc" in metrics and "precision_at_1" in metrics and "coverage_at_1" in metrics


def test_penalize_popularity_discounts_high_degree_more():
    table = pd.DataFrame({"degree": [1, 100]})
    scores = pd.Series([1.0, 1.0])
    penalized = penalize_popularity(table, scores, alpha=0.5)
    assert penalized.iloc[0] > penalized.iloc[1]


def test_penalize_popularity_alpha_zero_is_a_no_op():
    table = pd.DataFrame({"degree": [1, 100]})
    scores = pd.Series([0.3, 0.7])
    penalized = penalize_popularity(table, scores, alpha=0.0)
    assert list(penalized) == list(scores)


def test_evaluate_coverage_counts_distinct_recommended_products():
    table = pd.DataFrame(
        {
            "customer_id": ["1", "1", "2", "2"],
            "stock_code": ["A", "B", "A", "C"],
            "label": [1, 0, 0, 1],
            "degree": [5, 5, 5, 5],
        }
    )
    scores = pd.Series([1.0, 0.5, 1.0, 0.5])
    metrics = evaluate(table, scores, k=1)
    # top-1 per customer: A (for "1") and A (for "2") -> only 1 of 3 distinct products covered.
    assert metrics["coverage_at_1"] == 1 / 3
