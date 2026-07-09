import pandas as pd

from graph_reco.graph_build import (
    build_bipartite_graph,
    customer_node,
    customer_nodes,
    filter_by_min_weight,
    product_node,
    product_nodes,
    project_product_graph,
    project_product_graph_similarity,
)


def _transactions_df():
    # customers 1 and 2 both buy A and B; customer 3 only buys C.
    return pd.DataFrame(
        {
            "customer_id": ["1", "1", "2", "2", "3"],
            "stock_code": ["A", "B", "A", "B", "C"],
            "description": ["widget", "gadget", "widget", "gadget", "gizmo"],
            "quantity": [2, 1, 3, 1, 5],
        }
    )


def test_build_bipartite_graph_node_partition():
    graph = build_bipartite_graph(_transactions_df())
    assert set(customer_nodes(graph)) == {customer_node(c) for c in ["1", "2", "3"]}
    assert set(product_nodes(graph)) == {product_node(p) for p in ["A", "B", "C"]}


def test_build_bipartite_graph_edge_weight_is_total_quantity():
    graph = build_bipartite_graph(_transactions_df())
    assert graph[customer_node("1")][product_node("A")]["weight"] == 2


def test_build_bipartite_graph_product_description():
    graph = build_bipartite_graph(_transactions_df())
    assert graph.nodes[product_node("A")]["description"] == "widget"


def test_project_product_graph_shares_customers():
    graph = build_bipartite_graph(_transactions_df())
    projected = project_product_graph(graph)
    # A and B are co-purchased by customers 1 and 2 -> connected with weight 2.
    assert projected.has_edge(product_node("A"), product_node("B"))
    assert projected[product_node("A")][product_node("B")]["weight"] == 2
    # C is only ever bought alone -> isolated in the projection.
    assert projected.degree(product_node("C")) == 0


def test_project_product_graph_top_n_restricts_nodes():
    graph = build_bipartite_graph(_transactions_df())
    projected = project_product_graph(graph, top_n=2)
    assert projected.number_of_nodes() == 2


def test_project_product_graph_similarity_is_normalized():
    graph = build_bipartite_graph(_transactions_df())
    projected = project_product_graph_similarity(graph)
    # A and B are bought by exactly the same two customers -> Jaccard similarity 1.0.
    assert projected[product_node("A")][product_node("B")]["weight"] == 1.0


def test_filter_by_min_weight_drops_weak_edges_and_isolated_nodes():
    graph = build_bipartite_graph(_transactions_df())
    projected = project_product_graph(graph)
    filtered = filter_by_min_weight(projected, min_weight=2)
    assert product_node("C") not in filtered.nodes()
    assert filtered.has_edge(product_node("A"), product_node("B"))
