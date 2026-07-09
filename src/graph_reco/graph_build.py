"""Build the customer-product bipartite graph and its product-product projection."""

import networkx as nx
import pandas as pd

CUSTOMER_PREFIX = "C"
PRODUCT_PREFIX = "P"


def customer_node(customer_id: str) -> str:
    return f"{CUSTOMER_PREFIX}{customer_id}"


def product_node(stock_code: str) -> str:
    return f"{PRODUCT_PREFIX}{stock_code}"


def build_bipartite_graph(df: pd.DataFrame) -> nx.Graph:
    """Build the customer<->product bipartite graph.

    Edge weight is the total quantity a customer bought of a given product.
    Product nodes carry a `description` attribute (most frequent description
    seen for that stock_code) for readability in later analysis.
    """
    edges = (
        df.groupby(["customer_id", "stock_code"])["quantity"]
        .sum()
        .reset_index()
    )
    descriptions = (
        df.groupby("stock_code")["description"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else s.iloc[0])
    )

    graph = nx.Graph()
    for customer_id in edges["customer_id"].unique():
        graph.add_node(customer_node(customer_id), bipartite=0)
    for stock_code in edges["stock_code"].unique():
        graph.add_node(
            product_node(stock_code),
            bipartite=1,
            description=descriptions.get(stock_code, ""),
        )

    graph.add_edges_from(
        (
            customer_node(row.customer_id),
            product_node(row.stock_code),
            {"weight": row.quantity},
        )
        for row in edges.itertuples(index=False)
    )
    return graph


def product_nodes(graph: nx.Graph) -> list[str]:
    return [n for n, d in graph.nodes(data=True) if d.get("bipartite") == 1]


def customer_nodes(graph: nx.Graph) -> list[str]:
    return [n for n, d in graph.nodes(data=True) if d.get("bipartite") == 0]


def project_product_graph(graph: nx.Graph, top_n: int | None = None) -> nx.Graph:
    """Project the bipartite graph onto a product-product co-purchase graph.

    Edge weight is the raw number of customers shared by two products. This
    raw count is dominated by globally popular products (a best-seller shares
    *some* customer with almost everything), so the resulting graph is very
    dense -- use `project_product_graph_similarity` for an analysis-ready,
    popularity-corrected graph. If `top_n` is given, only the `top_n`
    highest-degree products are kept before projecting, to bound the size of
    the result.
    """
    products = product_nodes(graph)
    if top_n is not None:
        products = sorted(products, key=graph.degree, reverse=True)[:top_n]
    return nx.algorithms.bipartite.weighted_projected_graph(graph, products)


def project_product_graph_similarity(graph: nx.Graph, top_n: int | None = None) -> nx.Graph:
    """Project onto a product-product graph weighted by Jaccard similarity of buyers.

    Jaccard(u, v) = |customers(u) ∩ customers(v)| / |customers(u) ∪ customers(v)|.
    Unlike the raw shared-customer count, this corrects for product
    popularity, so it is the graph used for centrality/community analysis and
    as the recommender's similarity graph.
    """
    products = product_nodes(graph)
    if top_n is not None:
        products = sorted(products, key=graph.degree, reverse=True)[:top_n]
    return nx.algorithms.bipartite.overlap_weighted_projected_graph(graph, products, jaccard=True)


def filter_by_min_weight(graph: nx.Graph, min_weight: float) -> nx.Graph:
    """Drop edges below `min_weight`; isolated nodes are dropped along with them."""
    edges_to_keep = [(u, v) for u, v, w in graph.edges(data="weight") if w >= min_weight]
    return graph.edge_subgraph(edges_to_keep).copy()
