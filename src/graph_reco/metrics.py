"""Graph-theoretic analysis of the product co-purchase graph."""

import networkx as nx


def basic_stats(graph: nx.Graph) -> dict:
    """Structural summary: size, density, components, clustering, assortativity."""
    components = list(nx.connected_components(graph))
    giant = max(components, key=len) if components else set()
    return {
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "density": nx.density(graph),
        "n_components": len(components),
        "giant_component_fraction": len(giant) / graph.number_of_nodes() if graph.number_of_nodes() else 0.0,
        "avg_clustering": nx.average_clustering(graph, weight="weight"),
        "degree_assortativity": nx.degree_assortativity_coefficient(graph),
    }


def compute_centralities(graph: nx.Graph, betweenness_k: int = 200, seed: int = 42) -> dict[str, dict]:
    """Degree, PageRank (exact) and betweenness (approximated via sampling).

    Betweenness centrality is O(V*E) exactly, so for larger graphs we
    approximate it using `k` sampled source nodes (networkx's `k` parameter).
    """
    k = min(betweenness_k, graph.number_of_nodes())
    return {
        "degree": dict(nx.degree_centrality(graph)),
        "pagerank": nx.pagerank(graph, weight="weight"),
        "betweenness": nx.betweenness_centrality(graph, k=k, weight="weight", seed=seed),
    }


def top_k_nodes(graph: nx.Graph, scores: dict[str, float], k: int = 10) -> list[tuple[str, float, str]]:
    """Top-k nodes by a centrality score, with their `description` attribute for readability."""
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
    return [(node, score, graph.nodes[node].get("description", "")) for node, score in ranked]


def detect_communities(graph: nx.Graph) -> list[set]:
    """Modularity-based community detection (no extra dependency beyond networkx)."""
    return list(nx.algorithms.community.greedy_modularity_communities(graph, weight="weight"))
