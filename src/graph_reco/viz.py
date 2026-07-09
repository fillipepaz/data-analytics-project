"""Plotting helpers shared by the notebooks."""

import matplotlib.pyplot as plt
import networkx as nx
import plotly.graph_objects as go


def plot_degree_distribution(graph: nx.Graph, ax=None):
    ax = ax or plt.gca()
    degrees = [d for _, d in graph.degree()]
    ax.hist(degrees, bins=50)
    ax.set_xlabel("Grau")
    ax.set_ylabel("Nº de produtos")
    ax.set_yscale("log")
    ax.set_title("Distribuição de grau (grafo produto-produto)")
    return ax


def plot_degree_rank(graph: nx.Graph, ax=None):
    """Degree vs. rank, log-log: the classic check for scale-free (power-law) structure.

    Nodes are sorted by degree, descending, and plotted against their rank.
    A straight line on log-log axes indicates a power-law degree distribution
    (a few extreme hubs, most nodes with low degree); curvature away from a
    straight line indicates a cutoff or a different (e.g. exponential) regime.
    """
    ax = ax or plt.gca()
    degrees = sorted((d for _, d in graph.degree()), reverse=True)
    ranks = range(1, len(degrees) + 1)
    ax.loglog(ranks, degrees, marker=".", linestyle="none")
    ax.set_xlabel("Rank (produtos ordenados por grau, do maior para o menor)")
    ax.set_ylabel("Grau")
    ax.set_title("Degree-rank plot (log-log)")
    return ax


def plot_top_k(ranked: list[tuple[str, float, str]], title: str, ax=None):
    ax = ax or plt.gca()
    labels = [desc[:30] or node for node, _, desc in ranked][::-1]
    scores = [score for _, score, _ in ranked][::-1]
    ax.barh(labels, scores)
    ax.set_title(title)
    return ax


def communities_to_node_colors(graph: nx.Graph, communities: list[set]) -> dict[str, int]:
    return {node: i for i, community in enumerate(communities) for node in community}


def plot_communities_interactive(
    graph: nx.Graph, communities: list[set], sample_size: int = 300, seed: int = 42
) -> go.Figure:
    """Interactive subgraph view, nodes coloured by community, for portfolio storytelling."""
    if graph.number_of_nodes() > sample_size:
        top_nodes = sorted(graph.degree, key=lambda nd: nd[1], reverse=True)[:sample_size]
        graph = graph.subgraph([n for n, _ in top_nodes])

    layout = nx.spring_layout(graph, seed=seed, weight="weight")
    color_by_node = communities_to_node_colors(graph, communities)

    edge_x, edge_y = [], []
    for u, v in graph.edges():
        edge_x += [layout[u][0], layout[v][0], None]
        edge_y += [layout[u][1], layout[v][1], None]
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=0.5, color="#ccc"), hoverinfo="none")

    node_x = [layout[n][0] for n in graph.nodes()]
    node_y = [layout[n][1] for n in graph.nodes()]
    node_text = [graph.nodes[n].get("description", n) for n in graph.nodes()]
    node_color = [color_by_node.get(n, -1) for n in graph.nodes()]
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        text=node_text,
        hoverinfo="text",
        marker=dict(size=8, color=node_color, colorscale="Viridis"),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(showlegend=False, title="Comunidades no grafo de co-compra de produtos")
    return fig
