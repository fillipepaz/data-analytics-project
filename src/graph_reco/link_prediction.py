"""Temporal link-prediction recommender built on the product co-purchase graph.

Recommending directly on the bipartite customer-product graph doesn't work with
the classic NetworkX link-prediction heuristics, because customer and product
nodes never share neighbours (the graph is strictly bipartite). Instead we score
candidate products using their connectivity, in the *product co-purchase graph*,
to the products a customer already owns -- a standard item-based collaborative
filtering pattern expressed through graph heuristics.
"""

import random

import networkx as nx
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from graph_reco.graph_build import product_node

HEURISTICS = {
    "jaccard": nx.jaccard_coefficient,
    "adamic_adar": nx.adamic_adar_index,
    "preferential_attachment": nx.preferential_attachment,
    "resource_allocation": nx.resource_allocation_index,
}
FEATURE_COLUMNS = ["degree", *HEURISTICS.keys()]


def temporal_split(df: pd.DataFrame, test_days: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split transactions by time: the last `test_days` of activity become the test set."""
    cutoff = df["invoice_date"].max() - pd.Timedelta(days=test_days)
    train = df[df["invoice_date"] <= cutoff]
    test = df[df["invoice_date"] > cutoff]
    return train, test


def customer_products(df: pd.DataFrame) -> dict[str, set[str]]:
    """Per-customer purchased products, keyed by their product-graph node id."""
    return {
        customer: {product_node(code) for code in codes}
        for customer, codes in df.groupby("customer_id")["stock_code"].agg(set).items()
    }


def generate_candidates(product_graph: nx.Graph, owned: set[str]) -> set[str]:
    """Candidate products: neighbours, in the co-purchase graph, of products already owned."""
    candidates: set[str] = set()
    for product in owned:
        if product in product_graph:
            candidates.update(product_graph.neighbors(product))
    return candidates - owned


def _aggregated_heuristic(
    graph: nx.Graph, owned: set[str], candidates: set[str], method: str
) -> dict[str, float]:
    """Score each candidate by its best (max) heuristic score against any owned product."""
    pairs = [(o, c) for o in owned if o in graph for c in candidates]
    if not pairs:
        return {}
    scores: dict[str, float] = {}
    for u, v, score in HEURISTICS[method](graph, pairs):
        candidate = v if u in owned else u
        scores[candidate] = max(scores.get(candidate, 0.0), score)
    return scores


def build_feature_table(
    product_graph: nx.Graph,
    owned_before: dict[str, set[str]],
    labelled_after: dict[str, set[str]],
    n_negatives: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a (customer, candidate_product, label, features...) table.

    `owned_before` are purchases known at feature-computation time; `labelled_after`
    are the purchases to predict (positives). Negatives are sampled from the same
    candidate pool, so the table reflects the same popularity/connectivity
    distribution the model will see at inference time.
    """
    rng = random.Random(seed)
    rows = []
    for customer, positives in labelled_after.items():
        owned = owned_before.get(customer, set())
        if not owned:
            continue
        candidates = generate_candidates(product_graph, owned)
        true_positives = positives & candidates
        if not true_positives:
            continue

        negative_pool = list(candidates - positives)
        rng.shuffle(negative_pool)
        negatives = set(negative_pool[:n_negatives])

        scored_candidates = true_positives | negatives
        features = {
            method: _aggregated_heuristic(product_graph, owned, scored_candidates, method)
            for method in HEURISTICS
        }
        for product in scored_candidates:
            row = {
                "customer_id": customer,
                "stock_code": product,
                "label": int(product in true_positives),
                "degree": product_graph.degree(product) if product in product_graph else 0,
            }
            row.update({method: features[method].get(product, 0.0) for method in HEURISTICS})
            rows.append(row)

    return pd.DataFrame(rows)


def train_classifier(feature_table: pd.DataFrame):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(feature_table[FEATURE_COLUMNS], feature_table["label"])
    return model


def score_table(model, feature_table: pd.DataFrame) -> pd.Series:
    probabilities = model.predict_proba(feature_table[FEATURE_COLUMNS])[:, 1]
    return pd.Series(probabilities, index=feature_table.index)


def penalize_popularity(feature_table: pd.DataFrame, scores: pd.Series, alpha: float = 0.5) -> pd.Series:
    """Discount scores by item popularity to counter the popularity bias in the ranking.

    `penalized = score / (degree + 1) ** alpha`. `alpha=0` leaves scores
    untouched; `alpha=1` is full inverse-popularity weighting. `+1` avoids
    dividing by zero for isolated candidates.
    """
    return scores / (feature_table["degree"] + 1) ** alpha


def evaluate(feature_table: pd.DataFrame, scores: pd.Series, k: int = 10) -> dict:
    """Precision@K / Recall@K / catalog coverage@K (per customer, averaged) and overall AUC.

    Coverage@K is the fraction of the distinct candidate products that ever
    show up in *someone's* top-K -- precision/recall alone can't reveal that a
    ranking keeps recommending the same handful of best-sellers to everyone.
    """
    table = feature_table.assign(score=scores)
    auc = roc_auc_score(table["label"], table["score"]) if table["label"].nunique() > 1 else float("nan")

    precisions, recalls = [], []
    recommended_products: set[str] = set()
    for _, group in table.groupby("customer_id"):
        ranked = group.sort_values("score", ascending=False)
        top_k = ranked.head(k)
        recommended_products.update(top_k["stock_code"])
        n_relevant = group["label"].sum()
        if n_relevant == 0:
            continue
        precisions.append(top_k["label"].sum() / len(top_k))
        recalls.append(top_k["label"].sum() / n_relevant)

    n_candidate_products = table["stock_code"].nunique()

    return {
        "auc": auc,
        f"precision_at_{k}": sum(precisions) / len(precisions) if precisions else float("nan"),
        f"recall_at_{k}": sum(recalls) / len(recalls) if recalls else float("nan"),
        f"coverage_at_{k}": len(recommended_products) / n_candidate_products if n_candidate_products else float("nan"),
        "n_customers_evaluated": len(precisions),
    }
