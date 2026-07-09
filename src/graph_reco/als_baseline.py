"""ALS (matrix factorization) baseline, for comparison against the graph-based recommender.

ALS learns customer/product embeddings purely from interaction strength -- it has no
notion of the co-purchase graph at all. Two distinct evaluations are provided, and they
answer two different questions:

- `score_restricted_candidates` scores the *same* (customer, candidate) pairs the graph
  model was evaluated on (see `link_prediction.build_feature_table`). Feed its output to
  `link_prediction.evaluate` to get metrics directly comparable to the graph model and the
  popularity baseline -- this isolates the value of the graph structure on a level
  playing field.
- `evaluate_full_catalog` ranks ALS against the *entire* trained catalog, the conventional
  way ALS is evaluated in production. Its numbers are NOT comparable to the graph model's
  restricted-candidate metrics (the ranking task is harder: far more distractors), only
  useful to judge ALS on its own terms.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from sklearn.metrics import roc_auc_score


def build_interaction_matrix(df: pd.DataFrame) -> tuple[sp.csr_matrix, dict[str, int], dict[str, int]]:
    """Customer x product implicit-feedback matrix; weight = total quantity bought."""
    customer_ids = sorted(df["customer_id"].unique())
    product_ids = sorted(df["stock_code"].unique())
    customer_to_idx = {c: i for i, c in enumerate(customer_ids)}
    product_to_idx = {p: i for i, p in enumerate(product_ids)}

    grouped = df.groupby(["customer_id", "stock_code"])["quantity"].sum().reset_index()
    rows = grouped["customer_id"].map(customer_to_idx)
    cols = grouped["stock_code"].map(product_to_idx)
    matrix = sp.csr_matrix(
        (grouped["quantity"].astype(float), (rows, cols)),
        shape=(len(customer_ids), len(product_ids)),
    )
    return matrix, customer_to_idx, product_to_idx


def train_als(
    interactions: sp.csr_matrix,
    factors: int = 64,
    regularization: float = 0.05,
    iterations: int = 20,
    alpha: float = 40.0,
    random_state: int = 42,
) -> AlternatingLeastSquares:
    """Train ALS on confidence-weighted implicit feedback (Hu, Koren & Volinsky, 2008)."""
    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=random_state,
    )
    model.fit((interactions * alpha).astype(np.float32))
    return model


def score_restricted_candidates(
    model: AlternatingLeastSquares,
    customer_to_idx: dict[str, int],
    product_to_idx: dict[str, int],
    feature_table: pd.DataFrame,
) -> pd.Series:
    """Score the same (customer, candidate) rows the graph model's `feature_table` has.

    `feature_table["stock_code"]` holds product-*graph* node ids (prefixed "P"); strip
    the prefix to map back to the raw stock codes ALS was trained on. Rows whose customer
    or product never appeared in the ALS training interactions (cold-start) get -inf so
    they rank last instead of biasing the comparison.
    """
    raw_product = feature_table["stock_code"].str[1:]
    user_idx = feature_table["customer_id"].map(customer_to_idx)
    item_idx = raw_product.map(product_to_idx)
    known = user_idx.notna() & item_idx.notna()

    scores = pd.Series(-np.inf, index=feature_table.index)
    user_factors = model.user_factors[user_idx[known].astype(int).to_numpy()]
    item_factors = model.item_factors[item_idx[known].astype(int).to_numpy()]
    scores[known] = np.einsum("ij,ij->i", user_factors, item_factors)
    return scores


def evaluate_full_catalog(
    model: AlternatingLeastSquares,
    customer_to_idx: dict[str, int],
    product_to_idx: dict[str, int],
    owned_before: dict[str, set[str]],
    labelled_after: dict[str, set[str]],
    k: int = 10,
) -> dict:
    """Rank ALS against the whole trained catalog (the conventional ALS evaluation).

    `owned_before`/`labelled_after` use product-*graph* node ids (prefixed "P"), matching
    `link_prediction.customer_products` output, so this can be evaluated on the exact same
    train/test split as the graph model -- only the candidate universe differs.
    """
    n_products = len(product_to_idx)
    eval_customers = [c for c in labelled_after if c in customer_to_idx]
    if not eval_customers:
        return {"auc": float("nan"), f"precision_at_{k}": float("nan"), f"recall_at_{k}": float("nan"),
                f"coverage_at_{k}": float("nan"), "n_customers_evaluated": 0}

    user_idx = np.array([customer_to_idx[c] for c in eval_customers])
    score_matrix = model.user_factors[user_idx] @ model.item_factors.T

    pooled_labels, pooled_scores = [], []
    precisions, recalls = [], []
    recommended_products: set[int] = set()

    for row, customer in enumerate(eval_customers):
        owned_raw = {p[1:] for p in owned_before.get(customer, set())}
        positive_raw = {p[1:] for p in labelled_after[customer] if p[1:] in product_to_idx} - owned_raw
        if not positive_raw:
            continue

        row_scores = score_matrix[row].copy()
        owned_idx = [product_to_idx[p] for p in owned_raw if p in product_to_idx]
        row_scores[owned_idx] = -np.inf

        labels = np.zeros(n_products, dtype=int)
        labels[[product_to_idx[p] for p in positive_raw]] = 1

        keep = np.ones(n_products, dtype=bool)
        keep[owned_idx] = False
        pooled_labels.extend(labels[keep].tolist())
        pooled_scores.extend(row_scores[keep].tolist())

        top_k_idx = np.argpartition(row_scores, -k)[-k:]
        recommended_products.update(top_k_idx.tolist())
        hits = labels[top_k_idx].sum()
        precisions.append(hits / k)
        recalls.append(hits / len(positive_raw))

    auc = roc_auc_score(pooled_labels, pooled_scores) if len(set(pooled_labels)) > 1 else float("nan")
    return {
        "auc": auc,
        f"precision_at_{k}": sum(precisions) / len(precisions) if precisions else float("nan"),
        f"recall_at_{k}": sum(recalls) / len(recalls) if recalls else float("nan"),
        f"coverage_at_{k}": len(recommended_products) / n_products if n_products else float("nan"),
        "n_customers_evaluated": len(precisions),
    }
