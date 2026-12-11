import pandas as pd

FEATURE_COLUMNS = [
    "user_id",
    "item_id",
    "embedding_similarity",
    "ctr_7d",
    "ctr_1h",
    "price_diff_from_user_avg",
]

def compute_ranking_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transformación determinista compartida entre Batch (entrenamiento)
    y Online (inferencia) para garantizar training-serving skew = 0.
    """
    out = df.copy()

    out["ctr_7d"] = out["clicks_7d"] / out["impressions_7d"].clip(lower=1)
    out["ctr_1h"] = out["clicks_1h"] / out["impressions_1h"].clip(lower=1)
    out["price_diff_from_user_avg"] = out["item_price"] - out["user_avg_spend"]

    return out[FEATURE_COLUMNS].fillna(0.0)
