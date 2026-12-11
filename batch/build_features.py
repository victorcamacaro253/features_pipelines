import pandas as pd
from utils.feature_transforms import compute_ranking_features

def build_training_dataset(
    events_df: pd.DataFrame, item_stats_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Une impresiones/clics con el estado exacto de las features del ítem
    justo antes del timestamp de la interacción (sin data leakage).
    """
    events_df = events_df.sort_values("event_timestamp")
    item_stats_df = item_stats_df.sort_values("updated_at")

    merged_df = pd.merge_asof(
        events_df,
        item_stats_df,
        left_on="event_timestamp",
        right_on="updated_at",
        by="item_id",
        direction="backward",
        tolerance=pd.Timedelta("7d"),
    )

    # Garantizamos que las columnas calculadas sean 100% idénticas a Online
    features_df = compute_ranking_features(merged_df)
    features_df["label"] = merged_df["hubo_orden"].astype(int)
    return features_df
