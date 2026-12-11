import time
import faiss
import numpy as np
import pandas as pd
import redis
from utils.feature_transforms import compute_ranking_features

class OnlineFeatureServer:
    def __init__(self, index_path: str, redis_client=None):
        self.r = redis_client or redis.Redis(host="localhost", port=6379, decode_responses=False)
        self.index = faiss.read_index(index_path)

    def get_candidates_and_features(self, user_id: int, top_k: int = 50) -> pd.DataFrame:
        raw_user_vec = self.r.get(f"user_emb:{user_id}")
        if not raw_user_vec:
            return pd.DataFrame()  # Fallback a popularidad global

        user_vec = np.frombuffer(raw_user_vec, dtype="float32").reshape(1, -1)

        # 1. Búsqueda vectorial ANN (Candidate Generation)
        scores, item_ids = self.index.search(user_vec, top_k)
        item_ids = item_ids[0]
        scores = scores[0]

        # 2. Hidratar features batch + ventanas deslizantes 1h en un solo round-trip
        now = time.time()
        cutoff = now - 3600
        pipe = self.r.pipeline()

        pipe.get(f"user_avg_spend:{user_id}")  # Feature batch del usuario
        for iid in item_ids:
            iid = int(iid)
            pipe.hgetall(f"item_batch_stats:{iid}")          # clicks_7d, impressions_7d, item_price
            pipe.zcount(f"item_clicks_1h:{iid}", cutoff, now) # Clics exactos última hora
            pipe.zcount(f"item_imps_1h:{iid}", cutoff, now)   # Impresiones exactas última hora

        results = pipe.execute()
        user_avg_spend = float(results[0]) if results[0] else 0.0

        # 3. Armar datos crudos y pasar por la transformación compartida (Skew = 0)
        raw_rows = []
        idx = 1
        for iid, sim_score in zip(item_ids, scores):
            batch_stats = results[idx]
            clicks_1h = int(results[idx + 1])
            imps_1h = int(results[idx + 2])
            idx += 3

            raw_rows.append({
                "user_id": user_id,
                "item_id": int(iid),
                "embedding_similarity": float(sim_score),
                "clicks_7d": int(batch_stats.get(b"clicks_7d", 0)),
                "impressions_7d": int(batch_stats.get(b"impressions_7d", 0)),
                "clicks_1h": clicks_1h,
                "impressions_1h": imps_1h,
                "item_price": float(batch_stats.get(b"item_price", 0.0)),
                "user_avg_spend": user_avg_spend,
            })

        raw_df = pd.DataFrame(raw_rows)
        return compute_ranking_features(raw_df)
