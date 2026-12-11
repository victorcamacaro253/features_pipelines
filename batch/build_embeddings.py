import faiss
import numpy as np
import pandas as pd
import redis
from utils.encoders import SharedEmbeddingEncoder

def run_batch_embeddings(
    catalog_df: pd.DataFrame,
    output_parquet: str,
    index_path: str,
    redis_client = None,
):
    encoder = SharedEmbeddingEncoder()
    r = redis_client or redis.Redis(host="localhost", port=6379, decode_responses=False)

    batch_size = 256
    all_vectors = []
    texts = (catalog_df["title"] + " " + catalog_df["category"]).tolist()

    for i in range(0, len(texts), batch_size):
        vecs = encoder.encode(texts[i : i + batch_size])
        all_vectors.append(vecs)

    matrix = np.vstack(all_vectors)

    # 1. Guardar para el pipeline de entrenamiento (Offline)
    catalog_df["embedding"] = list(matrix)
    catalog_df[["item_id", "embedding"]].to_parquet(output_parquet)

    # 2. Precargar embeddings en Redis para consulta O(1) en streaming
    pipe = r.pipeline()
    for iid, vec in zip(catalog_df["item_id"].values, matrix):
        pipe.set(f"item_emb:{int(iid)}", vec.tobytes())
    pipe.execute()

    # 3. Construir índice FAISS para inferencia (Online Retrieval)
    dim = matrix.shape[1]
    index = faiss.IndexIDMap(faiss.IndexFlatIP(dim))
    index.add_with_ids(matrix, catalog_df["item_id"].values.astype("int64"))
    faiss.write_index(index, index_path)
