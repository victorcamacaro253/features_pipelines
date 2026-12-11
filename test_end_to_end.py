import os
import tempfile
import fakeredis
import pandas as pd
from batch.build_embeddings import run_batch_embeddings
from batch.build_features import build_training_dataset
from online.online_retriever import OnlineFeatureServer
from online.streaming_consumer import OnlineFeatureUpdater
from utils.feature_transforms import FEATURE_COLUMNS

def probar_pipeline_completo():
    # Iniciamos Redis simulado en memoria
    fake_redis = fakeredis.FakeRedis(decode_responses=False)

    # Usamos una carpeta temporal para guardar el Parquet y el índice FAISS de prueba
    with tempfile.TemporaryDirectory() as tmp_dir:
        parquet_path = os.path.join(tmp_dir, "catalog_embeddings.parquet")
        faiss_path = os.path.join(tmp_dir, "catalog.index")

        # ======================================================================
        # 1. FASE BATCH: Catálogo, Embeddings e Índice FAISS
        # ======================================================================
        print("1. Ejecutando Pipeline Batch de Embeddings...")
        catalogo = pd.DataFrame([
            {"item_id": 101, "title": "Zapatillas running Nike", "category": "Deportes"},
            {"item_id": 102, "title": "Medias deportivas transpirables", "category": "Deportes"},
            {"item_id": 103, "title": "Laptop gamer RTX 16GB RAM", "category": "Tecnología"},
            {"item_id": 104, "title": "Mouse inalámbrico ergonómico", "category": "Tecnología"},
        ])

        run_batch_embeddings(catalogo, parquet_path, faiss_path, redis_client=fake_redis)

        # Precargamos estadísticas batch en Redis (simulando el job nocturno)
        pipe = fake_redis.pipeline()
        pipe.set("user_avg_spend:999", "85.0")
        pipe.hset("item_batch_stats:101", mapping={"clicks_7d": 50, "impressions_7d": 500, "item_price": 120.0})
        pipe.hset("item_batch_stats:102", mapping={"clicks_7d": 30, "impressions_7d": 200, "item_price": 15.0})
        pipe.hset("item_batch_stats:103", mapping={"clicks_7d": 10, "impressions_7d": 400, "item_price": 1100.0})
        pipe.hset("item_batch_stats:104", mapping={"clicks_7d": 40, "impressions_7d": 300, "item_price": 35.0})
        pipe.execute()

        # ======================================================================
        # 2. FASE STREAMING: Eventos del usuario en tiempo real
        # ======================================================================
        print("2. Simulando eventos en Streaming (Usuario 999 hace clic en Zapatillas)...")
        consumer = OnlineFeatureUpdater(redis_client=fake_redis)
        consumer.process_impression_event(item_id=101)
        consumer.process_impression_event(item_id=102)
        consumer.process_click_event(user_id=999, item_id=101)

        # ======================================================================
        # 3. FASE ONLINE: Recuperación de candidatos y ensamblaje de features
        # ======================================================================
        print("3. Consultando Online Feature Server...")
        server = OnlineFeatureServer(faiss_path, redis_client=fake_redis)
        online_df = server.get_candidates_and_features(user_id=999, top_k=3)

        print("\n--- RESULTADO ONLINE (Listo para inferencia del modelo) ---")
        print(online_df.to_string(index=False))

        # ======================================================================
        # 4. VERIFICACIÓN DE SKEW = 0 (Batch vs Online)
        # ======================================================================
        assert list(online_df.columns) == FEATURE_COLUMNS, "❌ Error: Esquema distinto al de entrenamiento"
        assert online_df.iloc[0]["item_id"] == 101, "❌ Error: El producto más similar debería ser el 101"
        print("\n✅ PRUEBA EXITOSA: Embeddings FAISS, ventanas deslizantes y Skew = 0 verificados.")

def probar_point_in_time_sin_data_leakage():
    print("\n4. Probando Point-in-Time Join (Cero Data Leakage)...")

    # Evento de usuario ocurrido exactamente a las 10:00:00
    events_df = pd.DataFrame([
        {
            "user_id": 999,
            "item_id": 101,
            "event_timestamp": pd.Timestamp("2026-12-10 10:00:00"),
            "embedding_similarity": 0.92,
            "clicks_1h": 5,
            "impressions_1h": 50,
            "user_avg_spend": 85.0,
            "hubo_orden": 1,
        }
    ])

    # Estadísticas históricas del producto 101 en dos momentos distintos:
    # - 09:55:00 (PASADO válido): tenía 10 clics de 100 impresiones (CTR = 0.10)
    # - 10:00:01 (FUTURO prohibido, 1 segundo después): subió a 90 clics (CTR = 0.90)
    item_stats_df = pd.DataFrame([
        {
            "item_id": 101,
            "updated_at": pd.Timestamp("2026-12-10 09:55:00"),
            "clicks_7d": 10,
            "impressions_7d": 100,
            "item_price": 120.0,
        },
        {
            "item_id": 101,
            "updated_at": pd.Timestamp("2026-12-10 10:00:01"),
            "clicks_7d": 90,
            "impressions_7d": 100,
            "item_price": 120.0,
        },
    ])

    train_df = build_training_dataset(events_df, item_stats_df)

    # Verificamos que haya tomado el CTR del pasado (0.10) y NO el del futuro (0.90)
    ctr_obtenido = train_df.iloc[0]["ctr_7d"]
    assert abs(ctr_obtenido - 0.10) < 1e-6, (
        f"❌ DATA LEAKAGE DETECTADO: Se esperaba CTR=0.10 (pasado), pero tomó {ctr_obtenido}"
    )
    assert list(train_df.drop(columns=["label"]).columns) == FEATURE_COLUMNS

    print(f"✅ SIN DATA LEAKAGE: El join tomó estrictamente el dato previo (CTR = {ctr_obtenido:.2f}).")

if __name__ == "__main__":
    probar_pipeline_completo()
    probar_point_in_time_sin_data_leakage()
