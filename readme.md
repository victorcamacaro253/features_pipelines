
README.md

Feature & Embedding Pipelines (Batch & Online)

Este repositorio implementa una arquitectura modular de ingeniería de características (Feature Store) y búsqueda vectorial diseñada para alimentar modelos de ranking y recomendación en e-commerce.
El sistema garantiza consistencia matemática absoluta entre entrenamiento e inferencia (Training-Serving Skew = 0) y elimina la fuga de datos temporales (Data Leakage = 0) mediante Point-in-Time Joins.

Arquitectura del Sistema

El flujo de datos opera en dos velocidades sincronizadas sobre definiciones de transformación compartidas:

1. Capa Compartida (utils/)

• Codificador Vectorial (utils/encoders.py): Utiliza all-MiniLM-L6-v2 con Mean Pooling ponderado por attention_mask (ignorando tokens [PAD]) y normalización L2 para habilitar similitud coseno mediante producto interno.
• Transformaciones Deterministas (utils/feature_transforms.py): Única fuente de verdad (compute_ranking_features) que calcula las variables cruzadas (ctr_7d, ctr_1h, price_diff_from_user_avg) tanto para datasets históricos como para peticiones en tiempo real.

2. Pipeline Batch — Offline (batch/)

• Construcción de Datasets sin Leakage (batch/build_features.py): Ejecuta cruces temporales estrictos hacia atrás (pd.merge_asof(..., direction="backward")) para unir eventos con el estado exacto de las métricas del catálogo previo al clic/impresión.
• Indexación Vectorial y Precarga (batch/build_embeddings.py):
	• Genera embeddings del catálogo por lotes (chunks) y los exporta a formato columnar Parquet para entrenamiento.
	• Construye un índice FAISS (IndexIDMap + IndexFlatIP) para recuperación rápida de candidatos (ANN).
	• Precarga los vectores en Redis (item_emb:{item_id}) para lectura en O(1) durante el streaming.

3. Pipeline Online — Tiempo Real (online/)

• Consumidor de Streaming (online/streaming_consumer.py):
	• Actualiza contadores de impresiones y clics en ventanas deslizantes exactas de 60 minutos usando Redis Sorted Sets (ZADD + ZREMRANGEBYSCORE).
	• Actualiza el vector de intención del usuario (user_emb:{user_id}) mediante media móvil exponencial (0.7 * prev + 0.3 * new) leyendo embeddings precalculados desde Redis sin ejecutar inferencia neuronal en vivo.
• Servidor de Inferencia (online/online_retriever.py): Ejecuta búsqueda vectorial en FAISS, hidrata métricas batch y ventanas deslizantes en un único round-trip (Redis Pipeline) y entrega el tensor/DataFrame con el esquema exacto del entrenamiento.

Estructura del Proyecto

Mostrar el código
Descargar diagrama en formato SVG

Instalación y Pruebas


1. Instalar dependencias

Desde la raíz del proyecto (features_pipelines/), ejecuta:
bash
pip install numpy pandas torch transformers faiss-cpu redis fakeredis pyarrow
Usa el código con precaución.

2. Ejecutar suite de pruebas End-to-End

Valida en memoria (usando fakeredis) el flujo completo Batch → Streaming → Online Retrieval y comprueba matemáticamente la ausencia de Data Leakage:
bash
python -m test_end_to_end
Usa el código con precaución.

Esquema de Claves en Redis


Patrón de Clave	Tipo de Dato	TTL	Descripción
item_emb:{item_id}
	Bytes (float32)	Persistente	Embedding L2-normalizado precalculado en Batch.
user_emb:{user_id}
	Bytes (float32)	7 días	Vector dinámico de intención actualizado en cada clic.
item_batch_stats:{item_id}
	Hash	Persistente	Métricas históricas (clicks_7d, impressions_7d, item_price).
user_avg_spend:{user_id}
	String (float)	Persistente	Gasto promedio histórico del usuario.
item_clicks_1h:{item_id}
	Sorted Set	2 horas	Timestamps de clics para conteo exacto de los últimos 60 min.
item_imps_1h:{item_id}
	Sorted Set	2 horas	Timestamps de impresiones para conteo exacto de los últimos 60 min.

