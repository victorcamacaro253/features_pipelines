import time
import uuid
import numpy as np
import redis

class OnlineFeatureUpdater:
    def __init__(self, redis_client=None):
        self.r = redis_client or redis.Redis(host="localhost", port=6379, decode_responses=False)

    def _record_sliding_window_event(self, pipe, key: str, window_seconds: int = 3600):
        """Mantiene una ventana deslizante exacta usando timestamps en un Sorted Set."""
        now = time.time()
        cutoff = now - window_seconds
        event_uid = f"{now}:{uuid.uuid4().hex[:8]}"

        pipe.zadd(key, {event_uid: now})
        pipe.zremrangebyscore(key, "-inf", cutoff)  # Borra eventos más viejos de 1h
        pipe.expire(key, window_seconds * 2)

    def process_impression_event(self, item_id: int):
        pipe = self.r.pipeline()
        self._record_sliding_window_event(pipe, f"item_imps_1h:{item_id}")
        pipe.execute()

    def process_click_event(self, user_id: int, item_id: int):
        # 1. Leer el embedding precalculado del xproducto desde Redis (sin correr PyTorch)
        raw_item_vec = self.r.get(f"item_emb:{item_id}")
        raw_user_vec = self.r.get(f"user_emb:{user_id}")

        pipe = self.r.pipeline()

        # 2. Registrar clic en ventana deslizante real de 1 hora
        self._record_sliding_window_event(pipe, f"item_clicks_1h:{item_id}")

        # 3. Actualizar embedding de intención del usuario (Media móvil exponencial)
        if raw_item_vec:
            item_vec = np.frombuffer(raw_item_vec, dtype="float32")
            if raw_user_vec:
                prev_vec = np.frombuffer(raw_user_vec, dtype="float32")
                updated_vec = 0.7 * prev_vec + 0.3 * item_vec
                norm = np.linalg.norm(updated_vec)
                if norm > 0:
                    updated_vec /= norm
            else:
                updated_vec = item_vec

            pipe.set(f"user_emb:{user_id}", updated_vec.astype("float32").tobytes(), ex=604800)

        pipe.execute()
