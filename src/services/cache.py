#reload_database_cache → src/services/cache.py
# src/services/cache.py
from flask import current_app

def reload_database_cache() -> dict:
    """
    Recarrega o cache de embeddings (Students) e salva em current_app.extensions["state"].database_cache.
    Suporta tanto firebase_admin.db (reference) quanto Pyrebase (child/get/val).
    """
    app = current_app
    state = app.extensions["state"]
    db = app.extensions.get("firebase_db")

    if not db:
        app.logger.warning("DB não inicializado; não foi possível recarregar o cache de embeddings.")
        state.database_cache = {}
        return state.database_cache

    # Buscar dados de Students (tenta firebase_admin e, se não der, Pyrebase)
    try:
        data = None
        # firebase_admin.db: db.reference("Students").get()
        if hasattr(db, "reference"):
            data = db.reference("Students").get()
        else:
            # Pyrebase: db.child("Students").get().val()
            snap = db.child("Students").get()
            data = snap.val() if hasattr(snap, "val") else snap
    except Exception:
        app.logger.exception("Falha ao ler Students do DB.")
        state.database_cache = {}
        return state.database_cache

    cache = {}
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "name" in item and "embeddings" in item:
                cache[item["name"]] = item["embeddings"]
    elif isinstance(data, dict):
        for _, item in data.items():
            if isinstance(item, dict) and "name" in item and "embeddings" in item:
                cache[item["name"]] = item["embeddings"]

    state.database_cache = cache
    app.logger.info("Cache de embeddings recarregado com %d usuários.", len(cache))
    return cache
