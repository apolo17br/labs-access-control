# src/app.py
from flask import Flask
from pathlib import Path
from src.config import settings
from src.blueprints import register_all
# (se tiver init de Firebase/câmera, importe aqui)
from src.utils.configuration import load_yaml
from src.state import AppState
from src.services.cache import reload_database_cache
from src.extensions.firebase import init_firebase
from src.camera.manager import CameraManager


print("Acessou 'app.py'")

def _as_path(p) -> Path:
    return p if isinstance(p, Path) else Path(p)

def create_app() -> Flask:
    base = _as_path(settings.PROJECT_ROOT)

    template_folder = str(base / "src" / "template")
    # Se você guarda o estático como caminho relativo em settings.STATIC_FOLDER_REL (ex.: "src/static"):
    static_folder  = str(base / settings.STATIC_FOLDER_REL)
    # Se tiver absoluto (ex.: settings.UPLOAD_FOLDER_ABS), garanta str(...)
    upload_folder  = str(_as_path(getattr(settings, "UPLOAD_FOLDER_ABS", base / "src" / "static" / "uploads")))

    app = Flask(__name__, template_folder=template_folder, static_folder=static_folder)
    app.secret_key = settings.SECRET_KEY
    app.config["UPLOAD_FOLDER"] = upload_folder
    
    #--- CARREGA O STATE
    app.extensions["state"] = AppState()

    #--- CARREGA CONFIGURAÇÕES EXTERNAS
    cfg = load_yaml(str(base / "configs" / "database.yaml"))
    app.config["TEACHER_PASSWORD_HASH"] = cfg["teacher"]["password_hash"]
    
    
    #--- FIREBASE 
    # --- Firebase do YAML (normalize) ---
    fb = cfg.get("firebase", {}) if isinstance(cfg, dict) else {}
    db_url = (fb.get("databaseURL") or "").strip()
    raw_bucket = (fb.get("storageBucket") or "").strip()
    cred_rel = (fb.get("pathToServiceAccount") or "").strip()

    # normaliza: aceita "gs://nome" ou "nome" ou "nome.appspot.com"
    if raw_bucket.startswith("gs://"):
        raw_bucket = raw_bucket[5:]
    if raw_bucket and not raw_bucket.endswith(".appspot.com"):
        raw_bucket = f"{raw_bucket}.appspot.com"

    # resolve caminho do JSON
    cred_path = None
    if cred_rel:
        p = Path(cred_rel)
        if not p.is_absolute():
            p = base / "configs" / cred_rel
        cred_path = str(p.resolve())

    # inicializa Firebase
    try:
        if not (db_url and raw_bucket and cred_path):
            raise ValueError("Campos do Firebase ausentes/invalidos em configs/database.yaml")

        db, storage_bucket = init_firebase(
            cred_path=cred_path,
            database_url=db_url,
            storage_bucket=raw_bucket,
        )

        # (re)pega bucket explicitamente por nome e valida existência
        try:
            from firebase_admin import storage as fa_storage
            bucket_obj = fa_storage.bucket(raw_bucket)
            exists = bucket_obj.exists()
        except Exception:
            bucket_obj = storage_bucket  # fallback no default
            exists = None  # desconhecido

        app.extensions["firebase_db"] = db
        app.extensions["firebase_bucket"] = bucket_obj
        app.config["FIREBASE_META"] = {
            "databaseURL": db_url,
            "storageBucket": raw_bucket,
            "serviceAccountPath": cred_path,
            "bucket_exists_at_boot": exists,
        }
        app.logger.info("Firebase inicializado via database.yaml (bucket=%s; exists=%s)", raw_bucket, exists)
    except Exception:
        app.logger.exception("Falha ao inicializar Firebase.")
        app.extensions["firebase_db"] = None
        app.extensions["firebase_bucket"] = None
        app.config["FIREBASE_META"] = {
            "databaseURL": db_url,
            "storageBucket": raw_bucket,
            "serviceAccountPath": cred_path,
            "bucket_exists_at_boot": False,
        }
            
    
    
    #--- CAMERA
    camera_cfg_path = base / "configs" / "camera.yaml"
    if camera_cfg_path.exists():
        cam_cfg = load_yaml(str(camera_cfg_path)) or {}
        app.config["CAMERA_RTSP_URL"] = cam_cfg.get("rtsp_url") or None
        app.config["CAMERA_LOCAL_INDEX"] = int(cam_cfg.get("local_index") or 0)
        app.logger.info(f"camera.yaml carregado de {camera_cfg_path}")
    else:
        app.logger.warning(f"camera.yaml não encontrado em {camera_cfg_path}; usando defaults")
        app.config.setdefault("CAMERA_RTSP_URL", None)
        app.config.setdefault("CAMERA_LOCAL_INDEX", 0)

    # Inicializa a câmera com valores da config
    app.extensions["camera"] = CameraManager(
        rtsp_url=app.config["CAMERA_RTSP_URL"],
        local_index=app.config["CAMERA_LOCAL_INDEX"],
    )

    @app.teardown_appcontext
    def _release_camera(_exc):
        cam = app.extensions.get("camera")
        if cam:
            cam.release()
            
    #--- BUCKET?
    app.config.setdefault("STORAGE_CLOUD_PREFIX", "static/images")


    #--- REGISTRA TODOS OS BLUEFRINTS
    register_all(app)


    #--- CARREGA O CACHE INICIAL
    with app.app_context():
        reload_database_cache()


    app.logger.info(f"template_folder = {template_folder}")
    app.logger.info(f"static_folder   = {static_folder}")
    app.logger.info(f"UPLOAD_FOLDER   = {upload_folder}")
    
    print("Vai sair de 'app.py'")
    
    return app

if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=8000, debug=True)

print("Saiu de 'app.py'")