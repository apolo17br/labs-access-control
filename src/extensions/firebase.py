 # init do Firebase (db, bucket)
from __future__ import annotations
import firebase_admin
from firebase_admin import credentials
from firebase_admin import db
from firebase_admin import db as admin_db
from firebase_admin import storage
from firebase_admin import firestore
import traceback
# Import configurations from the new settings module
from src.config import settings
from pathlib import Path
from . import extension_bp

# Carrega as configurações do Firebase -- REMOVED, now in settings
# current_dir = os.path.dirname(os.path.abspath(__file__))
# config_file_path = os.path.join(current_dir, "configs", "database.yaml")
# config = load_yaml(config_file_path)

# TEACHER_PASSWORD_HASH = config["teacher"]["password_hash"] -- REMOVED, now in settings

# Initialize Firebase
@extension_bp.route("/api/firebase_status", methods=["GET"])
def firebase_status():
    db = current_app.extensions.get("firebase_db")
    bucket = current_app.extensions.get("firebase_bucket")
    meta = current_app.config.get("FIREBASE_META", {}) or {}

    # Info não sensível do service account
    sa_path = meta.get("serviceAccountPath")
    sa_info = {}
    if sa_path and Path(sa_path).exists():
        try:
            with open(sa_path, "r", encoding="utf-8") as f:
                j = json.load(f)
            sa_info = {"project_id": j.get("project_id"), "client_email": j.get("client_email")}
        except Exception as e:
            sa_info = {"error": f"Falha ao ler credencial: {e}"}

    # Testes em tempo real
    # RTDB
    db_can_read, db_error = False, None
    if db:
        try:
            _ = db.reference("/").get()
            db_can_read = True
        except Exception as e:
            db_error = str(e)[:300]

    # Storage
    bucket_name = getattr(bucket, "name", None) or meta.get("storageBucket")
    bucket_exists, bucket_error = None, None
    if bucket_name:
        try:
            from firebase_admin import storage as fa_storage
            chk = fa_storage.bucket(bucket_name)
            bucket_exists = chk.exists()  # chamada real à API
        except Exception as e:
            bucket_error = str(e)[:300]

    return jsonify({
        "using_credentials": bool(sa_path),
        "service_account": sa_info,
        "rtdb": {
            "ok": bool(db), "can_read_root": db_can_read, "error": db_error,
            "url": meta.get("databaseURL"),
        },
        "storage": {
            "ok": bool(bucket_name), "bucket": bucket_name,
            "bucket_exists": bucket_exists, "error": bucket_error,
        },
        "meta_at_boot": {"bucket_exists_at_boot": meta.get("bucket_exists_at_boot")},
    })