#switch_camera, set_anti_spoofing, toggle_zoom_route (rota /set_zoom_level), set_thresholds, 
# set_preprocess_with_zoom, set_thresholds_real_time, check_camera_routes
from . import api_bp  # importa o objeto criado no __init__.py
from flask import request, jsonify, current_app
import json
from pathlib import Path

print("Acessou as rotas de 'API'")

from flask import jsonify, current_app
from . import api_bp
from src.services.cache import reload_database_cache

@api_bp.route("/_state_debug", methods=["GET"])
def _state_debug():
    s = current_app.extensions["state"]
    return jsonify({
        "zoom_factor": s.zoom_factor,
        "threshold_zoom": s.threshold_zoom,
        "threshold_normal": s.threshold_normal,
        "preprocess_with_zoom": s.preprocess_with_zoom,
        "recognized_events_len": len(s.recognized_events),
    })
    
#--- ROTA FIREBASE/BANCO DE DADOS/DATABASE
@api_bp.route("/api/firebase_status", methods=["GET"])
def firebase_status():
    db = current_app.extensions.get("firebase_db")
    bucket = current_app.extensions.get("firebase_bucket")
    meta = current_app.config.get("FIREBASE_META", {}) or {}

    info = {
        "databaseURL": meta.get("databaseURL"),
        "storageBucket": getattr(bucket, "name", None) or meta.get("storageBucket"),
        "serviceAccountPath": meta.get("serviceAccountPath"),
        "serviceAccount": {},   # será preenchido com project_id e client_email (sem segredos)
    }

    # Carrega info NÃO-sensível do JSON de credencial (project_id, client_email)
    cred_path = meta.get("serviceAccountPath")
    if cred_path and Path(cred_path).exists():
        try:
            with open(cred_path, "r", encoding="utf-8") as f:
                cred_json = json.load(f)
            info["serviceAccount"] = {
                "project_id": cred_json.get("project_id"),
                "client_email": cred_json.get("client_email"),
            }
        except Exception as e:
            info["serviceAccount"] = {"error": f"Falha ao ler credencial: {e}"}

    # Teste RTDB (read)
    db_can_read, db_error = False, None
    if db:
        try:
            _ = db.reference("/").get()
            db_can_read = True
        except Exception as e:
            db_error = str(e)[:300]  # limita tamanho

    # Teste Storage (exists)
    bucket_ok = bool(bucket)
    bucket_exists, bucket_error = None, None
    if bucket_ok:
        try:
            bucket_exists = bucket.exists()
        except Exception as e:
            bucket_error = str(e)[:300]

    return jsonify({
        "using_credentials": bool(cred_path),
        "rtdb": {
            "ok": bool(db),
            "can_read_root": db_can_read,
            "error": db_error,
            "url": info["databaseURL"],
        },
        "storage": {
            "ok": bucket_ok,
            "bucket": info["storageBucket"],
            "bucket_exists": bucket_exists,
            "error": bucket_error,
        },
        "service_account": info["serviceAccount"],   # mostra project_id/client_email (sem chave)
        "service_account_path": info["serviceAccountPath"],  # para conferência
    })
    

#--- ROTAS DO CACHE
@api_bp.route("/reload_cache", methods=["POST"])
def api_reload_cache():
    cache = reload_database_cache()
    return jsonify({"users": len(cache)})



#--- ROTAS DA CÂMERA
@api_bp.route("/api/camera_status", methods=["GET"])
def camera_status():
    cam = current_app.extensions.get("camera")
    if not cam:
        return jsonify({"ok": False, "message": "CameraManager não inicializado"}), 500

    # tipo atual
    cam_type = getattr(cam, "current_camera_type", None)
    # se está aberto
    opened = False
    try:
        opened = bool(cam.current_camera and cam.current_camera.isOpened())
    except Exception:
        opened = False

    # extras
    local_index = getattr(cam, "local_index", 0)
    has_rtsp = bool(getattr(cam, "rtsp_url", None))

    return jsonify({
        "ok": True,
        "type": cam_type,
        "opened": opened,
        "local_index": local_index,
        "has_rtsp": has_rtsp,
    })

@api_bp.route("/switch_camera", methods=["POST"])
def switch_camera():
    try:
        # aceita JSON; se vier vazio, evita exception
        data = request.get_json(silent=True) or {}
        camera_type = data.get("camera_type")

        if camera_type not in ("local", "ip"):
            return jsonify({"success": False, "message": "Tipo de câmera inválido"}), 400

        cam = current_app.extensions.get("camera")
        if not cam:
            current_app.logger.error("CameraManager não inicializado (app.extensions['camera'] ausente).")
            return jsonify({"success": False, "message": "CameraManager não inicializado"}), 500

        # faz a troca
        cam.switch_camera(camera_type)

        # (opcional) persistir no estado
        state = current_app.extensions.get("state")
        if state:
            setattr(state, "current_camera_type", camera_type)

        return jsonify({"success": True, "message": f"Câmera alterada para {camera_type}"})
    except Exception as e:
        current_app.logger.exception("Erro ao trocar câmera")
        return jsonify({"success": False, "message": str(e)}), 500




#--- ROTA PADRÃO
@api_bp.route("/")
def home():
    return "OK - API"