#list_cloud_files, migrate_cloud_files, storage_diagnostics,
#api_cloud_files, download_cloud_file, test_cloud_file
from . import storage_bp  # importa o objeto criado no __init__.py
from flask import request, jsonify, url_for, current_app
from . import storage_bp
from src.services.storage import upload_database
from flask import render_template_string

print("Acessou as rotas de 'storage'")

@storage_bp.route("/")
def home():
    return "OK - storage"


@storage_bp.route("/api/upload_database", methods=["POST"])
def api_upload_database():
    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    if not filename:
        return jsonify({"success": False, "message": "Campo 'filename' é obrigatório"}), 400

    error, err_msg, cloud_path = upload_database(filename)

    # URL local sempre disponível, servida via /static
    local_url = url_for("static", filename=f"images/{filename}", _external=True)

    resp = {
        "success": not error,
        "message": None if not error else err_msg,
        "local_url": local_url,
        "cloud_path": cloud_path,  # None se não subiu à nuvem
        "bucket": getattr(current_app.extensions.get("firebase_bucket"), "name", None),
    }
    return jsonify(resp), (200 if not error else 400)

@storage_bp.route("/api/upload_database", methods=["GET"])
def upload_database_get_help():
    # Página simples para testar via navegador
    return render_template_string("""
        <!doctype html>
        <title>Teste upload_database</title>
        <h3>POST /api/upload_database</h3>
        <p>Informe o <code>filename</code> (o arquivo deve existir em UPLOAD_FOLDER).</p>
        <input id="fn" placeholder="ex.: 12345.jpg" />
        <button onclick="send()">Enviar</button>
        <pre id="out"></pre>
        <script>
        async function send(){
        const fn = document.getElementById('fn').value;
        const res = await fetch('/api/upload_database', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({filename: fn})
        });
        const j = await res.json();
        document.getElementById('out').textContent = JSON.stringify(j, null, 2);
        }
        </script>
        """)