#upload_database, get_signed_url, create_cloud_directories → src/services/storage.py
# src/services/storage.py
from __future__ import annotations
from flask import current_app
from pathlib import Path

def upload_database(filename: str) -> tuple[bool, str | None, str | None]:
    """
    Sobe um arquivo do UPLOAD_FOLDER para o Firebase Storage (GCS).
    Retorna (erro_ocorreu, mensagem_erro, cloud_path_ou_None).

    - Valida que o nome (sem extensão) é numérico.
    - Se não houver bucket, retorna sucesso (False) para não travar o fluxo,
      apenas sem cloud_path.
    """
    app = current_app
    upload_dir = Path(app.config["UPLOAD_FOLDER"])
    file_path = upload_dir / filename

    # valida nome: "12345.jpg" -> "12345".isdigit()
    if not file_path.stem.isdigit():
        return True, "O nome do arquivo deve ser um número", None

    if not file_path.exists():
        return True, "Arquivo não encontrado no sistema", None

    bucket = app.extensions.get("firebase_bucket")
    if not bucket:
        app.logger.warning("Bucket não disponível; pulando upload para a nuvem.")
        return False, None, None  # sem travar o fluxo

    try:
        cloud_prefix = app.config.get("STORAGE_CLOUD_PREFIX", "static/images")
        cloud_path = f"{cloud_prefix}/{filename}"

        blob = bucket.blob(cloud_path)
        blob.upload_from_filename(str(file_path))
        app.logger.info("Arquivo %s enviado ao bucket %s em %s", filename, getattr(bucket, "name", "?"), cloud_path)
        return False, None, cloud_path

    except Exception as e:
        app.logger.exception("Erro específico do Google Cloud Storage no upload")
        # Mantém comportamento "tolerante": considera OK localmente
        return False, None, None
