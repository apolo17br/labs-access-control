# src/config/settings.py
import os
from pathlib import Path

# Raiz do projeto (Path, não string)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Pastas padrão (relativas ao projeto)
TEMPLATE_FOLDER_REL = "src/template"
STATIC_FOLDER_REL = "src/static"

# Caminhos absolutos que o Flask/usos de OS precisam como str
UPLOAD_FOLDER_ABS = str(PROJECT_ROOT / "src" / "static" / "uploads")

# Segurança / modo
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret")
DEBUG = os.getenv("DEBUG", "False").lower() == "true"

# Uploads
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

# (Opcional) Modelos — mantenha se você usa em outros pontos
FACE_DETECTION_MODEL = "models/face_detection_yunet_2023mar.onnx"
FACE_RECOGNITION_MODEL = "models/face_recognition_sface_2021dec.onnx"
