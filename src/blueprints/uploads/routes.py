#upload, uploaded_file, capture, check_image
from . import uploads_bp  # importa o objeto criado no __init__.py

print("Acessou as rotas de 'uploads'")

@uploads_bp.route("/")
def home():
    return "OK - uplods"