#recognize, select_class
from . import recognition_bp  # importa o objeto criado no __init__.py

print("Acessou as rotas de 'recognition'")

@recognition_bp.route("/")
def home():
    return "OK - recognition"