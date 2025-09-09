#home, add_info, success, page_not_found

# src/blueprints/main/routes.py
from . import main_bp  # importa o objeto criado no __init__.py

print("Acessou as rotas de 'main'")

@main_bp.route("/")
def home():
    return "OK - home"

# se precisar de templates, **não** use template_folder aqui; deixe o Flask usar
# o template_folder global da app, ou crie templates específicos do blueprint
# em src/blueprints/main/templates e adicione template_folder="templates" lá no __init__.py
