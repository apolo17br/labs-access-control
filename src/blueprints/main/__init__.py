from flask import Blueprint

# nome do blueprint (primeiro arg) será o prefixo dos endpoints: "main.*"
main_bp = Blueprint("main", __name__)

from . import routes  # mantém as rotas registradas
