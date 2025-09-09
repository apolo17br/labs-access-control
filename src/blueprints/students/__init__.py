from flask import Blueprint

# nome do blueprint (primeiro arg) será o prefixo dos endpoints: "main.*"
students_bp = Blueprint("students", __name__)

from . import routes  # mantém as rotas registradas
