from flask import Blueprint

auth_bp = Blueprint("auth", __name__)  # endpoints: "auth.*"

from . import routes