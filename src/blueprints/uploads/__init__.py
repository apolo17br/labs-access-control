from flask import Blueprint

uploads_bp = Blueprint("uploads", __name__)  # endpoints: "uploads.*"

from . import routes