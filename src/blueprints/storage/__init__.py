from flask import Blueprint

storage_bp = Blueprint("storage", __name__)  # endpoints: "storage.*"

from . import routes