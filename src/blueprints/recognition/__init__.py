from flask import Blueprint

recognition_bp = Blueprint("recognition", __name__)  # endpoints: "recognition.*"

from . import routes