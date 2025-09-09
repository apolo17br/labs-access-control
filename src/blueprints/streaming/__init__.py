from flask import Blueprint

streaming_bp = Blueprint("streaming", __name__)  # endpoints: "streaming.*"

from . import routes