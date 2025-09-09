from flask import Blueprint

extension_bp = Blueprint("extension", __name__) 

from . import routes