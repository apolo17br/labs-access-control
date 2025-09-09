# src/blueprints/__init__.py
"""
Central de blueprints do app.

Uso típico no create_app():
    from src.blueprints import register_all
    ...
    register_all(app)  # ou register_all(app, prefixes={'api': '/api'})
"""

from __future__ import annotations
from typing import Dict, Iterable, Tuple

# Importe os blueprints de cada módulo
from .main import main_bp
from .students import students_bp
from .uploads import uploads_bp
from .recognition import recognition_bp
from .streaming import streaming_bp
from .api import api_bp
from .storage import storage_bp
from .auth import auth_bp

# Lista “oficial” dos blueprints do projeto
ALL_BLUEPRINTS: Tuple = (
    main_bp,
    students_bp,
    uploads_bp,
    recognition_bp,
    streaming_bp,
    api_bp,
    storage_bp,
    auth_bp 
)

# Mapeia o nome (blueprint.name) → objeto (facilita configuração por nome)
BLUEPRINTS_BY_NAME = {bp.name: bp for bp in ALL_BLUEPRINTS}

__all__ = [
    "main_bp",
    "students_bp",
    "uploads_bp",
    "recognition_bp",
    "streaming_bp",
    "api_bp",
    "storage_bp",
    "auth_bp",
    "ALL_BLUEPRINTS",
    "BLUEPRINTS_BY_NAME",
    "register_all",
]


def register_all(app, prefixes: Dict[str, str] | None = None, only: Iterable[str] | None = None) -> None:
    """
    Registra todos (ou alguns) blueprints na app.

    Parâmetros:
        app: Flask
        prefixes: dict opcional { 'nome_do_blueprint': '/prefixo' }
                  Ex.: {'api': '/api', 'storage': '/storage'}
        only: iterável opcional com nomes de blueprints a serem registrados
              Ex.: only=('main','api')

    Observação:
        - O 'nome_do_blueprint' é o atributo bp.name definido ao criar o Blueprint,
          por ex.: Blueprint("api", __name__).
    """
    selected = BLUEPRINTS_BY_NAME
    if only:
        only = set(only)
        selected = {name: bp for name, bp in BLUEPRINTS_BY_NAME.items() if name in only}

    prefixes = prefixes or {}

    for name, bp in selected.items():
        url_prefix = prefixes.get(name)
        if url_prefix:
            app.register_blueprint(bp, url_prefix=url_prefix)
        else:
            app.register_blueprint(bp)
