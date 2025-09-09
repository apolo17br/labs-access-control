"""
WSGI entrypoint for production servers (e.g., gunicorn, uWSGI).
Usage example:
  gunicorn -w 2 -b 0.0.0.0:8000 wsgi:app

It ensures the project root is on sys.path so that `import src.*` works.
"""
print("[INICIANDO TESTADOR DE ROTAS]")
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Ensure project root is importable (so `src` package is found)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Optional: set environment variables (edit as needed)
os.environ.setdefault("FLASK_ENV", "production")
# os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS", "/path/to/credentials.json")

from src.app import create_app  # noqa: E402

app = create_app()

# Optional lightweight healthcheck
@app.route("/_health", methods=["GET"])
def _health():
    return {"status": "ok"}
