 # Importa todas as configurações do módulo settings
from .settings import *

# Configurações específicas que podem ser sobrescritas
__all__ = [
    'PROJECT_ROOT',
    'SECRET_KEY', 
    'DATABASE_URL',
    'STORAGE_BUCKET',
    'SERVICE_ACCOUNT_KEY_PATH',
    'UPLOAD_FOLDER_ABS',
    'RECOGNIZED_FOLDER_ABS',
    'ALLOWED_EXTENSIONS',
    'CAMERA_SETTINGS',
    'FACE_DETECTION_SETTINGS',
    'ANTI_SPOOFING_ENABLED',
    'ANTI_SPOOFING_THRESHOLD'
]