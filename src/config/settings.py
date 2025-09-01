import os
from dotenv import load_dotenv
# Assuming load_yaml is available or needs to be moved/replicated
# If load_yaml is in utils.configuration, we need that import too.
# For now, let's assume utils.configuration is a top-level package.
try:
    from utils.configuration import load_yaml
except ImportError:
    print("AVISO: Não foi possível importar 'load_yaml' de 'utils.configuration'. Verifique a estrutura do projeto.")
    # Fallback basic yaml loader or raise error
    def load_yaml(path):
        import yaml
        try:
            with open(path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"ERRO: Falha ao carregar YAML (fallback): {e}")
            return {}

# Calculate paths relative to the project root
_current_dir_settings = os.path.dirname(os.path.abspath(__file__))
# Go up two levels from src/config to the project root
PROJECT_ROOT = os.path.abspath(os.path.join(_current_dir_settings, '..', '..'))

# Configuration file path
_config_file_path = os.path.join(PROJECT_ROOT, "configs", "database.yaml")

# Load YAML configuration
try:
    CONFIG = load_yaml(_config_file_path)
    if CONFIG is None: CONFIG = {} # Ensure CONFIG is a dict even if file is empty
except FileNotFoundError:
    print(f"ERRO: Arquivo de configuração não encontrado em {_config_file_path}")
    CONFIG = {} # Provide a default empty config or handle error appropriately
except Exception as e:
    print(f"ERRO: Falha ao carregar configuração de {_config_file_path}: {e}")
    CONFIG = {}

print(f"Configuração carregada de: {_config_file_path}")

# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()

# Configurações do Firebase
SERVICE_ACCOUNT_KEY_PATH = os.getenv('FIREBASE_ADMIN_SDK_PATH')
FIREBASE_STORAGE_BUCKET = os.getenv('FIREBASE_STORAGE_BUCKET')

# Configurações JWT
JWT_SECRET_KEY = os.getenv('JWT_SECRET_KEY')
JWT_ALGORITHM = os.getenv('JWT_ALGORITHM', 'HS256')
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv('ACCESS_TOKEN_EXPIRE_MINUTES', '30'))

# Configurações da aplicação
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

# Configurações de câmera
CAMERA_SETTINGS = {
    'width': 640,
    'height': 480,
    'fps': 30
}

# Configurações de detecção facial
FACE_DETECTION_SETTINGS = {
    'confidence_threshold': 0.6,
    'min_face_size': 20
}

# --- Application Settings ---
SECRET_KEY = CONFIG.get("flask", {}).get("secret_key", os.urandom(24)) # Use from config or generate random
if SECRET_KEY == os.urandom(24): # Check if it used the default fallback
    print("AVISO: SECRET_KEY não definida no config, usando valor aleatório temporário.")

# --- Teacher Settings ---
TEACHER_PASSWORD_HASH = CONFIG.get("teacher", {}).get("password_hash", None)
if not TEACHER_PASSWORD_HASH:
    print("AVISO: Hash da senha do professor (teacher.password_hash) não encontrado na configuração.")

# --- Firebase Settings ---
# Storing these here temporarily. They should move to src/database/firebase_config later.
_firebase_config = CONFIG.get("firebase", {})
SERVICE_ACCOUNT_PATH_RELATIVE = _firebase_config.get("pathToServiceAccount")
DATABASE_URL = _firebase_config.get("databaseURL")
STORAGE_BUCKET = _firebase_config.get("storageBucket")

# Construct absolute path for service account key
SERVICE_ACCOUNT_KEY_PATH = None
if SERVICE_ACCOUNT_PATH_RELATIVE:
    # Assumes the path in yaml is relative to the project root
    SERVICE_ACCOUNT_KEY_PATH = os.path.join(PROJECT_ROOT, SERVICE_ACCOUNT_PATH_RELATIVE)
    if not os.path.exists(SERVICE_ACCOUNT_KEY_PATH):
        print(f"AVISO: Arquivo de chave de serviço Firebase não encontrado em: {SERVICE_ACCOUNT_KEY_PATH}")
        SERVICE_ACCOUNT_KEY_PATH = None # Invalidate if not found
else:
    print("AVISO: Caminho para a chave de serviço Firebase (firebase.pathToServiceAccount) não definido em database.yaml")


# --- Directory Settings ---
# Define paths relative to project root for consistency
STATIC_FOLDER_REL = "static"
IMAGES_SUBDIR = "images"
RECOGNIZED_SUBDIR = "recognized"

# Relative paths (useful for url_for)
UPLOAD_FOLDER_REL = os.path.join(STATIC_FOLDER_REL, IMAGES_SUBDIR)
RECOGNIZED_FOLDER_REL = os.path.join(STATIC_FOLDER_REL, RECOGNIZED_SUBDIR)

# Absolute paths (useful for os functions like save, imread, makedirs)
UPLOAD_FOLDER_ABS = os.path.join(PROJECT_ROOT, UPLOAD_FOLDER_REL)
RECOGNIZED_FOLDER_ABS = os.path.join(PROJECT_ROOT, RECOGNIZED_FOLDER_REL)

# --- Create Directories ---
# Ensure necessary directories exist
try:
    os.makedirs(UPLOAD_FOLDER_ABS, exist_ok=True)
    os.makedirs(RECOGNIZED_FOLDER_ABS, exist_ok=True)
    print(f"Diretórios verificados/criados: {UPLOAD_FOLDER_ABS}, {RECOGNIZED_FOLDER_ABS}")
except OSError as e:
    print(f"ERRO: Não foi possível criar diretórios necessários: {e}")

# --- Other Constants ---
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}

print("Módulo de configurações carregado.")

# Configurações do Firebase
firebase_private_key_env = os.getenv("FIREBASE_PRIVATE_KEY")
FIREBASE_CONFIG = {
    "type": "service_account",
    "project_id": os.getenv("FIREBASE_PROJECT_ID"),
    "private_key_id": os.getenv("FIREBASE_PRIVATE_KEY_ID"),
    "private_key": firebase_private_key_env.replace("\\n", "\n") if firebase_private_key_env else None,
    "client_email": os.getenv("FIREBASE_CLIENT_EMAIL"),
    "client_id": os.getenv("FIREBASE_CLIENT_ID"),
    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
    "token_uri": "https://oauth2.googleapis.com/token",
    "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
    "client_x509_cert_url": os.getenv("FIREBASE_CLIENT_X509_CERT_URL")
}

if FIREBASE_CONFIG["private_key"] is None:
    print("ERRO CRÍTICO: A variável de ambiente FIREBASE_PRIVATE_KEY não está definida ou é nula. Verifique seu arquivo .env ou as configurações de ambiente.")
    # Considere levantar um erro se esta chave for absolutamente necessária para o funcionamento:
    # raise ValueError("FIREBASE_PRIVATE_KEY não está definida e é obrigatória.")

# Configurações da aplicação
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max-limit

# Configurações do modelo de face
FACE_DETECTION_MODEL = "models/face_detection_yunet_2023mar.onnx"
FACE_RECOGNITION_MODEL = "models/face_recognition_sface_2021dec.onnx"

# API Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
DEBUG = os.getenv("DEBUG", "False").lower() == "true"

# Security
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "your-secret-key")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Validação das variáveis de ambiente obrigatórias
required_env_vars = [
    "FIREBASE_ADMIN_SDK_PATH",
    "FIREBASE_STORAGE_BUCKET",
    "JWT_SECRET_KEY"
]

missing_vars = [var for var in required_env_vars if not os.getenv(var)]
if missing_vars:
    raise ValueError(f"Variáveis de ambiente obrigatórias não definidas: {', '.join(missing_vars)}") 


# Configurações Anti-Spoofing
ANTI_SPOOFING_ENABLED = True
ANTI_SPOOFING_THRESHOLD = 0.5
ANTI_SPOOFING_QUALITY_THRESHOLD = 0.7
ANTI_SPOOFING_DEPTH_THRESHOLD = 500
ANTI_SPOOFING_CONSISTENCY_THRESHOLD = 1000
ANTI_SPOOFING_LOG_SUSPICIOUS = True
ANTI_SPOOFING_SAVE_IMAGES = True