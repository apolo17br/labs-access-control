import firebase_admin
from firebase_admin import credentials, db, storage
import traceback

# Import settings required for initialization
from src.config import settings

# Module-level variables to hold the initialized instances
db_instance = None
bucket_instance = None
_initialized = False

def initialize_firebase():
    """Initializes the Firebase Admin SDK using settings and sets module-level variables."""
    global db_instance, bucket_instance, _initialized

    if _initialized:
        print("Firebase já inicializado.")
        return db_instance, bucket_instance

    print("Inicializando Firebase Admin SDK...")
    try:
        if settings.SERVICE_ACCOUNT_KEY_PATH:
            cred = credentials.Certificate(settings.SERVICE_ACCOUNT_KEY_PATH)
            firebase_admin.initialize_app(
                cred,
                {
                    "databaseURL": settings.DATABASE_URL,
                    "storageBucket": settings.STORAGE_BUCKET,
                },
            )
            db_instance = db.reference()
            bucket_instance = storage.bucket()
            _initialized = True
            print("Firebase inicializado com sucesso!")
            print(f"  Database URL: {settings.DATABASE_URL}")
            print(f"  Storage Bucket: {settings.STORAGE_BUCKET}")
            # print(f"  DB Instance Type: {type(db_instance)}")
            # print(f"  Bucket Instance Type: {type(bucket_instance)}")
        else:
            print("ERRO CRÍTICO: Caminho da chave de serviço Firebase não configurado ou inválido. Firebase não inicializado.")
            db_instance = None
            bucket_instance = None

    except ValueError as ve:
        # Handle case where Firebase might already be initialized elsewhere (e.g., during tests or multiple calls)
        if "The default Firebase app already exists" in str(ve):
            print("AVISO: Tentativa de reinicializar Firebase App existente. Usando instância existente.")
            # Attempt to get existing instances if possible (might not work reliably)
            try:
                 # Check if default app exists before getting references
                 if firebase_admin._DEFAULT_APP_NAME in firebase_admin._apps:
                     default_app = firebase_admin.get_app()
                     db_instance = db.reference(app=default_app)
                     bucket_instance = storage.bucket(app=default_app)
                     _initialized = True
                     print("Instâncias existentes do Firebase recuperadas.")
                 else:
                    raise RuntimeError("Default app indicated but not found in _apps registry.")
            except Exception as get_instance_err:
                 print(f"ERRO: Falha ao obter instâncias existentes do Firebase após erro de inicialização: {get_instance_err}")
                 db_instance = None
                 bucket_instance = None
                 _initialized = False # Mark as not successfully initialized here
        else:
            print(f"Erro CRÍTICO de valor ao inicializar Firebase: {ve}")
            traceback.print_exc()
            db_instance = None
            bucket_instance = None
            _initialized = False
    except Exception as e:
        print(f"Erro CRÍTICO geral ao inicializar Firebase: {e}")
        traceback.print_exc()
        db_instance = None
        bucket_instance = None
        _initialized = False

    return db_instance, bucket_instance

# You might want to call initialize_firebase() here directly
# if you want the module import to trigger initialization,
# or call it explicitly from app.py.
# Calling it here simplifies imports later.
# initialize_firebase() 