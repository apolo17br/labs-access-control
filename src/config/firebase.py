import os
import firebase_admin
from firebase_admin import credentials, firestore, storage, auth
from dotenv import load_dotenv
from src.config.settings import SERVICE_ACCOUNT_KEY_PATH, FIREBASE_STORAGE_BUCKET, FIREBASE_ADMIN_SDK_PATH

load_dotenv()

# Inicialização do Firebase
cred = credentials.Certificate(os.getenv("FIREBASE_CONFIG"))
firebase_admin.initialize_app(cred)

# Inicialização do Firestore
db = firestore.client()

def initialize_firebase():
    """
    Inicializa o Firebase Admin SDK com as credenciais do arquivo de serviço.
    
    Returns:
        firebase_admin.App: Aplicação Firebase inicializada
    """
    try:
        # Obtém o caminho do arquivo de credenciais do Firebase Admin SDK
        firebase_admin_sdk_path = os.getenv('FIREBASE_ADMIN_SDK_PATH')
        
        if not firebase_admin_sdk_path:
            raise ValueError("FIREBASE_ADMIN_SDK_PATH não está definido no arquivo .env")
            
        # Inicializa o Firebase Admin SDK
        cred = credentials.Certificate(firebase_admin_sdk_path)
        firebase_app = firebase_admin.initialize_app(cred)
        
        return firebase_app
        
    except Exception as e:
        raise Exception(f"Erro ao inicializar o Firebase Admin SDK: {str(e)}")

def verify_firebase_token(token: str) -> dict:
    """
    Verifica um token do Firebase Authentication.
    
    Args:
        token (str): Token JWT do Firebase
        
    Returns:
        dict: Dados do usuário decodificados do token
        
    Raises:
        auth.InvalidIdTokenError: Se o token for inválido
        auth.ExpiredIdTokenError: Se o token estiver expirado
        auth.RevokedIdTokenError: Se o token foi revogado
    """
    try:
        # Verifica o token
        decoded_token = auth.verify_id_token(token)
        return decoded_token
        
    except auth.InvalidIdTokenError:
        raise auth.InvalidIdTokenError("Token inválido")
    except auth.ExpiredIdTokenError:
        raise auth.ExpiredIdTokenError("Token expirado")
    except auth.RevokedIdTokenError:
        raise auth.RevokedIdTokenError("Token revogado")
    except Exception as e:
        raise Exception(f"Erro ao verificar token: {str(e)}")

def get_storage_bucket():
    """
    Retorna o bucket de armazenamento do Firebase.
    """
    return storage.bucket()

# Inicializa o Firebase e obtém o bucket
bucket = initialize_firebase() 