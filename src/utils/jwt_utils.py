import os
import jwt
from datetime import datetime, timedelta
from typing import Dict, Any
from dotenv import load_dotenv

# Carrega as variáveis de ambiente
load_dotenv()

# Configurações do JWT
JWT_SECRET_KEY = os.getenv('JWT_SECRET_KEY')
JWT_ALGORITHM = os.getenv('JWT_ALGORITHM', 'HS256')
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv('ACCESS_TOKEN_EXPIRE_MINUTES', '30'))

def create_access_token(data: Dict[str, Any]) -> str:
    """
    Cria um token JWT de acesso.
    
    Args:
        data (Dict[str, Any]): Dados a serem codificados no token
        
    Returns:
        str: Token JWT gerado
        
    Raises:
        ValueError: Se JWT_SECRET_KEY não estiver definido
    """
    if not JWT_SECRET_KEY:
        raise ValueError("JWT_SECRET_KEY não está definido no arquivo .env")
        
    # Cria uma cópia dos dados para não modificar o original
    to_encode = data.copy()
    
    # Define o tempo de expiração
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    
    # Gera o token
    encoded_jwt = jwt.encode(to_encode, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return encoded_jwt

def verify_token(token: str) -> Dict[str, Any]:
    """
    Verifica e decodifica um token JWT.
    
    Args:
        token (str): Token JWT a ser verificado
        
    Returns:
        Dict[str, Any]: Dados decodificados do token
        
    Raises:
        jwt.InvalidTokenError: Se o token for inválido
        jwt.ExpiredSignatureError: Se o token estiver expirado
    """
    try:
        if not JWT_SECRET_KEY:
            raise ValueError("JWT_SECRET_KEY não está definido no arquivo .env")
            
        # Decodifica o token
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return payload
        
    except jwt.ExpiredSignatureError:
        raise jwt.ExpiredSignatureError("Token expirado")
    except jwt.InvalidTokenError:
        raise jwt.InvalidTokenError("Token inválido")
    except Exception as e:
        raise Exception(f"Erro ao verificar token: {str(e)}") 