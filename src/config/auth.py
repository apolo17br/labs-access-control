from datetime import datetime, timedelta
import jwt
from src.config.settings import (
    JWT_SECRET_KEY,
    JWT_ALGORITHM,
    ACCESS_TOKEN_EXPIRE_MINUTES
)

def create_access_token(data: dict) -> str:
    """
    Cria um token JWT com os dados fornecidos.
    
    Args:
        data (dict): Dados a serem incluídos no token
        
    Returns:
        str: Token JWT gerado
    """
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return encoded_jwt

def verify_token(token: str) -> dict:
    """
    Verifica e decodifica um token JWT.
    
    Args:
        token (str): Token JWT a ser verificado
        
    Returns:
        dict: Dados decodificados do token
        
    Raises:
        jwt.InvalidTokenError: Se o token for inválido ou expirado
    """
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise jwt.InvalidTokenError("Token expirado")
    except jwt.JWTError:
        raise jwt.InvalidTokenError("Token inválido") 