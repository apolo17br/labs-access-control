from fastapi import APIRouter, HTTPException, Depends
from firebase_admin import auth
from ..models.user import User, UserUpdate
from typing import List
import jwt
import os
from dotenv import load_dotenv

load_dotenv()

router = APIRouter(prefix="/access", tags=["access"])

# Configuração do JWT
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "your-secret-key")
ALGORITHM = "HS256"

async def get_current_user(token: str) -> User:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Token inválido")
        
        user = auth.get_user(user_id)
        return User(
            id=user.uid,
            email=user.email,
            name=user.display_name,
            role=user.custom_claims.get("role", "user")
        )
    except Exception as e:
        raise HTTPException(status_code=401, detail="Token inválido")

async def get_current_admin(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Acesso negado. Apenas administradores podem realizar esta ação."
        )
    return current_user

@router.get("/users", response_model=List[User])
async def list_users(current_user: User = Depends(get_current_admin)):
    try:
        # Listar todos os usuários
        page = auth.list_users()
        users = []
        for user in page.users:
            users.append(User(
                id=user.uid,
                email=user.email,
                name=user.display_name,
                role=user.custom_claims.get("role", "user")
            ))
        return users
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/users/{user_id}", response_model=User)
async def get_user(user_id: str, current_user: User = Depends(get_current_admin)):
    try:
        user = auth.get_user(user_id)
        return User(
            id=user.uid,
            email=user.email,
            name=user.display_name,
            role=user.custom_claims.get("role", "user")
        )
    except Exception as e:
        raise HTTPException(status_code=404, detail="Usuário não encontrado")

@router.put("/users/{user_id}", response_model=User)
async def update_user(
    user_id: str,
    user_update: UserUpdate,
    current_user: User = Depends(get_current_admin)
):
    try:
        # Atualizar usuário no Firebase
        auth.update_user(
            user_id,
            display_name=user_update.name,
            email=user_update.email,
            password=user_update.password
        )
        
        # Atualizar role se fornecida
        if user_update.role:
            auth.set_custom_user_claims(user_id, {"role": user_update.role})
        
        # Buscar usuário atualizado
        user = auth.get_user(user_id)
        return User(
            id=user.uid,
            email=user.email,
            name=user.display_name,
            role=user.custom_claims.get("role", "user")
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.delete("/users/{user_id}")
async def delete_user(user_id: str, current_user: User = Depends(get_current_admin)):
    try:
        auth.delete_user(user_id)
        return {"message": "Usuário deletado com sucesso"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) 