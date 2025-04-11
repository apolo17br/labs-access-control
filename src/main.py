from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import auth, access
import firebase_admin
from firebase_admin import credentials
import os
from dotenv import load_dotenv

load_dotenv()

# Inicializar Firebase Admin SDK
cred = credentials.Certificate(os.getenv("FIREBASE_ADMIN_SDK_PATH"))
firebase_admin.initialize_app(cred)

app = FastAPI(
    title="Sistema de Controle de Acesso",
    description="API para gerenciamento de usuários e controle de acesso",
    version="1.0.0"
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, especifique as origens permitidas
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Incluir rotas
app.include_router(auth.router)
app.include_router(access.router)

@app.get("/")
async def root():
    return {
        "message": "Bem-vindo ao Sistema de Controle de Acesso",
        "docs": "/docs",
        "redoc": "/redoc"
    } 