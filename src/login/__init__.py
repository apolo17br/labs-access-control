"""
Pacote de autenticação e login do sistema de controle de acesso aos laboratórios.

Este pacote contém os módulos relacionados à autenticação e controle de acesso,
incluindo login de professores e funcionalidades relacionadas.

Módulos:
    - teacher_login: Contém a lógica de autenticação para professores
"""

# Versão do pacote
__version__ = '1.0.0'

# Importa o Blueprint do módulo de login do professor
from .teacher_login import teacher_bp

# Autor do pacote
__author__ = 'Caio Soares'

# Define explicitamente quais símbolos podem ser importados quando
# alguém usa 'from login import *'
__all__ = [
    'teacher_bp',
]