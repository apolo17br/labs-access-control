"""
Módulo de Instrumentação e Testes para Sistema de Reconhecimento Facial

Este módulo fornece funcionalidades completas para:
- Captura e processamento de imagens para testes
- Registro de tentativas de reconhecimento
- Análise de métricas (acurácia, precisão, recall, FMR, FNMR, etc.)
- Auditoria e exportação de dados
- Configuração dinâmica de parâmetros de teste
"""

__version__ = "1.0.0"
__author__ = "Sistema de Reconhecimento Facial"

# Configuração do módulo
ENABLED = True  # Flag para ativar/desativar o módulo
BASE_DIR = "data/recognition_tests"
MAX_TOLERANCE_SECONDS = 30
DEFAULT_THRESHOLD = 0.6
DEFAULT_ZOOM = 1.0
