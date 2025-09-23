"""
Módulo de integração com o sistema principal de reconhecimento facial
"""

import os
import sys
from typing import Optional, Dict, Any
import logging

# Adiciona o diretório raiz ao path para importações
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from .config import get_config, is_module_enabled
from .database import get_database
from .endpoints import register_test_endpoints

logger = logging.getLogger(__name__)

class TestModuleIntegration:
    """Classe para integração do módulo de testes com o sistema principal"""
    
    def __init__(self, app, camera_manager, database_cache):
        """Inicializa integração do módulo"""
        self.app = app
        self.camera_manager = camera_manager
        self.database_cache = database_cache
        self.test_endpoints = None
        self.enabled = False
        
        # Verifica se o módulo está habilitado
        if is_module_enabled():
            self._initialize_module()
        else:
            logger.info("Módulo de testes desabilitado")
    
    def _initialize_module(self):
        """Inicializa o módulo de testes"""
        try:
            # Valida configurações
            config = get_config()
            errors = self._validate_configuration(config)
            
            if errors:
                logger.error(f"Erro na configuração do módulo: {errors}")
                return
            
            # Cria diretórios necessários
            self._ensure_directories(config.base_directory)
            
            # Inicializa banco de dados
            self._initialize_database()
            
            # Registra endpoints
            self.test_endpoints = register_test_endpoints(
                self.app, self.camera_manager, self.database_cache
            )
            
            self.enabled = True
            logger.info("Módulo de testes inicializado com sucesso")
            
        except Exception as e:
            logger.error(f"Erro ao inicializar módulo de testes: {e}")
            self.enabled = False
    
    def _validate_configuration(self, config) -> Dict[str, str]:
        """Valida configurações do módulo"""
        errors = {}
        
        # Valida diretório base
        if not config.base_directory:
            errors['base_directory'] = "Diretório base não configurado"
        
        # Valida threshold
        if not (0.0 <= config.default_threshold <= 1.0):
            errors['default_threshold'] = "Threshold deve estar entre 0.0 e 1.0"
        
        # Valida zoom
        if config.default_zoom < 1.0:
            errors['default_zoom'] = "Zoom deve ser >= 1.0"
        
        # Valida tolerância
        if config.max_tolerance_seconds < 0:
            errors['max_tolerance_seconds'] = "Tolerância não pode ser negativa"
        
        return errors
    
    def _ensure_directories(self, base_dir: str):
        """Garante que os diretórios necessários existam"""
        try:
            os.makedirs(base_dir, exist_ok=True)
            logger.info(f"Diretório base criado: {base_dir}")
        except Exception as e:
            logger.error(f"Erro ao criar diretório base: {e}")
            raise
    
    def _initialize_database(self):
        """Inicializa conexão com banco de dados"""
        try:
            db = get_database()
            if not db.connect():
                raise Exception("Falha ao conectar com banco de dados")
            logger.info("Conexão com banco de dados estabelecida")
        except Exception as e:
            logger.error(f"Erro ao inicializar banco de dados: {e}")
            raise
    
    def is_enabled(self) -> bool:
        """Verifica se o módulo está habilitado"""
        return self.enabled
    
    def get_status(self) -> Dict[str, Any]:
        """Retorna status do módulo"""
        config = get_config()
        
        return {
            'enabled': self.enabled,
            'config': {
                'base_directory': config.base_directory,
                'max_tolerance_seconds': config.max_tolerance_seconds,
                'default_threshold': config.default_threshold,
                'default_zoom': config.default_zoom,
                'max_file_size_mb': config.max_file_size_mb,
                'allowed_extensions': config.allowed_extensions,
                'auto_cleanup_days': config.auto_cleanup_days
            },
            'database_connected': self._check_database_connection(),
            'directories_created': os.path.exists(config.base_directory)
        }
    
    def _check_database_connection(self) -> bool:
        """Verifica se a conexão com banco está ativa"""
        try:
            db = get_database()
            return db.connection and db.connection.is_connected()
        except:
            return False
    
    def enable(self) -> bool:
        """Habilita o módulo"""
        try:
            from .config import enable_module
            if enable_module():
                self._initialize_module()
                return True
            return False
        except Exception as e:
            logger.error(f"Erro ao habilitar módulo: {e}")
            return False
    
    def disable(self) -> bool:
        """Desabilita o módulo"""
        try:
            from .config import disable_module
            self.enabled = False
            return disable_module()
        except Exception as e:
            logger.error(f"Erro ao desabilitar módulo: {e}")
            return False
    
    def reload_config(self) -> bool:
        """Recarrega configurações do módulo"""
        try:
            from .config import get_config_manager
            config_manager = get_config_manager()
            config_manager._load_config()
            
            if is_module_enabled() and not self.enabled:
                self._initialize_module()
            elif not is_module_enabled() and self.enabled:
                self.enabled = False
            
            return True
        except Exception as e:
            logger.error(f"Erro ao recarregar configurações: {e}")
            return False

def integrate_test_module(app, camera_manager, database_cache) -> Optional[TestModuleIntegration]:
    """
    Função principal para integrar o módulo de testes com o sistema principal
    
    Args:
        app: Instância da aplicação Flask
        camera_manager: Gerenciador de câmeras
        database_cache: Cache do banco de dados
    
    Returns:
        Instância da integração ou None se desabilitado
    """
    try:
        integration = TestModuleIntegration(app, camera_manager, database_cache)
        
        if integration.is_enabled():
            logger.info("Módulo de testes integrado com sucesso")
            return integration
        else:
            logger.info("Módulo de testes não foi integrado (desabilitado)")
            return None
            
    except Exception as e:
        logger.error(f"Erro ao integrar módulo de testes: {e}")
        return None

def get_module_status() -> Dict[str, Any]:
    """Retorna status do módulo de testes"""
    try:
        if is_module_enabled():
            config = get_config()
            return {
                'enabled': True,
                'config': config.to_dict(),
                'database_connected': get_database().connection and get_database().connection.is_connected(),
                'directories_created': os.path.exists(config.base_directory)
            }
        else:
            return {
                'enabled': False,
                'config': None,
                'database_connected': False,
                'directories_created': False
            }
    except Exception as e:
        logger.error(f"Erro ao obter status do módulo: {e}")
        return {
            'enabled': False,
            'error': str(e)
        }

# Função de conveniência para verificar se o módulo está ativo
def is_test_module_active() -> bool:
    """Verifica se o módulo de testes está ativo"""
    return is_module_enabled()

# Função para obter configuração atual
def get_current_config():
    """Retorna configuração atual do módulo"""
    return get_config()
