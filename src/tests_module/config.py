"""
Sistema de configuração para módulo de instrumentação e testes
"""

import os
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class TestModuleConfig:
    """Configurações do módulo de testes"""
    
    # Configurações básicas
    enabled: bool = True
    base_directory: str = "data/recognition_tests"
    max_tolerance_seconds: int = 30
    default_threshold: float = 0.6
    default_zoom: float = 1.0
    
    # Configurações de arquivo
    max_file_size_mb: int = 10
    allowed_extensions: list = None
    
    # Configurações de limpeza
    auto_cleanup_days: int = 90
    
    # Configurações de banco de dados
    db_host: str = "localhost"
    db_database: str = "facial_recognition"
    db_user: str = "root"
    db_password: str = ""
    
    def __post_init__(self):
        if self.allowed_extensions is None:
            self.allowed_extensions = ['jpg', 'jpeg', 'png', 'gif']
    
    @property
    def max_file_size_bytes(self) -> int:
        """Retorna tamanho máximo em bytes"""
        return self.max_file_size_mb * 1024 * 1024
    
    @property
    def allowed_extensions_set(self) -> set:
        """Retorna extensões como set"""
        return set(self.allowed_extensions)
    
    def to_dict(self) -> Dict[str, Any]:
        """Converte configuração para dicionário"""
        return {
            'enabled': self.enabled,
            'base_directory': self.base_directory,
            'max_tolerance_seconds': self.max_tolerance_seconds,
            'default_threshold': self.default_threshold,
            'default_zoom': self.default_zoom,
            'max_file_size_mb': self.max_file_size_mb,
            'allowed_extensions': ','.join(self.allowed_extensions),
            'auto_cleanup_days': self.auto_cleanup_days,
            'db_host': self.db_host,
            'db_database': self.db_database,
            'db_user': self.db_user,
            'db_password': self.db_password
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TestModuleConfig':
        """Cria configuração a partir de dicionário"""
        # Processa extensões
        extensions = data.get('allowed_extensions', 'jpg,jpeg,png,gif')
        if isinstance(extensions, str):
            extensions = [ext.strip() for ext in extensions.split(',')]
        
        return cls(
            enabled=bool(data.get('enabled', True)),
            base_directory=str(data.get('base_directory', 'data/recognition_tests')),
            max_tolerance_seconds=int(data.get('max_tolerance_seconds', 30)),
            default_threshold=float(data.get('default_threshold', 0.6)),
            default_zoom=float(data.get('default_zoom', 1.0)),
            max_file_size_mb=int(data.get('max_file_size_mb', 10)),
            allowed_extensions=extensions,
            auto_cleanup_days=int(data.get('auto_cleanup_days', 90)),
            db_host=str(data.get('db_host', 'localhost')),
            db_database=str(data.get('db_database', 'facial_recognition')),
            db_user=str(data.get('db_user', 'root')),
            db_password=str(data.get('db_password', ''))
        )

class ConfigManager:
    """Gerenciador de configurações do módulo"""
    
    def __init__(self, config_file: str = "tests_module_config.json"):
        """Inicializa gerenciador de configurações"""
        self.config_file = config_file
        self._config = None
        self._load_config()
    
    def _load_config(self):
        """Carrega configurações do arquivo"""
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self._config = TestModuleConfig.from_dict(data)
                logger.info(f"Configurações carregadas de {self.config_file}")
            else:
                self._config = TestModuleConfig()
                self._save_config()  # Cria arquivo com configurações padrão
                logger.info(f"Configurações padrão criadas em {self.config_file}")
        except Exception as e:
            logger.error(f"Erro ao carregar configurações: {e}")
            self._config = TestModuleConfig()
    
    def _save_config(self):
        """Salva configurações no arquivo"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self._config.to_dict(), f, indent=2, ensure_ascii=False)
            logger.info(f"Configurações salvas em {self.config_file}")
        except Exception as e:
            logger.error(f"Erro ao salvar configurações: {e}")
    
    def get_config(self) -> TestModuleConfig:
        """Retorna configuração atual"""
        return self._config
    
    def update_config(self, **kwargs) -> bool:
        """Atualiza configurações"""
        try:
            # Atualiza configurações
            for key, value in kwargs.items():
                if hasattr(self._config, key):
                    setattr(self._config, key, value)
                else:
                    logger.warning(f"Configuração desconhecida: {key}")
            
            # Salva no arquivo
            self._save_config()
            return True
        except Exception as e:
            logger.error(f"Erro ao atualizar configurações: {e}")
            return False
    
    def is_enabled(self) -> bool:
        """Verifica se o módulo está habilitado"""
        return self._config.enabled
    
    def enable_module(self) -> bool:
        """Habilita o módulo"""
        return self.update_config(enabled=True)
    
    def disable_module(self) -> bool:
        """Desabilita o módulo"""
        return self.update_config(enabled=False)
    
    def validate_config(self) -> Dict[str, str]:
        """Valida configurações e retorna erros"""
        errors = {}
        
        # Valida diretório base
        if not self._config.base_directory:
            errors['base_directory'] = "Diretório base não pode estar vazio"
        elif not os.path.exists(self._config.base_directory):
            try:
                os.makedirs(self._config.base_directory, exist_ok=True)
            except Exception as e:
                errors['base_directory'] = f"Não foi possível criar diretório: {e}"
        
        # Valida threshold
        if not (0.0 <= self._config.default_threshold <= 1.0):
            errors['default_threshold'] = "Threshold deve estar entre 0.0 e 1.0"
        
        # Valida zoom
        if self._config.default_zoom < 1.0:
            errors['default_zoom'] = "Zoom deve ser >= 1.0"
        
        # Valida tolerância
        if self._config.max_tolerance_seconds < 0:
            errors['max_tolerance_seconds'] = "Tolerância não pode ser negativa"
        
        # Valida tamanho de arquivo
        if self._config.max_file_size_mb <= 0:
            errors['max_file_size_mb'] = "Tamanho máximo deve ser > 0"
        
        # Valida extensões
        if not self._config.allowed_extensions:
            errors['allowed_extensions'] = "Pelo menos uma extensão deve ser permitida"
        
        # Valida dias de limpeza
        if self._config.auto_cleanup_days < 0:
            errors['auto_cleanup_days'] = "Dias de limpeza não podem ser negativos"
        
        return errors
    
    def get_database_config(self) -> Dict[str, str]:
        """Retorna configurações de banco de dados"""
        return {
            'host': self._config.db_host,
            'database': self._config.db_database,
            'user': self._config.db_user,
            'password': self._config.db_password
        }
    
    def reset_to_defaults(self) -> bool:
        """Reseta configurações para padrões"""
        try:
            self._config = TestModuleConfig()
            self._save_config()
            return True
        except Exception as e:
            logger.error(f"Erro ao resetar configurações: {e}")
            return False

# Instância global do gerenciador de configurações
_config_manager = None

def get_config_manager() -> ConfigManager:
    """Retorna instância global do gerenciador de configurações"""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager

def get_config() -> TestModuleConfig:
    """Retorna configuração atual"""
    return get_config_manager().get_config()

def is_module_enabled() -> bool:
    """Verifica se o módulo está habilitado"""
    return get_config_manager().is_enabled()

def enable_module() -> bool:
    """Habilita o módulo"""
    return get_config_manager().enable_module()

def disable_module() -> bool:
    """Desabilita o módulo"""
    return get_config_manager().disable_module()

def update_config(**kwargs) -> bool:
    """Atualiza configurações"""
    return get_config_manager().update_config(**kwargs)

def validate_config() -> Dict[str, str]:
    """Valida configurações"""
    return get_config_manager().validate_config()

# Configurações de ambiente
def load_from_env():
    """Carrega configurações de variáveis de ambiente"""
    config_manager = get_config_manager()
    
    env_mappings = {
        'TESTS_MODULE_ENABLED': ('enabled', lambda x: x.lower() == 'true'),
        'TESTS_BASE_DIRECTORY': ('base_directory', str),
        'TESTS_MAX_TOLERANCE': ('max_tolerance_seconds', int),
        'TESTS_DEFAULT_THRESHOLD': ('default_threshold', float),
        'TESTS_DEFAULT_ZOOM': ('default_zoom', float),
        'TESTS_MAX_FILE_SIZE': ('max_file_size_mb', int),
        'TESTS_ALLOWED_EXTENSIONS': ('allowed_extensions', lambda x: [ext.strip() for ext in x.split(',')]),
        'TESTS_AUTO_CLEANUP': ('auto_cleanup_days', int),
        'TESTS_DB_HOST': ('db_host', str),
        'TESTS_DB_DATABASE': ('db_database', str),
        'TESTS_DB_USER': ('db_user', str),
        'TESTS_DB_PASSWORD': ('db_password', str)
    }
    
    updates = {}
    for env_var, (config_key, converter) in env_mappings.items():
        value = os.getenv(env_var)
        if value is not None:
            try:
                updates[config_key] = converter(value)
            except Exception as e:
                logger.warning(f"Erro ao converter {env_var}: {e}")
    
    if updates:
        config_manager.update_config(**updates)
        logger.info("Configurações carregadas de variáveis de ambiente")

# Carrega configurações de ambiente na importação
load_from_env()
