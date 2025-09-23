"""
Módulo de acesso ao banco de dados para testes de reconhecimento facial
"""

import os
import uuid
import json
import mysql.connector
from mysql.connector import Error
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import logging

# Configuração de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TestDatabase:
    """Classe para gerenciar operações de banco de dados do módulo de testes"""
    
    def __init__(self, host='localhost', database='facial_recognition', user='root', password=''):
        """Inicializa conexão com o banco de dados"""
        self.host = host
        self.database = database
        self.user = user
        self.password = password
        self.connection = None
        
    def connect(self):
        """Estabelece conexão com o banco de dados"""
        try:
            self.connection = mysql.connector.connect(
                host=self.host,
                database=self.database,
                user=self.user,
                password=self.password,
                autocommit=False
            )
            if self.connection.is_connected():
                logger.info("Conexão com banco de dados estabelecida")
                return True
        except Error as e:
            logger.error(f"Erro ao conectar com banco de dados: {e}")
            return False
        return False
    
    def disconnect(self):
        """Fecha conexão com o banco de dados"""
        if self.connection and self.connection.is_connected():
            self.connection.close()
            logger.info("Conexão com banco de dados fechada")
    
    def execute_query(self, query: str, params: Tuple = None, fetch: bool = False) -> Optional[List[Dict]]:
        """Executa uma query SQL"""
        if not self.connection or not self.connection.is_connected():
            if not self.connect():
                return None
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            cursor.execute(query, params)
            
            if fetch:
                result = cursor.fetchall()
            else:
                result = cursor.rowcount
            
            self.connection.commit()
            cursor.close()
            return result
        except Error as e:
            logger.error(f"Erro ao executar query: {e}")
            self.connection.rollback()
            return None
    
    def create_test_session(self, title: str, description: str = "", operator_name: str = "",
                          **session_params) -> Optional[str]:
        """Cria uma nova sessão de teste"""
        session_id = str(uuid.uuid4())
        
        query = """
        INSERT INTO test_sessions (
            id, title, description, operator_name, camera_model, network_type,
            resolution_width, resolution_height, fps, codec, distance_meters,
            camera_height_cm, illuminance_lux, pose_type, background_type,
            occlusion_type, headwear_type, plurality, default_threshold,
            default_zoom, default_tolerance_seconds, notes
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        """
        
        params = (
            session_id, title, description, operator_name,
            session_params.get('camera_model'),
            session_params.get('network_type', 'USB'),
            session_params.get('resolution_width'),
            session_params.get('resolution_height'),
            session_params.get('fps'),
            session_params.get('codec'),
            session_params.get('distance_meters'),
            session_params.get('camera_height_cm'),
            session_params.get('illuminance_lux'),
            session_params.get('pose_type', 'frontal'),
            session_params.get('background_type', 'uniforme'),
            session_params.get('occlusion_type', 'nenhuma'),
            session_params.get('headwear_type', 'nenhum'),
            session_params.get('plurality', 'individual'),
            session_params.get('default_threshold', 0.600),
            session_params.get('default_zoom', 1.00),
            session_params.get('default_tolerance_seconds', 0),
            session_params.get('notes')
        )
        
        result = self.execute_query(query, params)
        if result is not None:
            return session_id
        return None
    
    def end_test_session(self, session_id: str) -> bool:
        """Finaliza uma sessão de teste"""
        query = "UPDATE test_sessions SET ended_at = NOW() WHERE id = %s"
        result = self.execute_query(query, (session_id,))
        return result is not None
    
    def save_test_image(self, relative_path: str, width: int, height: int, 
                       file_size: int = None) -> Optional[str]:
        """Salva informações de uma imagem de teste"""
        image_id = str(uuid.uuid4())
        
        query = """
        INSERT INTO test_images (id, relative_path, width, height, file_size_bytes)
        VALUES (%s, %s, %s, %s, %s)
        """
        
        params = (image_id, relative_path, width, height, file_size)
        result = self.execute_query(query, params)
        
        if result is not None:
            return image_id
        return None
    
    def save_test_attempt(self, session_id: str, image_id: str, 
                         claimed_identity: str = None, true_identity: str = None,
                         is_genuine: bool = None, **attempt_data) -> Optional[str]:
        """Salva uma tentativa de reconhecimento"""
        attempt_id = str(uuid.uuid4())
        
        query = """
        INSERT INTO test_attempts (
            id, session_id, image_id, claimed_identity, true_identity, is_genuine,
            camera_model, network_type, resolution_width, resolution_height, fps, codec,
            distance_meters, camera_height_cm, illuminance_lux, pose_type, background_type,
            occlusion_type, headwear_type, plurality, threshold, zoom, tolerance_seconds,
            similarity_score, distance_score, decision_accept, top1_identity, top1_score,
            liveness_score, liveness_decision, attack_type,
            capture_timestamp, frame_ready_timestamp, preprocessing_done_timestamp,
            inference_done_timestamp, comparison_done_timestamp, final_decision_timestamp,
            total_latency_ms, capture_latency_ms, transfer_latency_ms, decode_latency_ms,
            preprocessing_latency_ms, inference_latency_ms, search_latency_ms, ui_latency_ms,
            decision_in_tolerance, time_to_recognition_after_tolerance_ms,
            human_validated, human_correct, human_observations
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        """
        
        params = (
            attempt_id, session_id, image_id, claimed_identity, true_identity, is_genuine,
            attempt_data.get('camera_model'),
            attempt_data.get('network_type'),
            attempt_data.get('resolution_width'),
            attempt_data.get('resolution_height'),
            attempt_data.get('fps'),
            attempt_data.get('codec'),
            attempt_data.get('distance_meters'),
            attempt_data.get('camera_height_cm'),
            attempt_data.get('illuminance_lux'),
            attempt_data.get('pose_type'),
            attempt_data.get('background_type'),
            attempt_data.get('occlusion_type'),
            attempt_data.get('headwear_type'),
            attempt_data.get('plurality'),
            attempt_data.get('threshold'),
            attempt_data.get('zoom'),
            attempt_data.get('tolerance_seconds'),
            attempt_data.get('similarity_score'),
            attempt_data.get('distance_score'),
            attempt_data.get('decision_accept'),
            attempt_data.get('top1_identity'),
            attempt_data.get('top1_score'),
            attempt_data.get('liveness_score'),
            attempt_data.get('liveness_decision'),
            attempt_data.get('attack_type', 'none'),
            attempt_data.get('capture_timestamp'),
            attempt_data.get('frame_ready_timestamp'),
            attempt_data.get('preprocessing_done_timestamp'),
            attempt_data.get('inference_done_timestamp'),
            attempt_data.get('comparison_done_timestamp'),
            attempt_data.get('final_decision_timestamp'),
            attempt_data.get('total_latency_ms'),
            attempt_data.get('capture_latency_ms'),
            attempt_data.get('transfer_latency_ms'),
            attempt_data.get('decode_latency_ms'),
            attempt_data.get('preprocessing_latency_ms'),
            attempt_data.get('inference_latency_ms'),
            attempt_data.get('search_latency_ms'),
            attempt_data.get('ui_latency_ms'),
            attempt_data.get('decision_in_tolerance'),
            attempt_data.get('time_to_recognition_after_tolerance_ms'),
            attempt_data.get('human_validated', False),
            attempt_data.get('human_correct'),
            attempt_data.get('human_observations')
        )
        
        result = self.execute_query(query, params)
        if result is not None:
            return attempt_id
        return None
    
    def get_test_sessions(self, limit: int = 50, offset: int = 0) -> List[Dict]:
        """Recupera sessões de teste"""
        query = """
        SELECT * FROM test_sessions 
        ORDER BY started_at DESC 
        LIMIT %s OFFSET %s
        """
        return self.execute_query(query, (limit, offset), fetch=True) or []
    
    def get_test_attempts(self, session_id: str = None, limit: int = 100, offset: int = 0) -> List[Dict]:
        """Recupera tentativas de teste"""
        if session_id:
            query = """
            SELECT ta.*, ti.relative_path, ti.width, ti.height, ts.title as session_title
            FROM test_attempts ta
            JOIN test_images ti ON ta.image_id = ti.id
            JOIN test_sessions ts ON ta.session_id = ts.id
            WHERE ta.session_id = %s AND ta.soft_deleted = FALSE
            ORDER BY ta.created_at DESC
            LIMIT %s OFFSET %s
            """
            params = (session_id, limit, offset)
        else:
            query = """
            SELECT ta.*, ti.relative_path, ti.width, ti.height, ts.title as session_title
            FROM test_attempts ta
            JOIN test_images ti ON ta.image_id = ti.id
            JOIN test_sessions ts ON ta.session_id = ts.id
            WHERE ta.soft_deleted = FALSE
            ORDER BY ta.created_at DESC
            LIMIT %s OFFSET %s
            """
            params = (limit, offset)
        
        return self.execute_query(query, params, fetch=True) or []
    
    def update_attempt_validation(self, attempt_id: str, human_correct: bool, 
                                 observations: str = "") -> bool:
        """Atualiza validação humana de uma tentativa"""
        query = """
        UPDATE test_attempts 
        SET human_validated = TRUE, human_correct = %s, human_observations = %s
        WHERE id = %s
        """
        result = self.execute_query(query, (human_correct, observations, attempt_id))
        return result is not None
    
    def soft_delete_attempt(self, attempt_id: str) -> bool:
        """Exclusão suave de uma tentativa"""
        query = """
        UPDATE test_attempts 
        SET soft_deleted = TRUE, deleted_at = NOW()
        WHERE id = %s
        """
        result = self.execute_query(query, (attempt_id,))
        return result is not None
    
    def get_module_config(self, config_key: str = None) -> Dict[str, str]:
        """Recupera configurações do módulo"""
        if config_key:
            query = "SELECT config_key, config_value FROM test_module_config WHERE config_key = %s"
            result = self.execute_query(query, (config_key,), fetch=True)
        else:
            query = "SELECT config_key, config_value FROM test_module_config"
            result = self.execute_query(query, fetch=True)
        
        if result:
            return {row['config_key']: row['config_value'] for row in result}
        return {}
    
    def update_module_config(self, config_key: str, config_value: str) -> bool:
        """Atualiza configuração do módulo"""
        query = """
        INSERT INTO test_module_config (config_key, config_value) 
        VALUES (%s, %s)
        ON DUPLICATE KEY UPDATE config_value = %s, updated_at = NOW()
        """
        result = self.execute_query(query, (config_key, config_value, config_value))
        return result is not None

# Instância global do banco de dados
db_instance = None

def get_database() -> TestDatabase:
    """Retorna instância global do banco de dados"""
    global db_instance
    if db_instance is None:
        db_instance = TestDatabase()
    return db_instance
