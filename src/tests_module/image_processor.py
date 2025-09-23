"""
Processador de imagens para testes de reconhecimento facial
"""

import os
import cv2
import uuid
import time
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import logging

# Importa funções do sistema principal
from detection.face_matching import detect_faces, align_face, extract_features, match_face
from detection.anti_spoofing import anti_spoofing_detector

logger = logging.getLogger(__name__)

class ImageProcessor:
    """Classe para processar imagens e executar reconhecimento facial"""
    
    def __init__(self, base_dir: str = "data/recognition_tests"):
        """Inicializa o processador de imagens"""
        self.base_dir = base_dir
        self.ensure_directories()
    
    def ensure_directories(self):
        """Garante que os diretórios necessários existam"""
        today = datetime.now().strftime("%Y-%m-%d")
        daily_dir = os.path.join(self.base_dir, today)
        os.makedirs(daily_dir, exist_ok=True)
    
    def save_image_locally(self, image: np.ndarray, filename: str = None) -> Tuple[str, str]:
        """
        Salva imagem localmente e retorna caminho relativo e absoluto
        
        Args:
            image: Imagem OpenCV
            filename: Nome do arquivo (opcional, será gerado se não fornecido)
            
        Returns:
            Tuple[caminho_relativo, caminho_absoluto]
        """
        if filename is None:
            filename = f"{uuid.uuid4()}.jpg"
        
        # Cria diretório por data
        today = datetime.now().strftime("%Y-%m-%d")
        daily_dir = os.path.join(self.base_dir, today)
        os.makedirs(daily_dir, exist_ok=True)
        
        # Caminhos
        relative_path = os.path.join(today, filename)
        absolute_path = os.path.join(self.base_dir, relative_path)
        
        # Salva imagem
        success = cv2.imwrite(absolute_path, image)
        if not success:
            raise Exception(f"Falha ao salvar imagem: {absolute_path}")
        
        return relative_path, absolute_path
    
    def process_recognition_attempt(self, image: np.ndarray, database_cache: Dict,
                                  claimed_identity: str = None, threshold: float = 0.6,
                                  zoom: float = 1.0, tolerance_seconds: int = 0,
                                  check_spoofing: bool = False) -> Dict[str, Any]:
        """
        Processa uma tentativa de reconhecimento facial
        
        Args:
            image: Imagem OpenCV
            database_cache: Cache de embeddings do banco de dados
            claimed_identity: Identidade reclamada (opcional)
            threshold: Limiar de decisão
            zoom: Fator de zoom
            tolerance_seconds: Tolerância em segundos
            check_spoofing: Se deve verificar liveness
            
        Returns:
            Dicionário com resultados do processamento
        """
        start_time = time.time()
        timestamps = {}
        latencies = {}
        
        # Timestamp de captura
        timestamps['capture'] = datetime.now()
        
        # Aplica zoom se necessário
        processed_image = image.copy()
        if zoom > 1.0:
            processed_image = self._apply_zoom(processed_image, zoom)
        
        # Timestamp de frame pronto
        timestamps['frame_ready'] = datetime.now()
        latencies['capture'] = int((timestamps['frame_ready'] - timestamps['capture']).total_seconds() * 1000)
        
        # Detecta faces
        faces = detect_faces(processed_image)
        
        if not faces or len(faces) == 0:
            return self._create_failed_result("No face detected", timestamps, latencies)
        
        # Processa primeira face detectada
        face = faces[0]
        
        # Alinha face
        aligned_face = align_face(processed_image, face)
        if aligned_face is None:
            return self._create_failed_result("Face alignment failed", timestamps, latencies)
        
        # Timestamp de pré-processamento
        timestamps['preprocessing_done'] = datetime.now()
        latencies['preprocessing'] = int((timestamps['preprocessing_done'] - timestamps['frame_ready']).total_seconds() * 1000)
        
        # Extrai características
        embedding_result, spoofing_info = extract_features(aligned_face, check_spoofing=check_spoofing)
        
        if embedding_result is None:
            return self._create_failed_result("Feature extraction failed", timestamps, latencies)
        
        # Timestamp de inferência
        timestamps['inference_done'] = datetime.now()
        latencies['inference'] = int((timestamps['inference_done'] - timestamps['preprocessing_done']).total_seconds() * 1000)
        
        # Verifica spoofing se habilitado
        liveness_score = None
        liveness_decision = None
        attack_type = 'none'
        
        if check_spoofing and spoofing_info:
            liveness_score = spoofing_info.get('confidence', 0.0)
            liveness_decision = not spoofing_info.get('spoofing_detected', False)
            if spoofing_info.get('spoofing_detected', False):
                attack_type = spoofing_info.get('attack_type', 'unknown')
        
        # Compara com banco de dados
        match_result = match_face(embedding_result, database_cache, threshold=threshold)
        
        # Timestamp de comparação
        timestamps['comparison_done'] = datetime.now()
        latencies['search'] = int((timestamps['comparison_done'] - timestamps['inference_done']).total_seconds() * 1000)
        
        # Determina decisão
        decision_accept = match_result is not None
        top1_identity = match_result if match_result else "Unknown"
        
        # Calcula scores
        similarity_score = None
        distance_score = None
        top1_score = None
        
        if match_result:
            # Aqui você pode implementar cálculo de score baseado na distância
            # Por enquanto, usamos um valor padrão
            similarity_score = 0.8  # Placeholder
            distance_score = 0.2    # Placeholder
            top1_score = 0.8        # Placeholder
        
        # Timestamp de decisão final
        timestamps['final_decision'] = datetime.now()
        latencies['ui'] = int((timestamps['final_decision'] - timestamps['comparison_done']).total_seconds() * 1000)
        
        # Calcula latência total
        total_latency = int((timestamps['final_decision'] - timestamps['capture']).total_seconds() * 1000)
        
        # Mecânica de tolerância
        decision_in_tolerance = True
        time_to_recognition_after_tolerance = None
        
        if tolerance_seconds > 0 and not decision_accept:
            # Implementar lógica de tolerância aqui
            # Por simplicidade, assumimos que a decisão foi tomada na tolerância
            pass
        
        return {
            'success': True,
            'similarity_score': similarity_score,
            'distance_score': distance_score,
            'decision_accept': decision_accept,
            'top1_identity': top1_identity,
            'top1_score': top1_score,
            'liveness_score': liveness_score,
            'liveness_decision': liveness_decision,
            'attack_type': attack_type,
            'timestamps': timestamps,
            'latencies': latencies,
            'total_latency_ms': total_latency,
            'decision_in_tolerance': decision_in_tolerance,
            'time_to_recognition_after_tolerance_ms': time_to_recognition_after_tolerance,
            'face_detected': True,
            'face_count': len(faces)
        }
    
    def _apply_zoom(self, image: np.ndarray, zoom_factor: float) -> np.ndarray:
        """Aplica zoom na imagem"""
        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        crop_w = int(w / zoom_factor)
        crop_h = int(h / zoom_factor)
        
        x_start = max(0, center_x - crop_w // 2)
        y_start = max(0, center_y - crop_h // 2)
        x_end = min(w, x_start + crop_w)
        y_end = min(h, y_start + crop_h)
        
        cropped = image[y_start:y_end, x_start:x_end]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    
    def _create_failed_result(self, error_message: str, timestamps: Dict, latencies: Dict) -> Dict[str, Any]:
        """Cria resultado de falha"""
        return {
            'success': False,
            'error_message': error_message,
            'similarity_score': None,
            'distance_score': None,
            'decision_accept': False,
            'top1_identity': "Unknown",
            'top1_score': None,
            'liveness_score': None,
            'liveness_decision': None,
            'attack_type': 'none',
            'timestamps': timestamps,
            'latencies': latencies,
            'total_latency_ms': sum(latencies.values()) if latencies else 0,
            'decision_in_tolerance': False,
            'time_to_recognition_after_tolerance_ms': None,
            'face_detected': False,
            'face_count': 0
        }
    
    def capture_from_camera(self, camera_manager) -> Optional[np.ndarray]:
        """Captura frame da câmera"""
        try:
            frame = camera_manager.read_frame()
            if frame is not None:
                return frame
        except Exception as e:
            logger.error(f"Erro ao capturar frame da câmera: {e}")
        return None
    
    def process_uploaded_file(self, file_path: str) -> Optional[np.ndarray]:
        """Processa arquivo enviado"""
        try:
            image = cv2.imread(file_path)
            if image is not None:
                return image
        except Exception as e:
            logger.error(f"Erro ao processar arquivo: {e}")
        return None
    
    def get_image_info(self, image: np.ndarray) -> Dict[str, Any]:
        """Obtém informações da imagem"""
        height, width = image.shape[:2]
        return {
            'width': width,
            'height': height,
            'channels': image.shape[2] if len(image.shape) > 2 else 1,
            'size_bytes': image.nbytes
        }
