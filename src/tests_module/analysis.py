"""
Módulo de análise de métricas para testes de reconhecimento facial
"""

import csv
import io
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import logging

from .database import get_database

logger = logging.getLogger(__name__)

class AnalysisEngine:
    """Classe para análise de métricas de reconhecimento facial"""
    
    def __init__(self):
        """Inicializa o motor de análise"""
        self.db = get_database()
    
    def calculate_session_metrics(self, session_id: str) -> Dict[str, Any]:
        """Calcula métricas para uma sessão de teste"""
        try:
            # Obtém tentativas da sessão
            attempts = self.db.get_test_attempts(session_id=session_id, limit=10000)
            
            if not attempts:
                return {"error": "Nenhuma tentativa encontrada para esta sessão"}
            
            # Calcula métricas básicas
            total_attempts = len(attempts)
            successful_attempts = len([a for a in attempts if a.get('decision_accept')])
            failed_attempts = total_attempts - successful_attempts
            
            # Calcula métricas de reconhecimento
            recognition_metrics = self._calculate_recognition_metrics(attempts)
            
            # Calcula métricas de liveness
            liveness_metrics = self._calculate_liveness_metrics(attempts)
            
            # Calcula métricas de latência
            latency_metrics = self._calculate_latency_metrics(attempts)
            
            # Calcula métricas por cenário
            scenario_metrics = self._calculate_scenario_metrics(attempts)
            
            return {
                'session_id': session_id,
                'total_attempts': total_attempts,
                'successful_attempts': successful_attempts,
                'failed_attempts': failed_attempts,
                'success_rate': successful_attempts / total_attempts if total_attempts > 0 else 0,
                'recognition_metrics': recognition_metrics,
                'liveness_metrics': liveness_metrics,
                'latency_metrics': latency_metrics,
                'scenario_metrics': scenario_metrics,
                'generated_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Erro ao calcular métricas da sessão {session_id}: {e}")
            return {"error": str(e)}
    
    def _calculate_recognition_metrics(self, attempts: List[Dict]) -> Dict[str, Any]:
        """Calcula métricas de reconhecimento"""
        # Filtra tentativas com validação humana
        validated_attempts = [a for a in attempts if a.get('human_validated')]
        
        if not validated_attempts:
            return {"error": "Nenhuma tentativa validada encontrada"}
        
        # Calcula TP, FP, TN, FN
        tp = 0  # Verdadeiro positivo: genuíno aceito
        fp = 0  # Falso positivo: impostor aceito
        tn = 0  # Verdadeiro negativo: impostor rejeitado
        fn = 0  # Falso negativo: genuíno rejeitado
        
        for attempt in validated_attempts:
            is_genuine = attempt.get('is_genuine')
            decision_accept = attempt.get('decision_accept')
            human_correct = attempt.get('human_correct')
            
            if human_correct is None:
                continue
            
            if is_genuine and decision_accept and human_correct:
                tp += 1
            elif not is_genuine and decision_accept and not human_correct:
                fp += 1
            elif not is_genuine and not decision_accept and human_correct:
                tn += 1
            elif is_genuine and not decision_accept and not human_correct:
                fn += 1
        
        # Calcula métricas
        total = tp + fp + tn + fn
        if total == 0:
            return {"error": "Nenhuma tentativa válida para cálculo"}
        
        accuracy = (tp + tn) / total
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # FMR e FNMR
        fmr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Match Rate
        fnmr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Non-Match Rate
        
        return {
            'true_positives': tp,
            'false_positives': fp,
            'true_negatives': tn,
            'false_negatives': fn,
            'total_validated': total,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'fmr': fmr,
            'fnmr': fnmr
        }
    
    def _calculate_liveness_metrics(self, attempts: List[Dict]) -> Dict[str, Any]:
        """Calcula métricas de liveness"""
        # Filtra tentativas com liveness
        liveness_attempts = [a for a in attempts if a.get('liveness_score') is not None]
        
        if not liveness_attempts:
            return {"error": "Nenhuma tentativa com liveness encontrada"}
        
        # Calcula APCER, BPCER e ACER
        # APCER: Attack Presentation Classification Error Rate
        # BPCER: Bona Fide Presentation Classification Error Rate
        # ACER: Average Classification Error Rate
        
        attack_attempts = [a for a in liveness_attempts if a.get('attack_type') != 'none']
        bona_fide_attempts = [a for a in liveness_attempts if a.get('attack_type') == 'none']
        
        apcer = 0
        if attack_attempts:
            # APCER = (ataques classificados como legítimos) / total de ataques
            false_accepts = len([a for a in attack_attempts if a.get('liveness_decision')])
            apcer = false_accepts / len(attack_attempts)
        
        bpcer = 0
        if bona_fide_attempts:
            # BPCER = (legítimos classificados como ataques) / total de legítimos
            false_rejects = len([a for a in bona_fide_attempts if not a.get('liveness_decision')])
            bpcer = false_rejects / len(bona_fide_attempts)
        
        acer = (apcer + bpcer) / 2
        
        return {
            'total_liveness_attempts': len(liveness_attempts),
            'attack_attempts': len(attack_attempts),
            'bona_fide_attempts': len(bona_fide_attempts),
            'apcer': apcer,
            'bpcer': bpcer,
            'acer': acer
        }
    
    def _calculate_latency_metrics(self, attempts: List[Dict]) -> Dict[str, Any]:
        """Calcula métricas de latência"""
        # Filtra tentativas com latência
        latency_attempts = [a for a in attempts if a.get('total_latency_ms') is not None]
        
        if not latency_attempts:
            return {"error": "Nenhuma tentativa com latência encontrada"}
        
        latencies = [a['total_latency_ms'] for a in latency_attempts]
        latencies.sort()
        
        # Calcula estatísticas
        mean_latency = sum(latencies) / len(latencies)
        median_latency = latencies[len(latencies) // 2]
        p95_latency = latencies[int(len(latencies) * 0.95)]
        min_latency = min(latencies)
        max_latency = max(latencies)
        
        # Latência por etapa
        stage_latencies = {}
        stages = ['capture', 'preprocessing', 'inference', 'search', 'ui']
        
        for stage in stages:
            stage_data = [a.get(f'{stage}_latency_ms') for a in latency_attempts 
                         if a.get(f'{stage}_latency_ms') is not None]
            if stage_data:
                stage_latencies[stage] = {
                    'mean': sum(stage_data) / len(stage_data),
                    'median': sorted(stage_data)[len(stage_data) // 2],
                    'p95': sorted(stage_data)[int(len(stage_data) * 0.95)]
                }
        
        return {
            'total_attempts': len(latency_attempts),
            'mean_latency_ms': mean_latency,
            'median_latency_ms': median_latency,
            'p95_latency_ms': p95_latency,
            'min_latency_ms': min_latency,
            'max_latency_ms': max_latency,
            'stage_latencies': stage_latencies
        }
    
    def _calculate_scenario_metrics(self, attempts: List[Dict]) -> Dict[str, Any]:
        """Calcula métricas por cenário"""
        scenarios = {}
        
        for attempt in attempts:
            # Cria chave do cenário
            scenario_key = f"{attempt.get('camera_model', 'unknown')}_{attempt.get('pose_type', 'unknown')}_{attempt.get('background_type', 'unknown')}"
            
            if scenario_key not in scenarios:
                scenarios[scenario_key] = {
                    'camera_model': attempt.get('camera_model'),
                    'pose_type': attempt.get('pose_type'),
                    'background_type': attempt.get('background_type'),
                    'total_attempts': 0,
                    'successful_attempts': 0,
                    'failed_attempts': 0
                }
            
            scenarios[scenario_key]['total_attempts'] += 1
            if attempt.get('decision_accept'):
                scenarios[scenario_key]['successful_attempts'] += 1
            else:
                scenarios[scenario_key]['failed_attempts'] += 1
        
        # Calcula taxa de sucesso para cada cenário
        for scenario in scenarios.values():
            if scenario['total_attempts'] > 0:
                scenario['success_rate'] = scenario['successful_attempts'] / scenario['total_attempts']
            else:
                scenario['success_rate'] = 0
        
        return scenarios
    
    def export_session_csv(self, session_id: str) -> str:
        """Exporta dados de uma sessão para CSV"""
        try:
            # Obtém tentativas da sessão
            attempts = self.db.get_test_attempts(session_id=session_id, limit=10000)
            
            if not attempts:
                return "Nenhuma tentativa encontrada para esta sessão"
            
            # Cria buffer CSV
            output = io.StringIO()
            writer = csv.writer(output)
            
            # Cabeçalho
            headers = [
                'attempt_id', 'session_id', 'image_path', 'claimed_identity', 'true_identity',
                'is_genuine', 'camera_model', 'network_type', 'resolution_width', 'resolution_height',
                'fps', 'codec', 'distance_meters', 'camera_height_cm', 'illuminance_lux',
                'pose_type', 'background_type', 'occlusion_type', 'headwear_type', 'plurality',
                'threshold', 'zoom', 'tolerance_seconds', 'similarity_score', 'distance_score',
                'decision_accept', 'top1_identity', 'top1_score', 'liveness_score', 'liveness_decision',
                'attack_type', 'capture_timestamp', 'frame_ready_timestamp', 'preprocessing_done_timestamp',
                'inference_done_timestamp', 'comparison_done_timestamp', 'final_decision_timestamp',
                'total_latency_ms', 'capture_latency_ms', 'transfer_latency_ms', 'decode_latency_ms',
                'preprocessing_latency_ms', 'inference_latency_ms', 'search_latency_ms', 'ui_latency_ms',
                'decision_in_tolerance', 'time_to_recognition_after_tolerance_ms',
                'human_validated', 'human_correct', 'human_observations', 'created_at'
            ]
            
            writer.writerow(headers)
            
            # Dados
            for attempt in attempts:
                row = [
                    attempt.get('id'),
                    attempt.get('session_id'),
                    attempt.get('relative_path'),
                    attempt.get('claimed_identity'),
                    attempt.get('true_identity'),
                    attempt.get('is_genuine'),
                    attempt.get('camera_model'),
                    attempt.get('network_type'),
                    attempt.get('resolution_width'),
                    attempt.get('resolution_height'),
                    attempt.get('fps'),
                    attempt.get('codec'),
                    attempt.get('distance_meters'),
                    attempt.get('camera_height_cm'),
                    attempt.get('illuminance_lux'),
                    attempt.get('pose_type'),
                    attempt.get('background_type'),
                    attempt.get('occlusion_type'),
                    attempt.get('headwear_type'),
                    attempt.get('plurality'),
                    attempt.get('threshold'),
                    attempt.get('zoom'),
                    attempt.get('tolerance_seconds'),
                    attempt.get('similarity_score'),
                    attempt.get('distance_score'),
                    attempt.get('decision_accept'),
                    attempt.get('top1_identity'),
                    attempt.get('top1_score'),
                    attempt.get('liveness_score'),
                    attempt.get('liveness_decision'),
                    attempt.get('attack_type'),
                    attempt.get('capture_timestamp'),
                    attempt.get('frame_ready_timestamp'),
                    attempt.get('preprocessing_done_timestamp'),
                    attempt.get('inference_done_timestamp'),
                    attempt.get('comparison_done_timestamp'),
                    attempt.get('final_decision_timestamp'),
                    attempt.get('total_latency_ms'),
                    attempt.get('capture_latency_ms'),
                    attempt.get('transfer_latency_ms'),
                    attempt.get('decode_latency_ms'),
                    attempt.get('preprocessing_latency_ms'),
                    attempt.get('inference_latency_ms'),
                    attempt.get('search_latency_ms'),
                    attempt.get('ui_latency_ms'),
                    attempt.get('decision_in_tolerance'),
                    attempt.get('time_to_recognition_after_tolerance_ms'),
                    attempt.get('human_validated'),
                    attempt.get('human_correct'),
                    attempt.get('human_observations'),
                    attempt.get('created_at')
                ]
                writer.writerow(row)
            
            return output.getvalue()
            
        except Exception as e:
            logger.error(f"Erro ao exportar CSV da sessão {session_id}: {e}")
            return f"Erro ao exportar dados: {str(e)}"
    
    def calculate_threshold_analysis(self, session_id: str, threshold_range: Tuple[float, float] = (0.1, 0.9),
                                   step: float = 0.05) -> Dict[str, Any]:
        """Calcula análise de threshold para gerar curvas ROC/DET"""
        try:
            # Obtém tentativas da sessão
            attempts = self.db.get_test_attempts(session_id=session_id, limit=10000)
            
            if not attempts:
                return {"error": "Nenhuma tentativa encontrada para esta sessão"}
            
            # Filtra tentativas com validação humana
            validated_attempts = [a for a in attempts if a.get('human_validated') and a.get('human_correct') is not None]
            
            if not validated_attempts:
                return {"error": "Nenhuma tentativa validada encontrada"}
            
            # Gera pontos da curva ROC
            roc_points = []
            det_points = []
            
            threshold = threshold_range[0]
            while threshold <= threshold_range[1]:
                # Calcula métricas para este threshold
                tp = 0
                fp = 0
                tn = 0
                fn = 0
                
                for attempt in validated_attempts:
                    is_genuine = attempt.get('is_genuine')
                    similarity_score = attempt.get('similarity_score', 0)
                    decision = similarity_score >= threshold
                    
                    if is_genuine and decision:
                        tp += 1
                    elif not is_genuine and decision:
                        fp += 1
                    elif not is_genuine and not decision:
                        tn += 1
                    elif is_genuine and not decision:
                        fn += 1
                
                # Calcula FMR e FNMR
                fmr = fp / (fp + tn) if (fp + tn) > 0 else 0
                fnmr = fn / (fn + tp) if (fn + tp) > 0 else 0
                
                # Calcula TPR e FPR
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                
                roc_points.append({
                    'threshold': threshold,
                    'fpr': fpr,
                    'tpr': tpr
                })
                
                det_points.append({
                    'threshold': threshold,
                    'fmr': fmr,
                    'fnmr': fnmr
                })
                
                threshold += step
            
            return {
                'session_id': session_id,
                'roc_points': roc_points,
                'det_points': det_points,
                'total_validated_attempts': len(validated_attempts),
                'generated_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Erro ao calcular análise de threshold da sessão {session_id}: {e}")
            return {"error": str(e)}
