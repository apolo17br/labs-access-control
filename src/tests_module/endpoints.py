"""
Endpoints Flask para módulo de instrumentação e testes
"""

import os
import json
import uuid
import time
from datetime import datetime
from flask import request, jsonify, render_template, redirect, url_for, flash
from werkzeug.utils import secure_filename
import cv2
import numpy as np

from .database import get_database
from .image_processor import ImageProcessor
from .analysis import AnalysisEngine

# Importa funções do sistema principal
from detection.face_matching import detect_faces, align_face, extract_features, match_face

class TestEndpoints:
    """Classe para gerenciar endpoints de teste"""
    
    def __init__(self, app, camera_manager, database_cache):
        """Inicializa endpoints de teste"""
        self.app = app
        self.camera_manager = camera_manager
        self.database_cache = database_cache
        self.image_processor = ImageProcessor()
        self.analysis_engine = AnalysisEngine()
        self.db = get_database()
        
        # Configurações
        self.allowed_extensions = {'png', 'jpg', 'jpeg', 'gif'}
        self.max_file_size = 10 * 1024 * 1024  # 10MB
        
        self.register_routes()
    
    def register_routes(self):
        """Registra todas as rotas de teste"""
        
        # Rotas de administração
        @self.app.route('/tests')
        def tests_dashboard():
            """Dashboard principal de testes"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                sessions = self.db.get_test_sessions(limit=10)
                return render_template('tests/dashboard.html', sessions=sessions)
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/tests/sessions')
        def tests_sessions():
            """Lista sessões de teste"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                page = int(request.args.get('page', 1))
                limit = int(request.args.get('limit', 20))
                offset = (page - 1) * limit
                
                sessions = self.db.get_test_sessions(limit=limit, offset=offset)
                return render_template('tests/sessions.html', sessions=sessions, page=page)
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/tests/sessions/new', methods=['GET', 'POST'])
        def tests_new_session():
            """Cria nova sessão de teste"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            if request.method == 'POST':
                try:
                    data = request.get_json() if request.is_json else request.form
                    
                    session_id = self.db.create_test_session(
                        title=data.get('title', 'Nova Sessão'),
                        description=data.get('description', ''),
                        operator_name=data.get('operator_name', ''),
                        camera_model=data.get('camera_model'),
                        network_type=data.get('network_type', 'USB'),
                        resolution_width=int(data.get('resolution_width', 0)) or None,
                        resolution_height=int(data.get('resolution_height', 0)) or None,
                        fps=int(data.get('fps', 0)) or None,
                        codec=data.get('codec'),
                        distance_meters=float(data.get('distance_meters', 0)) or None,
                        camera_height_cm=int(data.get('camera_height_cm', 0)) or None,
                        illuminance_lux=int(data.get('illuminance_lux', 0)) or None,
                        pose_type=data.get('pose_type', 'frontal'),
                        background_type=data.get('background_type', 'uniforme'),
                        occlusion_type=data.get('occlusion_type', 'nenhuma'),
                        headwear_type=data.get('headwear_type', 'nenhum'),
                        plurality=data.get('plurality', 'individual'),
                        default_threshold=float(data.get('default_threshold', 0.6)),
                        default_zoom=float(data.get('default_zoom', 1.0)),
                        default_tolerance_seconds=int(data.get('default_tolerance_seconds', 0)),
                        notes=data.get('notes')
                    )
                    
                    if session_id:
                        if request.is_json:
                            return jsonify({"success": True, "session_id": session_id})
                        else:
                            flash("Sessão criada com sucesso!", "success")
                            return redirect(url_for('tests_session_detail', session_id=session_id))
                    else:
                        if request.is_json:
                            return jsonify({"error": "Falha ao criar sessão"}), 500
                        else:
                            flash("Erro ao criar sessão", "error")
                            return redirect(url_for('tests_new_session'))
                            
                except Exception as e:
                    if request.is_json:
                        return jsonify({"error": str(e)}), 500
                    else:
                        flash(f"Erro: {str(e)}", "error")
                        return redirect(url_for('tests_new_session'))
            
            return render_template('tests/new_session.html')
        
        @self.app.route('/tests/sessions/<session_id>')
        def tests_session_detail(session_id):
            """Detalhes de uma sessão de teste"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                attempts = self.db.get_test_attempts(session_id=session_id, limit=100)
                return render_template('tests/session_detail.html', 
                                     session_id=session_id, attempts=attempts)
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/tests/sessions/<session_id>/end', methods=['POST'])
        def tests_end_session(session_id):
            """Finaliza uma sessão de teste"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                success = self.db.end_test_session(session_id)
                if success:
                    return jsonify({"success": True, "message": "Sessão finalizada com sucesso"})
                else:
                    return jsonify({"success": False, "message": "Erro ao finalizar sessão"}), 500
            except Exception as e:
                return jsonify({"success": False, "message": str(e)}), 500
        
        # Rotas de captura e teste
        @self.app.route('/tests/capture/<session_id>', methods=['POST'])
        def tests_capture(session_id):
            """Captura frame da câmera para teste"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                data = request.get_json() or {}
                
                # Captura frame da câmera
                frame = self.image_processor.capture_from_camera(self.camera_manager)
                if frame is None:
                    return jsonify({"error": "Falha ao capturar frame da câmera"}), 500
                
                # Processa reconhecimento
                result = self._process_recognition_attempt(
                    frame, session_id, data.get('claimed_identity'),
                    data.get('true_identity'), data.get('is_genuine'),
                    data.get('threshold'), data.get('zoom'), data.get('tolerance_seconds'),
                    data.get('check_spoofing', False), **data
                )
                
                return jsonify(result)
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/tests/upload/<session_id>', methods=['POST'])
        def tests_upload(session_id):
            """Upload de arquivo para teste"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                if 'file' not in request.files:
                    return jsonify({"error": "Nenhum arquivo enviado"}), 400
                
                file = request.files['file']
                if file.filename == '':
                    return jsonify({"error": "Nenhum arquivo selecionado"}), 400
                
                if not self._allowed_file(file.filename):
                    return jsonify({"error": "Tipo de arquivo não permitido"}), 400
                
                # Salva arquivo temporariamente
                filename = secure_filename(file.filename)
                temp_path = os.path.join('/tmp', f"{uuid.uuid4()}_{filename}")
                file.save(temp_path)
                
                try:
                    # Processa arquivo
                    image = self.image_processor.process_uploaded_file(temp_path)
                    if image is None:
                        return jsonify({"error": "Falha ao processar arquivo"}), 400
                    
                    # Obtém dados do formulário
                    form_data = request.form.to_dict()
                    
                    # Processa reconhecimento
                    result = self._process_recognition_attempt(
                        image, session_id, form_data.get('claimed_identity'),
                        form_data.get('true_identity'), form_data.get('is_genuine'),
                        form_data.get('threshold'), form_data.get('zoom'), 
                        form_data.get('tolerance_seconds'),
                        form_data.get('check_spoofing', False), **form_data
                    )
                    
                    return jsonify(result)
                    
                finally:
                    # Remove arquivo temporário
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                        
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        # Rotas de análise
        @self.app.route('/tests/analysis/<session_id>')
        def tests_analysis(session_id):
            """Análise de uma sessão de teste"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                metrics = self.analysis_engine.calculate_session_metrics(session_id)
                return render_template('tests/analysis.html', 
                                     session_id=session_id, metrics=metrics)
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/tests/export/<session_id>')
        def tests_export(session_id):
            """Exporta dados de uma sessão"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                format_type = request.args.get('format', 'csv')
                if format_type == 'csv':
                    csv_data = self.analysis_engine.export_session_csv(session_id)
                    return csv_data, 200, {
                        'Content-Type': 'text/csv',
                        'Content-Disposition': f'attachment; filename=session_{session_id}.csv'
                    }
                else:
                    return jsonify({"error": "Formato não suportado"}), 400
                    
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        # Rotas de configuração
        @self.app.route('/tests/config', methods=['GET', 'POST'])
        def tests_config():
            """Configurações do módulo de testes"""
            if request.method == 'POST':
                try:
                    data = request.get_json() or request.form
                    for key, value in data.items():
                        self.db.update_module_config(key, str(value))
                    
                    if request.is_json:
                        return jsonify({"success": True})
                    else:
                        flash("Configurações atualizadas!", "success")
                        return redirect(url_for('tests_config'))
                        
                except Exception as e:
                    if request.is_json:
                        return jsonify({"error": str(e)}), 500
                    else:
                        flash(f"Erro: {str(e)}", "error")
                        return redirect(url_for('tests_config'))
            
            try:
                config = self.db.get_module_config()
                return render_template('tests/config.html', config=config)
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        # Rotas de auditoria
        @self.app.route('/tests/audit')
        def tests_audit():
            """Interface de auditoria"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                page = int(request.args.get('page', 1))
                limit = int(request.args.get('limit', 50))
                offset = (page - 1) * limit
                
                attempts = self.db.get_test_attempts(limit=limit, offset=offset)
                return render_template('tests/audit.html', attempts=attempts, page=page)
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/tests/audit/<attempt_id>/validate', methods=['POST'])
        def tests_validate_attempt(attempt_id):
            """Valida tentativa manualmente"""
            if not self._is_module_enabled():
                return jsonify({"error": "Módulo de testes desabilitado"}), 403
            
            try:
                data = request.get_json()
                human_correct = data.get('human_correct')
                observations = data.get('observations', '')
                
                success = self.db.update_attempt_validation(
                    attempt_id, human_correct, observations
                )
                
                if success:
                    return jsonify({"success": True})
                else:
                    return jsonify({"error": "Falha ao atualizar validação"}), 500
                    
            except Exception as e:
                return jsonify({"error": str(e)}), 500
    
    def _process_recognition_attempt(self, image, session_id, claimed_identity=None,
                                   true_identity=None, is_genuine=None, threshold=None,
                                   zoom=None, tolerance_seconds=None, check_spoofing=False,
                                   **extra_params):
        """Processa uma tentativa de reconhecimento"""
        try:
            # Salva imagem localmente
            relative_path, absolute_path = self.image_processor.save_image_locally(image)
            
            # Obtém informações da imagem
            image_info = self.image_processor.get_image_info(image)
            
            # Salva imagem no banco
            image_id = self.db.save_test_image(
                relative_path, image_info['width'], image_info['height'], image_info['size_bytes']
            )
            
            if not image_id:
                raise Exception("Falha ao salvar imagem no banco de dados")
            
            # Processa reconhecimento
            result = self.image_processor.process_recognition_attempt(
                image, self.database_cache, claimed_identity, threshold, zoom, tolerance_seconds, check_spoofing
            )
            
            # Prepara dados da tentativa
            attempt_data = {
                'camera_model': extra_params.get('camera_model'),
                'network_type': extra_params.get('network_type'),
                'resolution_width': image_info['width'],
                'resolution_height': image_info['height'],
                'fps': extra_params.get('fps'),
                'codec': extra_params.get('codec'),
                'distance_meters': extra_params.get('distance_meters'),
                'camera_height_cm': extra_params.get('camera_height_cm'),
                'illuminance_lux': extra_params.get('illuminance_lux'),
                'pose_type': extra_params.get('pose_type'),
                'background_type': extra_params.get('background_type'),
                'occlusion_type': extra_params.get('occlusion_type'),
                'headwear_type': extra_params.get('headwear_type'),
                'plurality': extra_params.get('plurality'),
                'threshold': threshold,
                'zoom': zoom,
                'tolerance_seconds': tolerance_seconds,
                'similarity_score': result.get('similarity_score'),
                'distance_score': result.get('distance_score'),
                'decision_accept': result.get('decision_accept'),
                'top1_identity': result.get('top1_identity'),
                'top1_score': result.get('top1_score'),
                'liveness_score': result.get('liveness_score'),
                'liveness_decision': result.get('liveness_decision'),
                'attack_type': result.get('attack_type'),
                'capture_timestamp': result.get('timestamps', {}).get('capture'),
                'frame_ready_timestamp': result.get('timestamps', {}).get('frame_ready'),
                'preprocessing_done_timestamp': result.get('timestamps', {}).get('preprocessing_done'),
                'inference_done_timestamp': result.get('timestamps', {}).get('inference_done'),
                'comparison_done_timestamp': result.get('timestamps', {}).get('comparison_done'),
                'final_decision_timestamp': result.get('timestamps', {}).get('final_decision'),
                'total_latency_ms': result.get('total_latency_ms'),
                'capture_latency_ms': result.get('latencies', {}).get('capture'),
                'transfer_latency_ms': result.get('latencies', {}).get('transfer'),
                'decode_latency_ms': result.get('latencies', {}).get('decode'),
                'preprocessing_latency_ms': result.get('latencies', {}).get('preprocessing'),
                'inference_latency_ms': result.get('latencies', {}).get('inference'),
                'search_latency_ms': result.get('latencies', {}).get('search'),
                'ui_latency_ms': result.get('latencies', {}).get('ui'),
                'decision_in_tolerance': result.get('decision_in_tolerance'),
                'time_to_recognition_after_tolerance_ms': result.get('time_to_recognition_after_tolerance_ms')
            }
            
            # Salva tentativa no banco
            attempt_id = self.db.save_test_attempt(
                session_id, image_id, claimed_identity, true_identity, is_genuine, **attempt_data
            )
            
            if not attempt_id:
                raise Exception("Falha ao salvar tentativa no banco de dados")
            
            # Retorna resultado
            return {
                'success': True,
                'attempt_id': attempt_id,
                'image_id': image_id,
                'image_path': relative_path,
                'recognition_result': result,
                'message': 'Tentativa processada com sucesso'
            }
            
        except Exception as e:
            # Em caso de erro, tenta limpar arquivo se foi criado
            if 'absolute_path' in locals() and os.path.exists(absolute_path):
                try:
                    os.remove(absolute_path)
                except:
                    pass
            
            return {
                'success': False,
                'error': str(e),
                'message': 'Falha ao processar tentativa'
            }
    
    def _is_module_enabled(self):
        """Verifica se o módulo está habilitado"""
        try:
            config = self.db.get_module_config('module_enabled')
            return config.get('module_enabled', 'true').lower() == 'true'
        except:
            return True  # Por padrão, assume habilitado
    
    def _allowed_file(self, filename):
        """Verifica se o arquivo é permitido"""
        return '.' in filename and \
               filename.rsplit('.', 1)[1].lower() in self.allowed_extensions

def register_test_endpoints(app, camera_manager, database_cache):
    """Função para registrar endpoints de teste no app principal"""
    return TestEndpoints(app, camera_manager, database_cache)
