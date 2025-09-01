from flask import Flask, render_template, make_response
from flask import request, redirect, url_for, Response, flash, jsonify
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename
import os
import cv2
# from datetime import datetime # Moved potentially, check if needed here later
import firebase_admin
from firebase_admin import credentials
from firebase_admin import db
from firebase_admin import storage
from detection.face_matching import detect_faces, align_face
from detection.face_matching import extract_features, match_face
# from utils.configuration import load_yaml # Moved to settings.py
from firebase_admin import firestore
from io import BytesIO
from mimetypes import guess_type
import json
import re
import traceback
from urllib.parse import unquote, quote
import datetime  # Keep this if used directly in app.py routes/logic
import requests
from camera_manager import CameraManager
import numpy as np
import time
import threading
import time
import cv2

# Import configurations from the new settings module
from src.config import settings

from src.login.teacher_login import teacher_bp

# Variável global para controle do zoom no stream de vídeo
# zoom_active = False # REMOVIDO - O zoom está ativo se zoom_factor > 1.0
global_zoom_factor = 1.0 # Renomeado para evitar conflito com o argumento da função e inicializado como 1.0 (sem zoom)

# Variáveis globais para controle do zoom e thresholds
global_threshold_zoom = 0.7  # Threshold quando zoom está ativo
global_threshold_normal = 0.6  # Threshold quando sem zoom
# NOVO: Flag global para ativar/desativar pré-processamento com zoom
global_preprocess_with_zoom = True  # True = aplica pré-processamento, False = não aplica

# Variáveis para controle de tracking otimizado
tracking_cache = {}  # Cache para tracking de faces reconhecidas
TRACKING_TIMEOUT = 2.0  # Tempo em segundos para manter o tracking
EMBEDDING_INTERVAL = 0.5  # Intervalo mínimo entre extrações de embedding
last_embedding_time = {}  # Último momento de extração de embedding por face

# Inicializa o gerenciador de câmeras
camera_manager = CameraManager()

# Carrega as configurações do Firebase -- REMOVED, now in settings
# current_dir = os.path.dirname(os.path.abspath(__file__))
# config_file_path = os.path.join(current_dir, "configs", "database.yaml")
# config = load_yaml(config_file_path)

# TEACHER_PASSWORD_HASH = config["teacher"]["password_hash"] -- REMOVED, now in settings

# Initialize Firebase
try:
    # Use SERVICE_ACCOUNT_KEY_PATH from settings
    if settings.SERVICE_ACCOUNT_KEY_PATH:
        cred = credentials.Certificate(settings.SERVICE_ACCOUNT_KEY_PATH)
        firebase_admin.initialize_app(
            cred,
            {
                # Use DATABASE_URL and STORAGE_BUCKET from settings
                "databaseURL": settings.DATABASE_URL,
                "storageBucket": settings.STORAGE_BUCKET,
            },
        )
        # Usando apenas o Realtime Database
        db_ref = db.reference() # Assign to a different name initially
        bucket_ref = storage.bucket() # Assign to a different name initially

        # Adiciona logs para debug da estrutura do banco de dados
        print(f"Tipo do objeto db_ref: {type(db_ref)}")
        # print(f"Métodos disponíveis em db_ref: {dir(db_ref)}")
        print("Firebase inicializado com sucesso!")
    else:
        print("ERRO CRÍTICO: Caminho da chave de serviço Firebase não configurado ou inválido. Firebase não inicializado.")
        db_ref = None
        bucket_ref = None

except Exception as e:
    print(f"Erro CRÍTICO ao inicializar Firebase: {e}")
    traceback.print_exc() # Print traceback for critical errors
    db_ref = None
    bucket_ref = None

# Assign to global names (will be moved later)
db = db_ref
bucket = bucket_ref

# Inicializa o Flask
# Use PROJECT_ROOT from settings to define template folder relative to project root
app = Flask(__name__,
           template_folder=os.path.join(settings.PROJECT_ROOT, "src", "template"),
           static_folder=os.path.join(settings.PROJECT_ROOT, settings.STATIC_FOLDER_REL))

# Use SECRET_KEY from settings
app.secret_key = settings.SECRET_KEY

# Configure UPLOAD_FOLDER using the absolute path from settings
app.config["UPLOAD_FOLDER"] = settings.UPLOAD_FOLDER_ABS

print(f"Diretório de templates: {app.template_folder}")
print(f"Caminho absoluto do diretório de templates: {os.path.abspath(app.template_folder)}")
# print(f"Arquivos no diretório de templates: {os.listdir(app.template_folder)}") # Might fail if template folder is created later

# Registrar os Blueprints
app.register_blueprint(teacher_bp)

# Specify the directory to save uploaded images -- REMOVED, now in settings
# UPLOAD_FOLDER = os.path.join("static", "images")
# app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Outros diretórios importantes -- REMOVED, now in settings
# RECOGNIZED_FOLDER = os.path.join("static", "recognized")

# Garante que as pastas necessárias existam -- REMOVED, now done in settings
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# os.makedirs(RECOGNIZED_FOLDER, exist_ok=True)
# print(f"Diretórios inicializados: {UPLOAD_FOLDER}, {RECOGNIZED_FOLDER}")

# Variáveis globais para controle dos eventos de reconhecimento
recognized_events = []  # Lista que armazenará os eventos a serem enviados para o front-end

# Dicionários para controle da detecção contínua
user_detection_times = {}
user_modal_triggered = {}
face_cache = {}
cache_threshold = 1.0  # segundos
attendance_registered = set()  # Alunos que tiveram presença registrada

# Carrega o banco de dados uma vez e cria um cache simples
database_cache = {}

# --- IMPORTANT: reload_database_cache and other functions below still use global `db` ---
# --- This needs to be addressed when moving `db` initialization to src/database ---

def reload_database_cache():
    """Recarrega o cache de embeddings do banco de dados para reconhecimento facial"""
    global database_cache
    print("Recarregando cache de embeddings faciais...")
    database_cache = {}
    # Make sure `db` is initialized before calling this
    if db is None:
        print("ERRO: Instância do DB não inicializada, não é possível recarregar cache.")
        return {}

    students_data = db.child("Students").get()

    if students_data:
        if isinstance(students_data, list):
            for studentInfo in students_data:
                if isinstance(studentInfo, dict) and "name" in studentInfo and "embeddings" in studentInfo:
                    database_cache[studentInfo["name"]] = studentInfo["embeddings"]
                    # print(f"Embedding carregado para: {studentInfo['name']}")
        elif isinstance(students_data, dict):
            for student_id, studentInfo in students_data.items():
                if isinstance(studentInfo, dict) and "name" in studentInfo and "embeddings" in studentInfo:
                    database_cache[studentInfo["name"]] = studentInfo["embeddings"]
                    # print(f"Embedding carregado para: {studentInfo['name']}")

    print(f"Cache de embeddings recarregado com {len(database_cache)} usuários")
    return database_cache

# Carrega o cache inicialmente
# Needs to happen AFTER db is initialized
if db:
    reload_database_cache()
else:
    print("AVISO: DB não inicializado, cache de embeddings não carregado inicialmente.")

@app.route("/submit_info", methods=["POST"])
def submit_info():
    try:
        # Get the form data
        name = request.form.get("name")
        email = request.form.get("email")
        userType = request.form.get("userType")
        classes = request.form.getlist("classes")  # Get all selected classes
        password = request.form.get("password")

        # Get the last uploaded image
        if not hasattr(app, 'last_captured_image') or not app.last_captured_image:
             flash("Erro: Nenhuma imagem foi capturada recentemente.", "error")
             return redirect(url_for("add_info"))

        studentId, _ = os.path.splitext(app.last_captured_image)
        # Use the absolute path from app.config
        fileName = os.path.join(app.config["UPLOAD_FOLDER"], app.last_captured_image)

        if not os.path.exists(fileName):
            flash(f"Erro: Arquivo de imagem não encontrado: {fileName}", "error")
            return redirect(url_for("add_info"))

        data = cv2.imread(fileName)
        if data is None:
            flash(f"Erro ao ler imagem: {fileName}", "error")
            return redirect(url_for("add_info"))

        # Detect faces in the image
        faces = detect_faces(data)
        if not faces:
            flash("Nenhum rosto detectado na imagem capturada.", "warning")
            # Decide if you want to proceed without embedding or return error
            return redirect(url_for("add_info")) # Or redirect to retry

        embedding = None
        for face in faces:
            try:
                # Align the face
                aligned_face = align_face(data, face)
                if aligned_face is None:
                    print("Falha ao alinhar rosto")
                    continue # Try next face

                # Extract features from the face
                embedding_result, spoofing_info = extract_features(aligned_face, check_spoofing=False)
                
                # Verifica se foi detectado spoofing
                if spoofing_info.get("spoofing_detected", False):
                    print(f"🚨 SPOOFING DETECTADO para {name}")
                    print(f"Confidence: {spoofing_info.get('confidence', 0):.2f}")
                    continue  # Pula esta face e tenta a próxima
                
                # CORREÇÃO: embedding_result agora é o embedding direto, não uma lista
                if embedding_result is not None:
                    embedding = embedding_result  # ✅ Agora é direto
                    print(f"Embedding extraído com sucesso para {name}")
                    break # Use the first successful embedding
                else:
                    print("Falha ao extrair embedding")

            except Exception as face_proc_err:
                print(f"Erro ao processar face para {name}: {face_proc_err}")
                # Continue trying other faces if available

        if embedding is None:
            flash("Não foi possível extrair as características faciais da imagem. Tente novamente.", "error")
            return redirect(url_for("add_info"))

        # Add the information to the database
        student_data = {
            "name": name,
            "email": email,
            "userType": userType,
            "classes": {class_: int("0") for class_ in classes},
            "password": password,
            "embeddings": embedding,  # O embedding já é uma lista, não precisa acessar o índice 0
        }

        # Salva os dados do aluno
        db.child(f"Students/{studentId}").set(student_data)
        
        # Recarrega o cache de embeddings para reconhecer o novo usuário imediatamente
        reload_database_cache()

        # Adiciona mensagem de sucesso como flash
        flash(f"Cadastro de {name} realizado com sucesso!", "success")
        
        # Redireciona para a página inicial
        return redirect(url_for("home"))
    except Exception as e:
        print(f"Erro ao submeter informações: {e}")
        flash(f"Erro ao submeter informações: {e}", "error")
        return redirect(url_for("add_info"))

@app.route("/switch_camera", methods=["POST"])
def switch_camera():
    try:
        camera_type = request.json.get("camera_type")
        if camera_type not in ["local", "ip"]:
            return jsonify({"success": False, "message": "Tipo de câmera inválido"}), 400
            
        camera_manager.switch_camera(camera_type)
        return jsonify({"success": True, "message": f"Câmera alterada para {camera_type}"})
    except Exception as e:
        print(f"Erro ao trocar câmera: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

def upload_database(filename):
    """
    Faz upload de um arquivo para o armazenamento do Google Cloud (via Firebase Storage).
    Retorna uma tupla (erro_ocorreu, mensagem_erro).
    """
    try:
        # Verifica se o nome do arquivo é um número (sem a extensão)
        if not filename[:-4].isdigit():
            return True, "O nome do arquivo deve ser um número"

        # Constrói o caminho completo do arquivo
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        
        # Verifica se o arquivo existe localmente
        if not os.path.exists(file_path):
            return True, "Arquivo não encontrado no sistema"

        # Faz o upload para o Google Cloud Storage via Firebase
        try:
            if bucket is not None:
                # Define o caminho no Google Cloud Storage para seguir a mesma estrutura local
                cloud_path = f"static/images/{filename}"
                blob = bucket.blob(cloud_path)
                blob.upload_from_filename(file_path)
                print(f"Arquivo {filename} enviado com sucesso para o Google Cloud Storage em {cloud_path}")
                
                # Em vez de usar URLs do Google Cloud Storage, vamos usar o arquivo local
                # que já foi salvo em static/images, servido diretamente pelo Flask
                local_url = url_for("static", filename=f"images/{filename}")
                print(f"URL local do arquivo: {local_url}")
            else:
                print("Bucket de armazenamento não disponível, usando apenas armazenamento local")
                local_url = url_for("static", filename=f"images/{filename}")
            
            return False, None
        except Exception as storage_error:
            print(f"Erro específico do Google Cloud Storage: {storage_error}")
            # Se falhar o upload para o Cloud, ainda podemos usar a imagem local
            print("Usando imagem local apesar do erro de upload para o Cloud")
            return False, None
        
    except Exception as e:
        print(f"Erro ao fazer upload para o banco de dados: {e}")
        return True, f"Erro ao fazer upload: {str(e)}"

@app.route('/set_anti_spoofing', methods=['POST'])
def set_anti_spoofing():
    """Endpoint para configurar anti-spoofing"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "message": "Dados inválidos"}), 400
            
        enabled = data.get('enabled', True)
        threshold = data.get('threshold', 0.5)
        
        # Atualiza configurações
        from detection.anti_spoofing import anti_spoofing_detector
        anti_spoofing_detector.enabled = enabled
        anti_spoofing_detector.liveness_threshold = threshold
        
        return jsonify({
            "success": True,
            "message": "Configurações anti-spoofing atualizadas",
            "enabled": enabled,
            "threshold": threshold
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

def match_with_database(img, database):
    '''A função "match_with_database" recebe uma imagem e um banco de dados como entrada, detecta faces na
    imagem, alinha e extrai características de cada face, e faz a correspondência com uma face no banco de dados.
    '''
    global match, global_zoom_factor
    match = None
    try:
        print("Iniciando match_with_database...")
        if img is None:
            print("Erro: imagem vazia")
            return "Erro: imagem vazia"
            
        if not database:
            print("Erro: banco de dados vazio")
            return "Erro: banco de dados vazio"
            
        height, width = img.shape[:2]
        print(f"Dimensões da imagem: {width}x{height}")
        
        # Define o threshold baseado no zoom
        threshold = global_threshold_zoom if global_zoom_factor > 1.0 else global_threshold_normal
        print(f"Usando threshold: {threshold} (zoom_factor: {global_zoom_factor})")
        
        # Tenta diferentes escalas para detecção facial
        faces = None
        scale_factors = [1.0, 0.75, 0.5]
        
        for scale in scale_factors:
            if scale != 1.0:
                scaled_img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                print(f"Tentando detecção com escala {scale}, tamanho: {scaled_img.shape[:2]}")
                faces_scaled = detect_faces(scaled_img)
                
                if faces_scaled is not None and len(faces_scaled) > 0:
                    # Redimensionar coordenadas para o tamanho original
                    faces = [(int(x/scale), int(y/scale), 
                             int(w/scale), int(h/scale)) for x, y, w, h in faces_scaled]
                    print(f"Face detectada com escala {scale}")
                    break
            else:
                print("Tentando detecção com escala original")
                faces = detect_faces(img)
                if faces is not None and len(faces) > 0:
                    print("Face detectada com escala original")
                    break
        
        if faces is None or len(faces) == 0:
            print("Nenhuma face detectada")
            # Tenta salvar a imagem original para debug
            try:
                cv2.imwrite("static/recognized/no_face.png", img)
            except Exception as e:
                print(f"Erro ao salvar imagem de debug: {e}")
            return "No face detected"
        
        print(f"Detectadas {len(faces)} faces")
        
        # Desenha o retângulo de contorno para as faces detectadas
        img_with_faces = img.copy()
        for x, y, w, h in faces:
            cv2.rectangle(img_with_faces, (x, y), (x+w, y+h), (0, 0, 255), 2)
            
        # Salva a imagem com as faces marcadas
        try:
            cv2.imwrite("static/recognized/faces_detected.png", img_with_faces)
        except Exception as e:
            print(f"Erro ao salvar imagem com faces: {e}")
            
        # Salva a imagem final que será mostrada ao usuário
        try:
            cv2.imwrite("static/recognized/recognized.png", img_with_faces, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print("Imagem com faces salva com sucesso")
        except Exception as e:
            print(f"Erro ao salvar imagem final: {e}")
            
        # Processa cada face detectada
        for face_idx, face in enumerate(faces):
            try:
                print(f"Processando face {face_idx+1}/{len(faces)}")
                aligned_face = align_face(img, face)
                
                # Salva a face alinhada para debug
                try:
                    cv2.imwrite(f"static/recognized/aligned_face_{face_idx}.png", aligned_face)
                except Exception as e:
                    print(f"Erro ao salvar face alinhada: {e}")
                    
                # Extrai características faciais
                embedding_result, spoofing_info = extract_features(aligned_face, check_spoofing=False)
                
                if spoofing_info.get("spoofing_detected", False):
                    print(f"🚨 SPOOFING DETECTADO na face {face_idx+1}")
                    print(f"Confidence: {spoofing_info.get('confidence', 0):.2f}")
                    
                    # Salva imagem suspeita para análise
                    try:
                        cv2.imwrite(f"static/recognized/spoofing_detected_{face_idx}.png", aligned_face)
                    except Exception as e:
                        print(f"Erro ao salvar imagem de spoofing: {e}")
                    
                    continue  # Pula esta face e tenta a próxima
                
                if embedding_result:
                    embedding = embedding_result
                    print(f"Características extraídas com sucesso: {len(embedding)}")
                    
                    # Tenta encontrar uma correspondência
                    match_result = match_face(embedding, database, threshold=threshold)
                    print(f"Resultado da correspondência: {match_result}")
                    
                    if match_result:
                        match = match_result
                        return f"Match found: {match}"
                else:
                    print("Falha ao extrair características faciais")
            except Exception as e:
                print(f"Erro ao processar face {face_idx}: {e}")
                import traceback
                print(traceback.format_exc())
        
        # Se chegou aqui, é porque não encontrou correspondência para nenhuma face
        return "No match found"
    except Exception as e:
        print(f"Erro no match_with_database: {e}")
        import traceback
        print(traceback.format_exc())
        return "Erro ao processar imagem"

def preprocess_frame(frame, apply_sharpen=True):
    """
    Aplica pré-processamento na imagem para melhorar a qualidade do reconhecimento facial.
    Usa técnicas leves para não impactar a performance.
    """
    try:
        # Converte para YCrCb para processar apenas o canal de luminância
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:,:,0]
        
        # Ajusta os parâmetros baseado no zoom
        if global_zoom_factor > 1.0:
            # Parâmetros mais agressivos para zoom
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
            y = clahe.apply(y)
            
            # Redução de ruído mais suave para preservar detalhes
            y = cv2.bilateralFilter(y, d=3, sigmaColor=35, sigmaSpace=35)
            
            # Sharpening mais forte para zoom
            if apply_sharpen:
                # Kernel de sharpening mais agressivo para zoom
                kernel = np.array([[-0.7,-0.7,-0.7],
                                 [-0.7, 6.6,-0.7],
                                 [-0.7,-0.7,-0.7]]) / 1.0
                y = cv2.filter2D(y, -1, kernel)
                
                # Aplica um segundo sharpening mais suave para melhorar detalhes
                kernel2 = np.array([[-0.3,-0.3,-0.3],
                                  [-0.3, 3.4,-0.3],
                                  [-0.3,-0.3,-0.3]]) / 1.0
                y = cv2.filter2D(y, -1, kernel2)
        else:
            # Parâmetros normais para sem zoom
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4,4))
            y = clahe.apply(y)
            
            # Redução de ruído padrão
            y = cv2.bilateralFilter(y, d=3, sigmaColor=50, sigmaSpace=50)
            
            # Sharpening padrão
            if apply_sharpen:
                kernel = np.array([[-0.5,-0.5,-0.5],
                                 [-0.5, 5,-0.5],
                                 [-0.5,-0.5,-0.5]]) / 1.0
                y = cv2.filter2D(y, -1, kernel)
        
        # Normalização de iluminação com clipping para evitar valores extremos
        y = cv2.normalize(y, None, 10, 245, cv2.NORM_MINMAX)
        
        # Restaura o canal Y processado
        ycrcb[:,:,0] = y
        
        # Converte de volta para BGR
        processed = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        
        return processed
    except Exception as e:
        print(f"Erro no pré-processamento: {e}")
        return frame  # Retorna o frame original em caso de erro

def gen_frames_real_time():
    global recognized_events, global_zoom_factor, global_threshold_zoom, global_threshold_normal
    global tracking_cache, last_embedding_time
    global global_preprocess_with_zoom  # NOVO: usar flag global
    frame_count = 0
    current_time = time.time()
    
    # Referência local para registros de presença para evitar duplicados na mesma sessão
    session_recognized = set(attendance_registered)
    
    try:
        while True:
            # Tenta obter um frame da câmera atual
            frame = camera_manager.read_frame()
            
            # Se não conseguiu obter um frame, retorna um frame em branco
            if frame is None:
                print(f"Frame nulo recebido da câmera (tentativa {frame_count})")
                frame_count += 1
                
                # Após 3 tentativas consecutivas sem obter frame, envia um frame em branco para não travar o frontend
                if frame_count >= 3:
                    print("Enviando frame em branco após múltiplas falhas")
                    blank_frame = np.zeros((480, 640, 3), np.uint8)
                    cv2.putText(blank_frame, "Conectando...", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    _, buffer = cv2.imencode(".jpg", blank_frame)
                    frame_bytes = buffer.tobytes()
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
                
                # Pequena pausa para não sobrecarregar o CPU
                time.sleep(0.1)
                continue
            
            # Reseta o contador de frames vazios
            frame_count = 0
            current_time = time.time()

            # --- Aplicar Zoom e Pré-processamento (mantido como está) ---
            if global_zoom_factor > 1.0:
                try:
                    h, w = frame.shape[:2]
                    if h > 0 and w > 0: # Certificar que o frame tem dimensões válidas
                        # Calcular o centro do corte
                        center_x, center_y = w // 2, h // 2
                        
                        # Calcular a nova largura e altura da região de corte
                        crop_w = int(w / global_zoom_factor)
                        crop_h = int(h / global_zoom_factor)
                        
                        # Calcular os pontos de início do corte
                        x_start = center_x - crop_w // 2
                        y_start = center_y - crop_h // 2
                        
                        # Garantir que os pontos de corte estão dentro dos limites da imagem
                        x_start = max(0, x_start)
                        y_start = max(0, y_start)
                        
                        # Calcular os pontos finais do corte
                        x_end = x_start + crop_w
                        y_end = y_start + crop_h
                        
                        # Garantir que os pontos finais não excedam as dimensões da imagem
                        x_end = min(w, x_end)
                        y_end = min(h, y_end)

                        # Recortar o frame
                        cropped_frame = frame[y_start:y_end, x_start:x_end]
                        
                        # Redimensionar a região cortada de volta ao tamanho original do frame
                        if cropped_frame.size > 0:
                            # NOVO: só aplica pré-processamento se a flag estiver True
                            if global_preprocess_with_zoom:
                                processed_frame = preprocess_frame(cropped_frame, apply_sharpen=True)
                            else:
                                processed_frame = cropped_frame
                            frame = cv2.resize(processed_frame, (w, h), interpolation=cv2.INTER_LINEAR)
                        else:
                            print("Aviso: Corte do zoom resultou em frame vazio. Usando frame original.")
                    else:
                        print("Aviso: Frame inválido para aplicar zoom (dimensões 0).")
                except Exception as e_zoom:
                    print(f"Erro ao aplicar zoom e pré-processamento: {e_zoom}")
            # --- FIM: Aplicar Zoom e Pré-processamento ---
                
            # Reduz o tamanho da imagem para uma detecção mais rápida
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            faces = detect_faces(small_frame)
            
            # Define o threshold baseado no zoom usando as variáveis globais
            threshold = global_threshold_zoom if global_zoom_factor > 1.0 else global_threshold_normal
            
            # Adiciona uma área para estatísticas abaixo da imagem
            stats_height = 100
            stats_frame = np.zeros((stats_height, frame.shape[1], 3), dtype=np.uint8)
            
            # Adiciona as estatísticas
            y_offset = 20
            cv2.putText(stats_frame, f"Threshold: {threshold:.2f}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(stats_frame, f"Zoom: {global_zoom_factor:.1f}x", (10, y_offset + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(stats_frame, f"Camera: {camera_manager.current_camera_type.upper()}", (10, y_offset + 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(stats_frame, f"Faces detectadas: {len(faces) if faces is not None else 0}", (10, y_offset + 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Concatena o frame original com o frame de estatísticas
            combined_frame = np.vstack((frame, stats_frame))
            
            if faces is None or len(faces) == 0:
                face_cache.clear()
                tracking_cache.clear()  # Limpa o cache de tracking
                cv2.putText(combined_frame, "Aguardando rosto...", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            else:
                # Ajusta as coordenadas para o tamanho original
                faces = [(int(x*2), int(y*2), int(w*2), int(h*2)) for x, y, w, h in faces]
                faces = faces[:2]  # Processa no máximo 2 faces por frame
                
                # Limpa tracking cache antigo
                tracking_cache = {k: v for k, v in tracking_cache.items() 
                                if current_time - v['timestamp'] < TRACKING_TIMEOUT}
                
                for face in faces:
                    x, y, w, h = face
                    if w < 50 or h < 50:
                        cv2.rectangle(combined_frame, (x, y), (x+w, y+h), (0, 0, 255), 1)
                        continue
                    
                    tracking_key = get_tracking_key(face)
                    face_id = f"{tracking_key[0]}_{tracking_key[1]}"
                    
                    # Verifica se a face está sendo trackeada
                    is_tracked = False
                    for tracked_key, tracked_data in tracking_cache.items():
                        if is_same_face(face, tracked_data['face']):
                            is_tracked = True
                            tracking_cache[tracked_key]['face'] = face  # Atualiza posição
                            tracking_cache[tracked_key]['timestamp'] = current_time
                            label = tracked_data['label']
                            is_match = tracked_data['is_match']
                            break
                    
                    if not is_tracked:
                        # Verifica se é hora de extrair novo embedding
                        should_extract = (face_id not in last_embedding_time or 
                                        current_time - last_embedding_time[face_id] >= EMBEDDING_INTERVAL)
                        
                        if should_extract:
                            try:
                                aligned_face = align_face(frame, face)
                                embedding_data, spoofing_info = extract_features(aligned_face, check_spoofing=False)
                                if embedding_data:
                                    embedding = embedding_data
                                    match_name = match_face(embedding, database_cache, threshold=threshold)
                                    label = match_name if match_name else "Desconhecido"
                                    is_match = bool(match_name)
                                    
                                    # Atualiza o cache de tracking
                                    tracking_cache[tracking_key] = {
                                        'face': face,
                                        'label': label,
                                        'is_match': is_match,
                                        'timestamp': current_time
                                    }
                                    last_embedding_time[face_id] = current_time
                                else:
                                    label = "Nao reconhecido"
                                    is_match = False
                            except Exception as e:
                                print(f"Erro ao processar face: {e}")
                                label = ""
                                is_match = False
                        else:
                            # Usa o último resultado conhecido
                            label = "Processando..."
                            is_match = False
                    
                    # Desenha o retângulo e o label
                    color = (0, 255, 0) if is_match else (0, 0, 255)
                    cv2.rectangle(combined_frame, (x, y), (x+w, y+h), color, 1)
                    cv2.putText(combined_frame, label, (x, y-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    # Lógica para disparar o modal de reconhecimento (mantida como está)
                    if is_match and label != "Desconhecido":
                        # Verifica se já foi detectado nesta sessão do stream atual
                        if label not in user_detection_times:
                            user_detection_times[label] = current_time
                            user_modal_triggered[label] = False
                        elif (current_time - user_detection_times[label] >= 1.5) and not user_modal_triggered[label]:
                            recognized_events.append({"user": label, "timestamp": current_time})
                            user_modal_triggered[label] = True
                            
                            # Registra a presença no banco de dados se ainda não foi registrada nesta sessão do servidor
                            if label not in session_recognized:
                                try:
                                    print(f"Registrando presença para {label}")
                                    current_students_data = db.child("Students").get()
                                    
                                    if isinstance(current_students_data, list):
                                        for i, studentInfo in enumerate(current_students_data):
                                            if studentInfo and studentInfo.get("name") == label:
                                                classes_info = studentInfo.get("classes", {})
                                                
                                                for lab_code in classes_info:
                                                    current_count = classes_info.get(lab_code, 0)
                                                    print(f"Incrementando presença em {lab_code} de {current_count} para {current_count + 1}")
                                                    db.child(f"Students/{i}/classes/{lab_code}").set(current_count + 1)
                                                    register_attendance(str(i), label, lab_code, "Monitoramento em Tempo Real")
                                                
                                                # Adiciona aos dois conjuntos - o global e o local
                                                attendance_registered.add(label)
                                                session_recognized.add(label)
                                                break
                                    
                                    elif isinstance(current_students_data, dict):
                                        for student_id, studentInfo in current_students_data.items():
                                            if studentInfo and studentInfo.get("name") == label:
                                                classes_info = studentInfo.get("classes", {})
                                                
                                                for lab_code in classes_info:
                                                    current_count = classes_info.get(lab_code, 0)
                                                    print(f"Incrementando presença em {lab_code} de {current_count} para {current_count + 1}")
                                                    db.child(f"Students/{student_id}/classes/{lab_code}").set(current_count + 1)
                                                    register_attendance(str(student_id), label, lab_code, "Monitoramento em Tempo Real")
                                                
                                                # Adiciona aos dois conjuntos - o global e o local
                                                attendance_registered.add(label)
                                                session_recognized.add(label)
                                                break
                                    
                                    print(f"Presença registrada com sucesso para {label}")
                                except Exception as e:
                                    print(f"Erro ao registrar presença para {label}: {e}")
            
            # Codifica o frame combinado em JPEG
            _, buffer = cv2.imencode(".jpg", combined_frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
            frame_bytes = buffer.tobytes()
            
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
                   
    except Exception as e:
        print(f"Erro no gen_frames_real_time: {e}")
        import traceback
        print(traceback.format_exc())
        
        # Em caso de erro, envia um frame com mensagem de erro
        try:
            error_frame = np.zeros((480 + stats_height, 640, 3), np.uint8)
            cv2.putText(error_frame, "Erro na câmera", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            _, buffer = cv2.imencode(".jpg", error_frame)
            frame_bytes = buffer.tobytes()
            yield (b"--frame\r\n"
                  b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        except:
            # Se tudo falhar, envia um frame vazio
            yield (b"--frame\r\n"
                  b"Content-Type: image/jpeg\r\n\r\n" + b"" + b"\r\n")

@app.route("/")
def home():
    try:
        return render_template("home.html")
    except Exception as e:
        print(f"Erro ao renderizar home: {e}")
        return "Erro ao renderizar home"


@app.route("/add_info")
def add_info():
    try:
        return render_template("add_info.html")
    except Exception as e:
        print(f"Erro ao renderizar add_info: {e}")
        return "Erro ao renderizar add_info"


@app.route("/attendance")
def attendance():
    try:
        # Carrega os dados dos alunos do Firebase
        students_data = db.child("Students").get()
        
        # Se não houver nenhum dado, renderiza com um dicionário vazio
        if not students_data:
            return render_template("attendance.html", students={})
        
        students = {}
        # Se os dados forem uma lista
        if isinstance(students_data, list):
            for i, studentInfo in enumerate(students_data):
                if studentInfo is None:
                    continue  # Pula entradas inválidas
                students[i] = [
                    studentInfo.get("name", "Sem nome"),
                    studentInfo.get("email", "Sem email"),
                    studentInfo.get("userType", "Desconhecido"),
                    studentInfo.get("classes", {})
                ]
        # Se os dados forem um dicionário
        elif isinstance(students_data, dict):
            for key, studentInfo in students_data.items():
                if studentInfo is None:
                    continue
                students[key] = [
                    studentInfo.get("name", "Sem nome"),
                    studentInfo.get("email", "Sem email"),
                    studentInfo.get("userType", "Desconhecido"),
                    studentInfo.get("classes", {})
                ]
        else:
            # Caso não seja lista nem dicionário
            return render_template("attendance.html", students={})
        
        return render_template("attendance.html", students=students)
    except Exception as e:
        print(f"Erro ao renderizar attendance: {e}")
        return "Erro ao renderizar attendance"




@app.route("/upload", methods=["POST"])
def upload():
    global filename
    try:
        # Check if a file was uploaded
        if "file" not in request.files:
            return "No file uploaded", 400

        file = request.files["file"]

        # Check if the file is one of the allowed types/extensions
        if file.filename == "":
            return "No selected file", 400

        if file and allowed_file(file.filename):
            # Make the filename safe, remove unsupported chars
            filename = secure_filename(file.filename)
            
            # Carrega os dados dos alunos do Firebase
            students_data = db.child("Students").get()
            try:
                # Obtain the last studentId number from the database
                if isinstance(students_data, list):
                    studentId = len(students_data)
                elif isinstance(students_data, dict):
                    studentId = len(students_data)
                else:
                    studentId = 1
            except (TypeError, AttributeError):
                studentId = 1

            filename = f"{studentId}.png"

            # Move the file from the temporal folder to
            # the upload folder we setup
            file.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))

            # Upload the file to the database
            val, err = upload_database(filename)

            if val:
                return err

            # Redirect the user to the uploaded_file route
            return redirect(url_for("add_info"))

        return "File upload failed", 400
    except Exception as e:
        print(f"Erro ao fazer upload: {e}")
        return f"Erro ao fazer upload: {e}", 500

def allowed_file(filename):
    # Put your allowed file types here
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")  # for browser cache
        # Generate the URL of the image
        url = url_for("static", filename="images/" + filename, v=timestamp)
        # Return an HTML string that includes an <img> tag
        return f'<h1>File uploaded successfully</h1><img src="{url}" alt="Uploaded image">'
    except Exception as e:
        print(f"Erro ao exibir arquivo enviado: {e}")
        return f"Erro ao exibir arquivo enviado: {e}", 500


@app.route("/video_feed")
def video_feed():
    try:
        return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    except Exception as e:
        print(f"Erro no video_feed: {e}")
        return f"Erro no video_feed: {e}", 500


@app.route("/capture", methods=["POST"])
def capture():
    try:
        # Verifica se um arquivo foi enviado
        if "file" not in request.files:
            return jsonify({"success": False, "message": "Nenhum arquivo enviado"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"success": False, "message": "Nenhum arquivo selecionado"}), 400

        # Carrega os dados dos alunos do Firebase
        students_data = db.child("Students").get()
        try:
            # Obtém o último ID de estudante do banco de dados
            if isinstance(students_data, list):
                studentId = len(students_data)
            elif isinstance(students_data, dict):
                studentId = len(students_data)
            else:
                studentId = 1
        except (TypeError, AttributeError):
            studentId = 1

        # Define o nome do arquivo
        filename = f"{studentId}.png"
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        # Garante que o diretório existe
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

        # Salva o arquivo
        file.save(file_path)

        # Verifica se o arquivo foi salvo corretamente
        if not os.path.exists(file_path):
            return jsonify({"success": False, "message": "Erro ao salvar a imagem"}), 500

        # Lê a imagem salva
        image = cv2.imread(file_path)
        if image is None:
            try:
                os.remove(file_path)
            except:
                pass
            return jsonify({"success": False, "message": "Erro ao processar a imagem"}), 400

        # Detecta faces na imagem
        faces = detect_faces(image)
        if not faces:
            try:
                os.remove(file_path)
            except:
                pass
            return jsonify({"success": False, "message": "Nenhum rosto detectado na imagem. Por favor, olhe diretamente para a câmera e tente novamente."}), 400

        # Processa a primeira face detectada
        face = faces[0]
        aligned_face = align_face(image, face)
        embedding_result, spoofing_info = extract_features(aligned_face, check_spoofing=False)

        if not embedding_result:
            try:
                os.remove(file_path)
            except:
                pass
            return jsonify({"success": False, "message": "Erro ao extrair características do rosto. Tente novamente com melhor iluminação."}), 400

        # Armazena a referência da imagem capturada
        app.last_captured_image = filename

        # Upload para o banco de dados
        erro, mensagem = upload_database(filename)
        if erro:
            try:
                os.remove(file_path)
            except:
                pass
            return jsonify({"success": False, "message": mensagem}), 400

        return jsonify({
            "success": True,
            "message": "Foto capturada com sucesso",
            "image_url": url_for("static", filename=f"images/{filename}")
        })

    except Exception as e:
        print(f"Erro ao capturar imagem: {e}")
        # Tenta limpar o arquivo se houver erro
        try:
            if 'file_path' in locals():
                os.remove(file_path)
        except:
            pass
        return jsonify({"success": False, "message": f"Erro ao capturar imagem: {e}"}), 500


@app.route("/recognize", methods=["GET", "POST"])
def recognize():
    global detection, match
    match = None  # Garante que o match começa como None
    detection = "No face detected"  # Valor padrão
    
    try:
        print("Iniciando reconhecimento facial...")
        
        # Recarrega o banco de dados para reconhecer novos usuários cadastrados
        reload_database_cache()
        
        # Inicializa a câmera se ainda não estiver inicializada
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Erro: Não foi possível abrir a câmera")
            return redirect(url_for("select_class"))
        
        # Tenta capturar vários frames para garantir uma boa imagem
        frames = []
        for i in range(5):  # Captura 5 frames
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
            else:
                print(f"Erro ao capturar o frame {i}")
        
        cap.release()  # Libera a câmera
        
        if not frames:
            print("Erro: Nenhum frame capturado")
            return redirect(url_for("select_class"))
        
        # Usa o último frame capturado
        frame = frames[-1]
        
        # Salva a imagem original para debug
        cv2.imwrite("static/recognized/original.png", frame)
        print(f"Imagem capturada: {frame.shape}")
        
        # Usa o cache de database já carregado para reconhecimento
        
        # Executa o reconhecimento facial
        detection = match_with_database(frame, database_cache)
        print(f"Resultado do reconhecimento: {detection}")
        
        if match:
            print(f"Match encontrado: {match}")
        
        # Adiciona o parâmetro reconStatus=completed à URL de redirecionamento
        return redirect(url_for("select_class", reconStatus="completed"))
    except Exception as e:
        import traceback
        print(f"Erro ao reconhecer: {e}")
        print(traceback.format_exc())  # Imprime o stack trace completo
        return f"Erro ao reconhecer: {e}", 500


def get_signed_url(blob_name, expiration_minutes=10):
    """
    Gera uma URL assinada para acesso temporário a um arquivo no Google Cloud Storage.
    
    Args:
        blob_name: Nome do arquivo no bucket
        expiration_minutes: Tempo de validade da URL em minutos
        
    Returns:
        URL assinada ou None em caso de erro
    """
    try:
        if bucket is None:
            print("Bucket do Google Cloud Storage não inicializado")
            return None
        
        # Normaliza o caminho substituindo backslashes por forward slashes
        blob_name = blob_name.replace("\\", "/")
        
        # Adiciona a extensão .png se não existir e se não houver outra extensão
        if "." not in os.path.basename(blob_name):
            blob_name = f"{blob_name}.png"
            
        print(f"Gerando URL assinada para blob: {blob_name}")    
        blob = bucket.blob(blob_name)
        
        if not blob.exists():
            print(f"Arquivo {blob_name} não encontrado no Google Cloud Storage")
            return None
            
        # Importa o módulo datetime para usar timedelta
        from datetime import timedelta
        
        url = blob.generate_signed_url(
            version="v4",
            expiration=timedelta(minutes=expiration_minutes),
            method="GET"
        )
        print(f"URL assinada gerada com sucesso para {blob_name}: {url}")
        return url
    except Exception as e:
        print(f"Erro ao gerar URL assinada para {blob_name}: {e}")
        import traceback
        print(traceback.format_exc())
        return None

@app.route("/select_class", methods=["GET", "POST"])
def select_class():
    global detection, match
    
    try:
        if request.method == "POST":
            selected_class = request.form.get("classes")
            
            if not selected_class:
                return "Por favor, selecione um laboratório", 400
            
            # Gera a URL da imagem do usuário reconhecido para a página de resultado
            # Corrige o uso do módulo datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
            url = url_for("static", filename="recognized/recognized.png", v=timestamp)
            
            # Se temos um match, usamos a imagem do perfil do usuário
            if match:
                students_data = db.child("Students").get()
                if students_data:
                    # Procura o ID do usuário reconhecido
                    user_id = None
                    if isinstance(students_data, list):
                        for i, studentInfo in enumerate(students_data):
                            if studentInfo and studentInfo.get("name") == match:
                                # Encontrou o aluno, usa o ID para formar o caminho da imagem
                                user_id = i
                                
                                # Verifica se a imagem existe localmente e, se não, baixa do Google Cloud
                                filename = f"{i}.png"
                                file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                                
                                if not os.path.exists(file_path):
                                    print(f"Imagem {filename} não encontrada localmente. Tentando baixar do Google Cloud...")
                                    try:
                                        if bucket is not None:
                                            # Tenta primeiro no caminho correto (static/images/)
                                            cloud_path = f"static/images/{filename}"
                                            blob = bucket.blob(cloud_path)
                                            
                                            # Se não existe, tenta na raiz (caminho antigo)
                                            if not blob.exists():
                                                print(f"Arquivo não encontrado em {cloud_path}, tentando na raiz...")
                                                blob = bucket.blob(filename)
                                            
                                            # Se encontrou em algum lugar, faz o download
                                            if blob.exists():
                                                blob.download_to_filename(file_path)
                                                print(f"Imagem {blob.name} baixada com sucesso do Google Cloud")
                                            else:
                                                print(f"Imagem {filename} não encontrada no Google Cloud")
                                        else:
                                            print("Bucket de armazenamento não disponível")
                                    except Exception as e:
                                        print(f"Erro ao baixar imagem do Google Cloud: {e}")
                                        print("Continuando com a URL da imagem de reconhecimento...")
                                
                                # Mesmo se falhar o download, tentamos usar a URL local
                                timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
                                user_image_url = url_for("static", filename=f"images/{i}.png", v=timestamp)
                                print(f"Definindo URL da imagem: {user_image_url}")
                                break
                    elif isinstance(students_data, dict):
                        for student_id, studentInfo in students_data.items():
                            if studentInfo and studentInfo.get("name") == match:
                                # Encontrou o aluno, usa o ID para formar o caminho da imagem
                                user_id = student_id
                                
                                # Verifica se a imagem existe localmente e, se não, baixa do Google Cloud
                                filename = f"{student_id}.png"
                                file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                                
                                if not os.path.exists(file_path):
                                    print(f"Imagem {filename} não encontrada localmente. Tentando baixar do Google Cloud...")
                                    try:
                                        if bucket is not None:
                                            # Tenta primeiro no caminho correto (static/images/)
                                            cloud_path = f"static/images/{filename}"
                                            blob = bucket.blob(cloud_path)
                                            
                                            # Se não existe, tenta na raiz (caminho antigo)
                                            if not blob.exists():
                                                print(f"Arquivo não encontrado em {cloud_path}, tentando na raiz...")
                                                blob = bucket.blob(filename)
                                            
                                            # Se encontrou em algum lugar, faz o download
                                            if blob.exists():
                                                blob.download_to_filename(file_path)
                                                print(f"Imagem {blob.name} baixada com sucesso do Google Cloud")
                                            else:
                                                print(f"Imagem {filename} não encontrada no Google Cloud")
                                        else:
                                            print("Bucket de armazenamento não disponível")
                                    except Exception as e:
                                        print(f"Erro ao baixar imagem do Google Cloud: {e}")
                                        print("Continuando com a URL da imagem de reconhecimento...")
                                
                                # Mesmo se falhar o download, tentamos usar a URL local
                                timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
                                user_image_url = url_for("static", filename=f"images/{student_id}.png", v=timestamp)
                                print(f"Definindo URL da imagem: {user_image_url}")
                                break
                
            students_data = db.child("Students").get()
                
            if not students_data:
                return "Nenhum aluno encontrado", 404
            
            # Variáveis para controlar o fluxo de verificação
            aluno_encontrado = False
            aluno_matriculado = False
            
            # Padroniza o valor do laboratório selecionado
            selected_class = selected_class.strip().upper()
            
            if isinstance(students_data, list):
                for i, studentInfo in enumerate(students_data):
                    if studentInfo and studentInfo.get("name") == match:
                        aluno_encontrado = True
                        classes_info = studentInfo.get("classes", {})
                        
                        # Verifica se o aluno está matriculado na disciplina selecionada
                        # Tenta encontrar o laboratório ignorando maiúsculas/minúsculas e espaços
                        for class_name in classes_info.keys():
                            if class_name.strip().upper() == selected_class:
                                aluno_matriculado = True
                                current_count = classes_info.get(class_name, 0)
                                
                                # Atualiza o contador de presenças
                                db.child(f"Students/{i}/classes/{class_name}").set(current_count + 1)
                                
                                # Registra a presença no histórico
                                register_attendance(i, match, class_name, "Registro Manual")
                                
                                return render_template("recognition_result.html", 
                                                    success=True, 
                                                    user_name=match, 
                                                    class_name=class_name,
                                                    image_url=url,
                                                    detection=detection)
                        break  # Encontrou o aluno, mas não está matriculado na disciplina
            elif isinstance(students_data, dict):
                for student_id, studentInfo in students_data.items():
                    if studentInfo and studentInfo.get("name") == match:
                        aluno_encontrado = True
                        classes_info = studentInfo.get("classes", {})
                        
                        # Verifica se o aluno está matriculado na disciplina selecionada
                        # Tenta encontrar o laboratório ignorando maiúsculas/minúsculas e espaços
                        for class_name in classes_info.keys():
                            if class_name.strip().upper() == selected_class:
                                aluno_matriculado = True
                                current_count = classes_info.get(class_name, 0)
                                
                                # Atualiza o contador de presenças
                                db.child(f"Students/{student_id}/classes/{class_name}").set(current_count + 1)
                                
                                # Registra a presença no histórico
                                register_attendance(student_id, match, class_name, "Registro Manual")
                                
                                return render_template("recognition_result.html", 
                                                    success=True, 
                                                    user_name=match, 
                                                    class_name=class_name,
                                                    image_url=url,
                                                    detection=detection)
                        break  # Encontrou o aluno, mas não está matriculado na disciplina
            
            # Após verificar todos os alunos, decide o que mostrar
            if not aluno_encontrado:
                return render_template("recognition_result.html", 
                                    error=True, 
                                    message="Aluno não encontrado")
            elif not aluno_matriculado:
                return render_template("recognition_result.html", 
                                    warning=True, 
                                    message="Aluno não está cadastrado neste laboratório",
                                    image_url=url)
        else:
            # Imagem padrão para exibição caso não consiga encontrar a imagem do usuário
            user_image_url = url_for("static", filename="recognized/recognized.png")
            
            print(f"Match encontrado: {match}")
            
            # Se temos um match (usuário reconhecido), procuramos sua imagem de perfil
            if match:
                # Busca o ID do aluno no banco
                students_data = db.child("Students").get()
                print(f"Tipo de dados dos alunos: {type(students_data)}")
                
                if students_data:
                    user_id = None
                    user_found = False
                    
                    # Busca o usuário na lista de alunos
                    if isinstance(students_data, list):
                        print(f"Buscando aluno em lista com {len(students_data)} elementos")
                        for i, studentInfo in enumerate(students_data):
                            if studentInfo and studentInfo.get("name") == match:
                                print(f"Aluno encontrado no índice {i}")
                                user_id = i
                                user_found = True
                                break
                    
                    elif isinstance(students_data, dict):
                        print(f"Buscando aluno em dicionário com {len(students_data)} chaves")
                        for student_id, studentInfo in students_data.items():
                            if studentInfo and studentInfo.get("name") == match:
                                print(f"Aluno encontrado com ID {student_id}")
                                user_id = student_id
                                user_found = True
                                break
                    
                    # Se encontramos o usuário, preparamos a URL da imagem
                    if user_found and user_id is not None:
                        # Define o nome do arquivo no Google Cloud Storage
                        filename = f"{user_id}.png"
                        
                        # Tenta primeiro no caminho correto (static/images/)
                        cloud_path = f"static/images/{filename}"
                        signed_url = get_signed_url(cloud_path)
                        
                        # Se não encontrou, tenta na raiz
                        if signed_url is None:
                            signed_url = get_signed_url(filename)
                        
                        if signed_url is not None:
                            user_image_url = signed_url
                            print(f"URL assinada do Google Cloud Storage: {user_image_url}")
                        else:
                            print("ERRO: Não foi possível gerar URL assinada, usando imagem padrão")
                            user_image_url = url_for("static", filename="recognized/recognized.png")
                    else:
                        print(f"ERRO: Aluno {match} não encontrado no banco de dados")
                else:
                    print("ERRO: Nenhum dado de aluno encontrado no banco de dados")
            
            print(f"URL final da imagem do usuário: {user_image_url}")
            
            return render_template("select_class.html",
                                recognition_complete=True if match else False,
                                user_name=match,
                              image_url=user_image_url,
                                detection=detection)
    except Exception as e:
        print(f"Erro em select_class: {e}")
        import traceback
        print(traceback.format_exc())
        return str(e), 500


def gen_frames():
    try:
        # Usa a câmera atual do gerenciador
        while True:
            frame = camera_manager.read_frame()
            if frame is None:
                continue
            ret, buffer = cv2.imencode(".jpg", frame)
            frame = buffer.tobytes()
            yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
    except Exception as e:
        print(f"Erro ao gerar frames: {e}")
        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + b"" + b"\r\n")

@app.route("/real_time")
def real_time():
    try:
        # Recarrega o cache ao entrar na página para garantir dados atualizados
        reload_database_cache()
        return render_template("real_time.html")
    except Exception as e:
        print(f"Erro ao carregar a página de presença em tempo real: {e}")
        return "Erro ao carregar a página de presença em tempo real", 500
    
@app.route('/video_feed_real_time')
def video_feed_real_time():
    """Rota para o feed de vídeo em tempo real"""
    return Response(gen_frames_real_time(),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={
                        'Cache-Control': 'no-cache, no-store, must-revalidate',
                        'Pragma': 'no-cache',
                        'Expires': '0'
                    })


# Variáveis globais para controle dos eventos de reconhecimento
recognized_events = []  # Lista que armazenará os eventos a serem enviados para o front-end

# Essa função gera os frames da câmera em tempo real

# Endpoint para fornecer os eventos de reconhecimento
@app.route('/get_recognitions')
def get_recognitions():
    global recognized_events
    # Retorna os eventos e, em seguida, limpa a lista para que não sejam reenviados
    events = recognized_events.copy()
    recognized_events.clear()
    return jsonify(events)



@app.route("/remove_student/<student_id>", methods=["DELETE"])
def remove_student(student_id):
    try:
        print(f"Iniciando remoção do aluno com ID: {student_id}")
        
        # Verificando o tipo do objeto db para diagnóstico
        print(f"Tipo do objeto db: {type(db)}")
        
        # Verifica se o aluno existe no banco de dados
        student_path = f"Students/{student_id}"
        student = db.child(student_path).get()
        
        if student is None:
            print(f"Aluno não encontrado: {student_id}")
            return jsonify({"success": False, "message": "Usuário não encontrado"}), 404
        
        print(f"Aluno encontrado, prosseguindo com a remoção")
        
        try:
            # Remove o aluno do Firebase
            db.child(student_path).remove()
            print(f"Aluno removido com sucesso: {student_path}")
            
            # Remove o histórico de presença do aluno
            history_path = f"AttendanceHistory/{student_id}"
            db.child(history_path).remove()
            print(f"Histórico de presença removido com sucesso: {history_path}")
            
            return jsonify({"success": True, "message": "Usuário removido com sucesso!"})
        except AttributeError:
            # Tentativa alternativa usando o método set com valor None
            print("Método remove() falhou, tentando método set(None)")
            db.child(student_path).set(None)
            db.child(f"AttendanceHistory/{student_id}").set(None)
            return jsonify({"success": True, "message": "Usuário removido com sucesso (usando set(None))!"})
            
    except Exception as e:
        print(f"Erro ao remover aluno: {e}")
        import traceback
        print(traceback.format_exc())
        
        # Tentativa de último recurso - importa a biblioteca correta
        try:
            print("Tentando método alternativo de remoção")
            from firebase_admin import db as admin_db
            admin_db.reference(f"Students/{student_id}").delete()
            admin_db.reference(f"AttendanceHistory/{student_id}").delete()
            return jsonify({"success": True, "message": "Usuário removido com sucesso (usando método alternativo)!"})
        except Exception as e2:
            print(f"Erro na tentativa alternativa de remoção: {e2}")
            print(traceback.format_exc())
            return jsonify({"success": False, "message": f"Erro ao remover aluno: {e}"})
    
    return jsonify({"success": False, "message": "Erro desconhecido ao remover aluno"}), 500


@app.route("/edit_student/<student_id>", methods=["POST"])
def edit_student(student_id):
    try:
        # Obtém os dados do formulário
        data = request.json
        name = data.get('name')
        email = data.get('email')
        userType = data.get('userType')
        
        if not name or not email or not userType:
            return jsonify({"success": False, "message": "Campos obrigatórios não informados"}), 400
        
        # Obtém os dados dos alunos do Firebase
        students_data = db.child("Students").get()
        
        # Variável para armazenar o aluno encontrado
        student = None
        
        # Procura pelo aluno no formato de lista
        if isinstance(students_data, list):
            student_index = int(student_id)  # Convertemos para inteiro para usar como índice
            if student_index < len(students_data):
                student = students_data[student_index]
            
            if student:
                # Atualizamos os dados do aluno
                # Preservamos os campos que não estão sendo editados
                updated_student = dict(student)  # Cria uma cópia do dicionário
                updated_student["name"] = name
                updated_student["email"] = email
                updated_student["userType"] = userType
                
                # Atualiza o aluno no Firebase
                db.child(f"Students/{student_id}").set(updated_student)
                
                return jsonify({
                    "success": True, 
                    "message": "Dados do usuário atualizados com sucesso",
                    "updated_data": {
            "name": name,
            "email": email,
            "userType": userType
        }
                })
        
        # Procura pelo aluno no formato de dicionário
        elif isinstance(students_data, dict):
            if student_id in students_data:
                student = students_data[student_id]
            
            if student:
                # Atualizamos os dados do aluno
                # Preservamos os campos que não estão sendo editados
                updated_student = dict(student)  # Cria uma cópia do dicionário
                updated_student["name"] = name
                updated_student["email"] = email
                updated_student["userType"] = userType
                
                # Atualiza o aluno no Firebase
                db.child(f"Students/{student_id}").set(updated_student)
        
        return jsonify({
            "success": True, 
            "message": "Dados do usuário atualizados com sucesso",
                    "updated_data": {
                        "name": name,
                        "email": email,
                        "userType": userType
                    }
                })
        
        # Se chegou aqui, não encontrou o aluno
        return jsonify({"success": False, "message": "Usuário não encontrado"}), 404
        
    except Exception as e:
        import traceback
        print(f"Erro ao editar aluno: {e}")
        print(traceback.format_exc())
        return jsonify({"success": False, "message": f"Erro ao editar aluno: {e}"}), 500


@app.route("/get_attendance_history/<student_id>")
def get_attendance_history(student_id):
    try:
        # Obtém parâmetros de filtro da requisição
        filter_date = request.args.get('date')
        filter_month = request.args.get('month')  # formato: MM/YYYY
        
        # Busca os dados do aluno no Firebase
        student_data = db.child(f"Students/{student_id}").get()
        
        if not student_data:
            return jsonify({"success": False, "message": "Aluno não encontrado"})
        
        # Busca o histórico de presenças do aluno
        history_ref = db.child(f"AttendanceHistory/{student_id}").get()
        history = []
        
        print(f"Tipo de dados do histórico: {type(history_ref)}")
        print(f"Filtro de data: {filter_date}")
        print(f"Filtro de mês: {filter_month}")
        
        # Lista completa para gerar as opções de filtro (sem filtrar)
        all_records = []
        
        if history_ref:
            # Tratamento para diferentes formatos de dados retornados pelo Firebase
            
            # Caso 1: história é um dicionário (mais comum no Firebase)
            if isinstance(history_ref, dict):
                for record_id, record in history_ref.items():
                    try:
                        # Tratamos cada registro individualmente
                        if isinstance(record, dict):
                            # Cria um dicionário com os dados do registro
                            record_data = {
                                "timestamp": record.get("timestamp", ""),
                                "class": record.get("class", ""),
                                "source": record.get("source", ""),
                                "date": record.get("date", "")
                            }
                            
                            # Adiciona à lista completa para opções de filtro
                            all_records.append(record_data)
                            
                            # Aplica o filtro de data se existir
                            if filter_date and record_data["date"] != filter_date:
                                continue
                                
                            # Aplica o filtro de mês se existir
                            if filter_month and record_data["date"]:
                                # A data está no formato DD/MM/YYYY
                                record_date_parts = record_data["date"].split('/')
                                if len(record_date_parts) == 3:
                                    record_month_year = f"{record_date_parts[1]}/{record_date_parts[2]}"
                                    if record_month_year != filter_month:
                                        continue
                            
                            history.append(record_data)
                        elif isinstance(record, str):
                            # Caso o registro seja uma string
                            print(f"Registro em formato string: {record}")
                            # Não adicionamos strings ao aplicar filtros
                            if not filter_date and not filter_month:
                                history.append({
                                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                    "class": "Não especificado",
                                    "source": "Formato desconhecido",
                                    "date": datetime.datetime.now().strftime("%d/%m/%Y")
                                })
                    except Exception as specific_err:
                        print(f"Erro ao processar registro específico: {specific_err}")
                        # Não interrompemos o processamento por causa de um registro
                        continue
            
            # Caso 2: história é uma lista
            elif isinstance(history_ref, list):
                for record in history_ref:
                    try:
                        if isinstance(record, dict):
                            # Cria um dicionário com os dados do registro
                            record_data = {
                                "timestamp": record.get("timestamp", ""),
                                "class": record.get("class", ""),
                                "source": record.get("source", ""),
                                "date": record.get("date", "")
                            }
                            
                            # Adiciona à lista completa para opções de filtro
                            all_records.append(record_data)
                            
                            # Aplica o filtro de data se existir
                            if filter_date and record_data["date"] != filter_date:
                                continue
                                
                            # Aplica o filtro de mês se existir
                            if filter_month and record_data["date"]:
                                # A data está no formato DD/MM/YYYY
                                record_date_parts = record_data["date"].split('/')
                                if len(record_date_parts) == 3:
                                    record_month_year = f"{record_date_parts[1]}/{record_date_parts[2]}"
                                    if record_month_year != filter_month:
                                        continue
                            
                            history.append(record_data)
                        elif isinstance(record, str):
                            # Caso o registro seja uma string
                            print(f"Registro em formato string: {record}")
                            # Não adicionamos strings ao aplicar filtros
                            if not filter_date and not filter_month:
                                history.append({
                                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                    "class": "Não especificado",
                                    "source": "Formato desconhecido",
                                    "date": datetime.datetime.now().strftime("%d/%m/%Y")
                                })
                    except Exception as specific_err:
                        print(f"Erro ao processar registro específico: {specific_err}")
                        continue
            
            # Caso 3: se o history_ref for uma string ou outro tipo não esperado
            else:
                print(f"Formato de dados não esperado: {type(history_ref)}")
                # Não quebra o fluxo, apenas retorna uma lista vazia
            
            # Ordenamos o histórico se houver registros
            if history:
                try:
                    history.sort(key=lambda x: x["timestamp"], reverse=True)
                except Exception as sort_err:
                    print(f"Erro ao ordenar histórico: {sort_err}")
                    # Continua sem ordenar se der erro
        
        # Obter informações para os seletores de filtro usando a lista completa, sem filtros
        unique_dates = []
        for record in all_records:
            date_str = record.get("date", "")
            if date_str and date_str not in unique_dates:
                unique_dates.append(date_str)
        
        # Ordenar datas no formato DD/MM/YYYY
        try:
            unique_dates.sort(key=lambda x: datetime.datetime.strptime(x, "%d/%m/%Y") if "/" in x else datetime.datetime.now())
        except Exception as e:
            print(f"Erro ao ordenar datas: {e}")
            # Mantém a ordem original se houver erro
        
        # Criar uma lista de meses únicos no formato MM/YYYY
        unique_months = set()
        for record in all_records:
            date_str = record.get("date", "")
            if date_str and "/" in date_str:
                try:
                    parts = date_str.split('/')
                    if len(parts) == 3:
                        unique_months.add(f"{parts[1]}/{parts[2]}")
                except Exception as e:
                    print(f"Erro ao processar mês: {e}")
        
        # Converter para lista e ordenar
        unique_months = list(unique_months)
        try:
            unique_months.sort(key=lambda x: datetime.datetime.strptime(x, "%m/%Y") if "/" in x else datetime.datetime.now())
        except Exception as e:
            print(f"Erro ao ordenar meses: {e}")
            # Mantém a ordem original do set se houver erro
        
        print(f"Opções de datas disponíveis: {unique_dates}")
        print(f"Opções de meses disponíveis: {unique_months}")
        
        return jsonify({
            "success": True, 
            "history": history,
            "filter_options": {
                "dates": unique_dates,
                "months": unique_months
            }
        })
    except Exception as e:
        print(f"Erro ao buscar histórico: {e}")
        import traceback
        print(traceback.format_exc())  # Imprime o stack trace completo
        return jsonify({"success": False, "message": str(e)})

def register_attendance(student_id, student_name, class_name, source):
    """
    Função auxiliar para registrar presença com detalhes
    """
    try:
        # Obtém o timestamp atual
        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        date = now.strftime("%d/%m/%Y")
        
        print(f"Tentando registrar presença para aluno {student_name} (ID: {student_id}) na disciplina {class_name}")
        
        # Cria o registro de presença
        attendance_record = {
            "timestamp": timestamp,
            "date": date,
            "class": class_name,
            "source": source,
            "student_name": student_name
        }
        
        print(f"Dados do registro: {attendance_record}")
        
        # Adiciona o registro ao histórico
        history_ref = db.child(f"AttendanceHistory/{student_id}")
        new_ref = history_ref.push(attendance_record)
        
        if new_ref:
            print(f"Presença registrada com sucesso! ID do registro: {new_ref.key}")
            return True
        else:
            print("Erro: Falha ao criar referência no Firebase")
            return False
            
    except Exception as e:
        print(f"Erro ao registrar presença: {e}")
        import traceback
        print(traceback.format_exc())  # Imprime o stack trace completo
        return False

# Nova definição da rota
@app.route("/reupload_photo_form/<student_id>/<name>")
def reupload_photo_form_corrected(student_id, name):
    """
    Exibe o formulário com webcam para recadastro de foto
    """
    try:
        return render_template("reupload_photo.html", student_id=student_id, name=name)
    except Exception as e:
        print(f"Erro ao exibir formulário de recadastro: {e}")
        return str(e), 500

@app.route("/recapture/<student_id>", methods=["POST"])
def recapture(student_id):
    """
    Captura uma nova imagem da webcam e atualiza os embeddings do aluno
    """
    video = None  # Inicializa a variável video como None
    try:
        # Inicializa a câmera
        video = cv2.VideoCapture(0)
        if not video.isOpened():
            print("Erro: Não foi possível abrir a câmera")
            return jsonify({"success": False, "message": "Erro ao abrir câmera. Verifique se outro aplicativo está usando a webcam."}), 500
        
        # Configura a câmera para melhor desempenho
        video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Pequena espera para a câmera inicializar corretamente
        import time
        time.sleep(0.5)
        
        # Tenta capturar vários frames para garantir uma boa imagem
        frames = []
        max_attempts = 5
        
        for i in range(max_attempts):
            ret, frame = video.read()
            if ret and frame is not None and not frame.size == 0:
                frames.append(frame)
                print(f"Frame {i+1} capturado com sucesso")
            else:
                print(f"Tentativa {i+1}: Falha ao capturar frame")
            
            # Pequena pausa entre capturas
            time.sleep(0.1)
        
        # Libera a câmera imediatamente após capturar os frames
        video.release()
        video = None
        
        if not frames:
            print("Erro: Nenhum frame capturado após várias tentativas")
            return jsonify({"success": False, "message": "Não foi possível capturar imagem da webcam após várias tentativas. Verifique sua câmera."}), 500
        
        # Usa o último frame capturado com sucesso
        frame = frames[-1]
        
        # Salva a imagem com o nome do ID do aluno
        filename = f"{student_id}.png"
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        success = cv2.imwrite(file_path, frame)
        
        if not success:
            print(f"Erro ao salvar imagem em {file_path}")
            return jsonify({"success": False, "message": "Erro ao salvar a imagem capturada"}), 500
        
        print(f"Imagem salva com sucesso em {file_path}")
        
        # Lê a imagem salva para confirmar
        image = cv2.imread(file_path)
        if image is None:
            print(f"Erro ao ler a imagem salva de {file_path}")
            return jsonify({"success": False, "message": "Erro ao processar a imagem após salvar"}), 400

        # Detecta faces na imagem
        faces = detect_faces(image)
        if not faces:
            print("Nenhuma face detectada na imagem capturada")
            return jsonify({"success": False, "message": "Nenhum rosto detectado na imagem. Por favor, olhe diretamente para a câmera e tente novamente."}), 400

        print(f"Detectadas {len(faces)} faces na imagem")
        
        # Processa a primeira face detectada
        face = faces[0]
        aligned_face = align_face(image, face)
        embedding_result, spoofing_info = extract_features(aligned_face, check_spoofing=False)

        if not embedding_result:
            print("Falha ao extrair características faciais")
            return jsonify({"success": False, "message": "Erro ao extrair características do rosto. Tente novamente com melhor iluminação."}), 400

        print("Características faciais extraídas com sucesso")
        
        # Atualiza os embeddings no banco de dados
        students_data = db.child("Students").get()
        student_updated = False
        
        if isinstance(students_data, list):
            if int(student_id) < len(students_data):
                student = students_data[int(student_id)]
                if student:
                    student["embeddings"] = embedding_result
                    db.child(f"Students/{student_id}").set(student)
                    student_updated = True
                    print(f"Embeddings atualizados para o estudante ID {student_id} (lista)")
        elif isinstance(students_data, dict):
            if student_id in students_data:
                student = students_data[student_id]
                if student:
                    student["embeddings"] = embedding_result
                    db.child(f"Students/{student_id}").set(student)
                    student_updated = True
                    print(f"Embeddings atualizados para o estudante ID {student_id} (dicionário)")
        
        if not student_updated:
            print(f"Aluno ID {student_id} não encontrado no banco de dados")
            return jsonify({"success": False, "message": "Aluno não encontrado no banco de dados"}), 404

        # Faz o upload da imagem para o Google Cloud Storage
        try:
            if bucket is not None:
                # Define o caminho no Google Cloud Storage
                cloud_path = f"static/images/{filename}"
                blob = bucket.blob(cloud_path)
                blob.upload_from_filename(file_path)
                print(f"Imagem {filename} enviada com sucesso para o Google Cloud Storage em {cloud_path}")
            else:
                print("Bucket de armazenamento não disponível, usando apenas armazenamento local")
        except Exception as storage_error:
            print(f"Erro específico do Google Cloud Storage: {storage_error}")
            print("Usando imagem local apesar do erro de upload para o Cloud")
            # Continuamos mesmo se o upload falhar, pois a imagem já está salva localmente

        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        
        return jsonify({
            "success": True,
            "message": "Foto recadastrada com sucesso",
            "image_url": url_for("static", filename=f"images/{filename}", v=timestamp)
        })
    except Exception as e:
        print(f"Erro ao recadastrar foto: {e}")
        import traceback
        print(traceback.format_exc())
        return jsonify({"success": False, "message": f"Erro ao recadastrar foto: {e}"}), 500
    finally:
        # Garante que a câmera seja liberada mesmo se ocorrer um erro
        if video is not None:
            video.release()
            print("Câmera liberada com sucesso")

@app.route("/list_cloud_files")
def list_cloud_files():
    """
    Rota temporária para listar arquivos no Google Cloud Storage
    """
    try:
        if bucket is None:
            return jsonify({"success": False, "message": "Bucket do Google Cloud Storage não inicializado"})
        
        # Lista todos os blobs (arquivos) no bucket
        blobs = list(bucket.list_blobs())
        
        # Extrai informações úteis
        files_info = []
        for blob in blobs:
            files_info.append({
                "name": blob.name,
                "size": blob.size,
                "updated": blob.updated.isoformat() if blob.updated else None,
                "content_type": blob.content_type,
                "public_url": blob.public_url if hasattr(blob, 'public_url') else None
            })
        
        return jsonify({
            "success": True,
            "total_files": len(files_info),
            "files": files_info
        })
    except Exception as e:
        print(f"Erro ao listar arquivos no Google Cloud Storage: {e}")
        import traceback
        print(traceback.format_exc())
        return jsonify({"success": False, "message": f"Erro ao listar arquivos: {str(e)}"})

# Função auxiliar para garantir a existência de diretórios no Google Cloud
def create_cloud_directories():
    """
    Cria a estrutura de diretórios necessária no Google Cloud Storage
    """
    try:
        if bucket is None:
            print("Bucket do Google Cloud Storage não inicializado, pulando criação de diretórios")
            return
        
        # No Google Cloud Storage, os diretórios são simulados por prefixos
        # Criamos "arquivos vazios" com nomes terminados em '/' para simular diretórios
        directories = [
            "static/",
            "static/images/",
            "static/recognized/"
        ]
        
        for dir_path in directories:
            blob = bucket.blob(dir_path)
            if not blob.exists():
                # Cria um arquivo vazio para simular um diretório
                blob.upload_from_string('')
                print(f"Diretório {dir_path} criado no Google Cloud Storage")
    except Exception as e:
        print(f"Erro ao criar diretórios no Google Cloud Storage: {e}")
        import traceback
        print(traceback.format_exc())

# Chamar a função de criação de diretórios na inicialização
if bucket is not None:
    create_cloud_directories()
    print("Verificação de diretórios no Google Cloud Storage concluída")

@app.route("/migrate_cloud_files")
def migrate_cloud_files():
    """
    Rota temporária para migrar arquivos da raiz para a estrutura de diretórios correta
    """
    try:
        if bucket is None:
            return jsonify({"success": False, "message": "Bucket do Google Cloud Storage não inicializado"})
        
        # Lista todos os blobs (arquivos) no bucket
        blobs = list(bucket.list_blobs())
        
        # Identifica arquivos de imagem na raiz (*.png) e os move para static/images/
        migrated = []
        errors = []
        
        for blob in blobs:
            # Verifica se é um arquivo PNG na raiz
            if blob.name.endswith('.png') and '/' not in blob.name:
                try:
                    # Nome original (ex: "5.png")
                    old_name = blob.name
                    
                    # Novo nome (ex: "static/images/5.png")
                    new_name = f"static/images/{old_name}"
                    
                    # Verifica se o arquivo já existe no destino
                    destination_blob = bucket.blob(new_name)
                    if destination_blob.exists():
                        print(f"Arquivo {new_name} já existe no destino. Ignorando.")
                        continue
                    
                    # Faz uma cópia do blob
                    bucket.copy_blob(blob, bucket, new_name)
                    print(f"Arquivo {old_name} copiado para {new_name}")
                    
                    # Registra sucesso
                    migrated.append({
                        "from": old_name,
                        "to": new_name
                    })
                    
                    # Para segurança, não vamos excluir o arquivo original neste momento
                    # Se quiser excluir, descomente a linha abaixo
                    # blob.delete()
                    # print(f"Arquivo original {old_name} excluído")
                    
                except Exception as copy_error:
                    error_msg = f"Erro ao migrar {blob.name}: {str(copy_error)}"
                    print(error_msg)
                    errors.append(error_msg)
        
        return jsonify({
            "success": True,
            "migrated_files": migrated,
            "errors": errors,
            "total_migrated": len(migrated),
            "total_errors": len(errors)
        })
    except Exception as e:
        print(f"Erro ao migrar arquivos no Google Cloud Storage: {e}")
        import traceback
        print(traceback.format_exc())
        return jsonify({"success": False, "message": f"Erro ao migrar arquivos: {str(e)}"})

@app.route("/check_image/<filename>")
def check_image(filename):
    """
    Verifica se uma imagem existe e retorna uma URL assinada para acesso direto
    """
    try:
        print(f"Solicitação de imagem para o ID/arquivo: {filename}")
        
        # Remove qualquer extensão existente para garantir consistência
        if "." in filename:
            filename = filename.split(".")[0]
            
        # ID numérico puro para garantir consistência
        filename_with_ext = f"{filename}.png"
        
        # Tenta obter uma URL assinada do Google Cloud Storage
        if bucket is not None:
            # Primeiro tenta no caminho preferencial (static/images)
            cloud_path = f"static/images/{filename_with_ext}"
            print(f"Tentando primeiro caminho: {cloud_path}")
            signed_url = get_signed_url(cloud_path)
            
            # Se não encontrou, tenta diretamente na raiz
            if signed_url is None:
                print(f"Não encontrado no primeiro caminho, tentando raiz: {filename_with_ext}")
                signed_url = get_signed_url(filename_with_ext)
            
            if signed_url is not None:
                print(f"✅ URL assinada gerada com sucesso para ID {filename}: {signed_url}")
                return jsonify({
                    "success": True,
                    "message": "URL assinada obtida com sucesso",
                    "image_url": signed_url
                })
            else:
                # Se não encontrou a imagem no Google Cloud, retorna a imagem padrão
                default_image = url_for("static", filename="recognized/recognized.png", _external=True)
                print(f"❌ Imagem não encontrada para ID {filename}, usando imagem padrão: {default_image}")
                return jsonify({
                    "success": False,
                    "message": f"Imagem não encontrada para ID {filename}",
                    "image_url": default_image
                })
        else:
            # Se não tem acesso ao bucket, retorna uma URL local
            default_image = url_for("static", filename="recognized/recognized.png", _external=True)
            print(f"❌ Bucket não disponível, usando imagem padrão para ID {filename}: {default_image}")
            return jsonify({
                "success": False,
                "message": "Bucket do Google Cloud Storage não disponível",
                "image_url": default_image
            })
    except Exception as e:
        print(f"❌ Erro em check_image para ID {filename}: {e}")
        import traceback
        print(traceback.format_exc())
        default_image = url_for("static", filename="recognized/recognized.png", _external=True)
        return jsonify({
            "success": False,
            "message": f"Erro ao verificar imagem: {str(e)}",
            "image_url": default_image
        })

@app.route('/storage_diagnostics')
def storage_diagnostics():
    """
    Rota para a página de diagnóstico do armazenamento em nuvem.
    Esta página permite verificar a conexão com o Google Cloud Storage
    e visualizar/gerenciar os arquivos armazenados.
    """
    # Verificar se o bucket está inicializado
    connection_status = {
        "connected": False,
        "bucket_name": ""
    }
    
    try:
        if bucket:
            connection_status["connected"] = True
            connection_status["bucket_name"] = bucket.name
    except Exception as e:
        print(f"Erro ao verificar status do bucket: {str(e)}")
    
    return render_template('storage_diagnostics.html', connection_status=connection_status)

@app.route('/api/cloud_files')
def api_cloud_files():
    """
    API que retorna informações sobre todos os arquivos no Google Cloud Storage.
    Suporta filtragem por extensão e diretório via parâmetros de query.
    Também oferece navegação em subpastas.
    """
    if not bucket:
        return jsonify({
            "success": False,
            "message": "Bucket não inicializado. Verifique suas credenciais."
        })
    
    # Obter parâmetros de filtragem
    extension = request.args.get('extension', '')
    path = request.args.get('path', '').strip()
    
    try:
        # Listar todos os blobs no bucket
        blobs = list(bucket.list_blobs(prefix=path))
        
        # Extrair pastas e arquivos
        files_info = []
        folders = set()
        
        for blob in blobs:
            # Ignorar o próprio diretório atual
            if blob.name == path or (path and blob.name == path + '/'):
                continue
                
            # Remover o prefixo do caminho atual para obter o caminho relativo
            relative_path = blob.name
            if path and blob.name.startswith(path + '/'):
                relative_path = blob.name[len(path) + 1:]
            elif path and blob.name.startswith(path):
                relative_path = blob.name[len(path):]
            
            # Se for um caminho com barras além do prefixo, é um diretório ou arquivo em subdiretório
            if '/' in relative_path:
                # Extrair o nome da primeira pasta no caminho relativo
                folder_name = relative_path.split('/')[0]
                if folder_name:
                    folders.add(folder_name)
            # Se não tiver barras adicionais, é um arquivo no diretório atual
            else:
                # Aplicar filtros se especificados
                if extension and not blob.name.endswith(extension):
                    continue
                
                # Obter informações básicas do arquivo
                content_type = blob.content_type or guess_type(blob.name)[0] or 'application/octet-stream'
                is_image = content_type and content_type.startswith('image/')
                
                try:
                    # Gerar URL assinada apenas para imagens
                    url = None
                    if is_image:
                        url = get_signed_url(blob.name)
                except Exception as e:
                    print(f"Erro ao gerar URL para {blob.name}: {str(e)}")
                    url = None
                
                # Adicionar informações do arquivo à lista
                files_info.append({
                    "name": blob.name,
                    "size": blob.size,
                    "updated": blob.updated.isoformat() if blob.updated else None,
                    "content_type": content_type,
                    "is_image": is_image,
                    "url": url,
                    "public_url": blob.public_url
                })
        
        return jsonify({
            "success": True,
            "files": files_info,
            "folders": sorted(list(folders)),
            "current_path": path,
            "total_files": len(files_info),
            "total_folders": len(folders)
        })
        
    except Exception as e:
        error_details = traceback.format_exc()
        print(f"Erro ao listar arquivos: {str(e)}\n{error_details}")
        return jsonify({
            "success": False,
            "message": f"Erro ao listar arquivos: {str(e)}",
            "error_details": error_details
        })

@app.route('/api/download_file/<path:file_path>')
def download_cloud_file(file_path):
    """
    Endpoint para download de arquivos do Google Cloud Storage.
    Busca o arquivo pelo caminho especificado e o envia como uma resposta para download.
    """
    # Decodificar o caminho do arquivo, caso esteja codificado em URL
    file_path = unquote(file_path)
    
    # Corrigir barras caso necessário (Windows vs Linux)
    file_path = file_path.replace('\\', '/')
    
    print(f"Tentando baixar arquivo: {file_path}")
    
    if not bucket:
        return jsonify({
            "success": False,
            "message": "Bucket não inicializado. Verifique suas credenciais."
        }), 500
    
    try:
        # Verificar se o arquivo existe
        blob = bucket.blob(file_path)
        if not blob.exists():
            # Tenta adicionar extensão se não foi especificada
            if '.' not in os.path.basename(file_path):
                file_path_with_ext = file_path + '.png'  # Tenta com extensão .png
                blob = bucket.blob(file_path_with_ext)
                if blob.exists():
                    file_path = file_path_with_ext
                else:
                    return jsonify({
                        "success": False,
                        "message": f"Arquivo não encontrado: {file_path}"
                    }), 404
            else:
                return jsonify({
                    "success": False,
                    "message": f"Arquivo não encontrado: {file_path}"
                }), 404
        
        # Obter informações do arquivo
        file_name = os.path.basename(file_path)
        content_type = blob.content_type or guess_type(file_path)[0] or 'application/octet-stream'
        
        # Fazer o download em memória
        file_data = BytesIO()
        blob.download_to_file(file_data)
        file_data.seek(0)
        
        # Configurar a resposta para download
        response = make_response(file_data.getvalue())
        response.headers['Content-Disposition'] = f'attachment; filename="{file_name}"'
        response.headers['Content-Type'] = content_type
        
        return response
        
    except Exception as e:
        error_details = traceback.format_exc()
        print(f"Erro ao fazer download do arquivo: {str(e)}\n{error_details}")
        return jsonify({
            "success": False,
            "message": f"Erro ao fazer download do arquivo: {str(e)}",
            "error_details": error_details
        }), 500

@app.route('/api/test_cloud_file/<path:file_path>')
def test_cloud_file(file_path):
    """
    Endpoint para testar acesso a um arquivo específico no Google Cloud Storage
    """
    try:
        # Normaliza o caminho substituindo backslashes por forward slashes
        file_path = file_path.replace("\\", "/")
                
        # Verifica se o bucket está inicializado
        if bucket is None:
            return jsonify({
                "success": False,
                "message": "Bucket do Google Cloud Storage não inicializado"
            })
        
        # Cria o blob e verifica se existe
        blob = bucket.blob(file_path)
        
        if not blob.exists():
            return jsonify({
                "success": False,
                "message": f"Arquivo {file_path} não encontrado no bucket"
            })
        
        # Gera uma URL assinada para o arquivo
        signed_url = get_signed_url(file_path)
        
        if not signed_url:
            return jsonify({
                "success": False,
                "message": "Não foi possível gerar URL assinada"
            })
        
        # Tenta baixar o arquivo para verificar o acesso completo
        try:
            import requests
            response = requests.head(signed_url)
            if response.status_code == 200:
                download_success = True
                download_message = "Teste de acesso bem-sucedido"
            else:
                download_success = False
                download_message = f"Erro ao acessar URL assinada: {response.status_code} {response.reason}"
        except Exception as download_err:
            download_success = False
            download_message = f"Erro ao testar download: {str(download_err)}"
        
        return jsonify({
            "success": True,
            "file_exists": True,
            "filename": os.path.basename(file_path),
            "path": file_path,
            "size": blob.size,
            "updated": blob.updated.isoformat() if hasattr(blob, 'updated') else None,
            "content_type": blob.content_type,
            "signed_url": signed_url,
            "download_test_success": download_success,
            "download_test_message": download_message
        })
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Erro ao testar arquivo: {str(e)}\n{error_details}")
        return jsonify({
            "success": False,
            "message": f"Erro ao testar arquivo: {str(e)}",
            "error_details": error_details
        })

# Removendo a função duplicada get_signed_url

@app.route("/success")
def success():
    try:
        print("Acessando rota /success")
        # Obtém a mensagem de sucesso dos parâmetros da URL ou usa uma mensagem padrão
        message = request.args.get('message', 'A operação foi concluída com sucesso.')
        print(f"Mensagem: {message}")
        return render_template("success.html", message=message)
    except Exception as e:
        print(f"Erro ao renderizar página de sucesso: {e}")
        import traceback
        print(traceback.format_exc())
        return str(e), 500

@app.errorhandler(404)
def page_not_found(e):
    try:
        print("Acessando handler de erro 404")
        return render_template("404.html"), 404
    except Exception as e:
        print(f"Erro ao renderizar página 404: {e}")
        import traceback
        print(traceback.format_exc())
        return str(e), 500

@app.route('/release_camera', methods=['POST'])
def release_camera():
    """Endpoint para liberar os recursos da câmera quando o usuário sair da página"""
    try:
        global user_detection_times, user_modal_triggered, face_cache, recognized_events, attendance_registered
        
        # Obtém o tipo de câmera atual para referência no log
        current_camera = camera_manager.current_camera_type or "nenhuma"
        print(f"Liberando recursos da câmera ({current_camera})")
        
        # Limpa os caches de reconhecimento facial para permitir reconhecimentos na próxima vez
        user_detection_times = {}
        user_modal_triggered = {}
        face_cache = {}
        recognized_events = []
        
        # Verifica se deve limpar o registro de presença
        # Por padrão, limpa ao chamar explicitamente (como no botão "Atualizar Câmera")
        # Não limpa quando o usuário simplesmente navega para outra página
        data = request.get_json(silent=True) or {}
        clear_attendance = data.get('clearAttendance', True)
        reload_cache = data.get('reloadCache', True)
        
        if clear_attendance:
            print("Limpando registro de presença para permitir novos registros")
            attendance_registered = set()
        else:
            print("Mantendo registro de presença")
            
        # Recarrega o cache se solicitado
        if reload_cache:
            print("Recarregando cache de embeddings faciais")
            reload_database_cache()
        
        # Libera os recursos da câmera com timeout para evitar travamentos
        import threading
        
        def release_with_timeout():
            try:
                # Configura um timeout para a liberação de recursos para evitar que fique preso
                result = camera_manager.release()
                print(f"Liberação de recursos da câmera: {'sucesso' if result else 'falha'}")
            except Exception as e:
                print(f"Erro durante liberação com timeout: {e}")
                # Força limpeza de referências mesmo em caso de erro
                camera_manager.local_camera = None
                camera_manager.ip_camera = None
                camera_manager.current_camera = None
                camera_manager.current_camera_type = None
        
        # Define timeout para 3 segundos
        release_thread = threading.Thread(target=release_with_timeout)
        release_thread.daemon = True
        release_thread.start()
        release_thread.join(timeout=3)
        
        # Se o thread ainda estiver ativo após o timeout, forçamos limpeza das referências
        if release_thread.is_alive():
            print("AVISO: Timeout na liberação de recursos da câmera. Forçando limpeza de referências.")
            camera_manager.local_camera = None
            camera_manager.ip_camera = None
            camera_manager.current_camera = None
            camera_manager.current_camera_type = None
        
        return jsonify({"success": True, "message": f"Recursos da câmera ({current_camera}) liberados com sucesso"})
    except Exception as e:
        print(f"Erro ao liberar recursos da câmera: {e}")
        # Tenta limpeza forçada em caso de exceção
        try:
            camera_manager.local_camera = None
            camera_manager.ip_camera = None
            camera_manager.current_camera = None
            camera_manager.current_camera_type = None
        except:
            pass
        return jsonify({"success": False, "message": str(e)}), 500

@app.before_request
def check_camera_routes():
    """Verifica se a requisição é para uma rota de câmera e inicializa se necessário"""
    # Lista de rotas que usam a câmera
    camera_routes = ['/real_time', '/video_feed_real_time']
    
    # Se estiver saindo de uma rota de câmera para uma não relacionada à câmera
    if request.path not in camera_routes and request.referrer:
        # Verifica se a página anterior era uma das rotas de câmera
        for route in camera_routes:
            if route in request.referrer and request.path != '/switch_camera' and request.path != '/release_camera':
                # Não vamos liberar a câmera aqui para evitar liberação prematura
                # A liberação principal será feita pelo endpoint /release_camera
                print(f"Navegando de {request.referrer} para {request.path}")
                break
    
    # Se estiver entrando em uma rota de câmera, verifica se o gerenciador está em um estado válido
    if request.path in camera_routes:
        # Verifica se o gerenciador de câmera está em um estado válido
        if camera_manager.current_camera is None or camera_manager.current_camera_type is None:
            print("Gerenciador de câmera em estado inválido. Reinicializando...")
            # Garante que todas as possíveis câmeras sejam liberadas
            camera_manager.release()
            # Reinicializa com a câmera local
            camera_manager.initialize_local_camera()
            camera_manager.current_camera = camera_manager.local_camera
            camera_manager.current_camera_type = "local"
            camera_manager.consecutive_errors = 0

@app.route('/set_zoom_level', methods=['POST']) # Rota RENOMEADA
def set_zoom_level_route(): # Função RENOMEADA
    global global_zoom_factor # Usar a variável global renomeada
    data = request.get_json()
    if data and 'zoom_factor' in data:
        try:
            new_factor = float(data['zoom_factor'])
            if new_factor >= 1.0:
                global_zoom_factor = new_factor
                print(f"Fator de zoom global definido para: {global_zoom_factor}")
                return jsonify({"success": True, "zoom_factor": global_zoom_factor})
            else:
                global_zoom_factor = 1.0 # Resetar para sem zoom se o fator for inválido
                print(f"Fator de zoom inválido recebido, resetando para: {global_zoom_factor}")
                return jsonify({"success": False, "message": "Fator de zoom deve ser >= 1.0", "zoom_factor": global_zoom_factor}), 400
        except ValueError:
            return jsonify({"success": False, "message": "Fator de zoom inválido, deve ser um número."}), 400
    return jsonify({"success": False, "message": "Dados inválidos, 'zoom_factor' esperado."}), 400

@app.route('/toggle_zoom', methods=['POST'])
def toggle_zoom_route():
    global zoom_active
    data = request.get_json()
    if data and 'zoomed' in data:
        zoom_active = bool(data['zoomed'])
        print(f"Zoom active set to: {zoom_active}")
        return jsonify({"success": True, "zoom_active": zoom_active})
    return jsonify({"success": False, "message": "Invalid data"}), 400

@app.route('/set_thresholds', methods=['POST'])
def set_thresholds():
    """Endpoint para configurar os thresholds de reconhecimento"""
    global global_threshold_zoom, global_threshold_normal
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "message": "Dados inválidos"}), 400
            
        zoom_threshold = data.get('zoom_threshold')
        normal_threshold = data.get('normal_threshold')
        
        if zoom_threshold is not None:
            zoom_threshold = float(zoom_threshold)
            if 0.5 <= zoom_threshold <= 0.9:
                global_threshold_zoom = zoom_threshold
            else:
                return jsonify({"success": False, "message": "Threshold de zoom deve estar entre 0.5 e 0.9"}), 400
                
        if normal_threshold is not None:
            normal_threshold = float(normal_threshold)
            if 0.5 <= normal_threshold <= 0.9:
                global_threshold_normal = normal_threshold
            else:
                return jsonify({"success": False, "message": "Threshold normal deve estar entre 0.5 e 0.9"}), 400
        
        return jsonify({
            "success": True,
            "message": "Thresholds atualizados com sucesso",
            "current_thresholds": {
                "zoom": global_threshold_zoom,
                "normal": global_threshold_normal
            }
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

def get_tracking_key(face):
    """Gera uma chave única para tracking baseada na posição da face"""
    x, y, w, h = face
    # Quantiza a posição para criar uma chave mais estável
    return (int(x/10), int(y/10), int(w/10), int(h/10))

def is_same_face(face1, face2, threshold=30):
    """Verifica se duas faces são provavelmente a mesma baseado na posição"""
    x1, y1, w1, h1 = face1
    x2, y2, w2, h2 = face2
    
    # Calcula a distância entre os centros das faces
    center1 = (x1 + w1/2, y1 + h1/2)
    center2 = (x2 + w2/2, y2 + h2/2)
    distance = ((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)**0.5
    
    # Verifica se a diferença de tamanho é aceitável
    size_diff = abs(w1*h1 - w2*h2) / (w1*h1)
    
    return distance < threshold and size_diff < 0.3

# NOVO: Endpoint para ativar/desativar pré-processamento com zoom
@app.route('/set_preprocess_with_zoom', methods=['POST'])
def set_preprocess_with_zoom():
    global global_preprocess_with_zoom
    try:
        data = request.get_json()
        if data and 'enabled' in data:
            global_preprocess_with_zoom = bool(data['enabled'])
            print(f"Pré-processamento com zoom {'ativado' if global_preprocess_with_zoom else 'desativado'} pelo frontend.")
            return jsonify({"success": True, "enabled": global_preprocess_with_zoom})
        return jsonify({"success": False, "message": "Parâmetro 'enabled' não fornecido."}), 400
    except Exception as e:
        print(f"Erro ao definir flag de pré-processamento: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

# NOVO: Endpoint para alterar thresholds via frontend
@app.route('/set_thresholds_real_time', methods=['POST'])
def set_thresholds_real_time():
    global global_threshold_zoom, global_threshold_normal
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "message": "Dados inválidos"}), 400
        zoom_threshold = data.get('zoom_threshold')
        normal_threshold = data.get('normal_threshold')
        changed = False
        if zoom_threshold is not None:
            zoom_threshold = float(zoom_threshold)
            if 0.5 <= zoom_threshold <= 0.9:
                global_threshold_zoom = zoom_threshold
                changed = True
            else:
                return jsonify({"success": False, "message": "Threshold de zoom deve estar entre 0.5 e 0.9"}), 400
        if normal_threshold is not None:
            normal_threshold = float(normal_threshold)
            if 0.5 <= normal_threshold <= 0.9:
                global_threshold_normal = normal_threshold
                changed = True
            else:
                return jsonify({"success": False, "message": "Threshold normal deve estar entre 0.5 e 0.9"}), 400
        if changed:
            print(f"Thresholds atualizados: zoom={global_threshold_zoom}, normal={global_threshold_normal}")
        return jsonify({
            "success": True,
            "message": "Thresholds atualizados com sucesso",
            "current_thresholds": {
                "zoom": global_threshold_zoom,
                "normal": global_threshold_normal
            }
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)