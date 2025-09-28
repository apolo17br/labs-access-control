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
from detection.face_matching import extract_features, match_face, match_face_with_score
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
import uuid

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

# NOVO: Controle de estado de detecção para reconhecimento múltiplo
user_detection_state = {}  # Rastreia se o usuário está sendo detectado atualmente
user_last_detection_time = {}  # Último tempo de detecção
DETECTION_TIMEOUT = 2.0  # Tempo em segundos para considerar que a detecção foi perdida

# NOVO: Configuração para salvamento de capturas do monitoramento em tempo real
CAPTURES_BASE_DIR = "data/capturas"  # Pasta base para capturas do monitoramento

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

        # Get the uploaded image file
        uploaded_file = request.files.get('file')
        if not uploaded_file or uploaded_file.filename == '':
            flash("Erro: Nenhuma imagem foi enviada.", "error")
            return redirect(url_for("add_info"))

        # Carrega os dados dos alunos do Firebase para gerar ID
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
        fileName = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        # Garante que o diretório existe
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

        # Salva o arquivo
        uploaded_file.save(fileName)

        # Verifica se o arquivo foi salvo corretamente
        if not os.path.exists(fileName):
            flash("Erro: Falha ao salvar a imagem.", "error")
            return redirect(url_for("add_info"))

        data = cv2.imread(fileName)
        if data is None:
            flash("Erro: Falha ao processar a imagem enviada.", "error")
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
            "embeddings": embedding  # O embedding já é uma lista, não precisa acessar o índice 0
        }

        # Salva os dados do aluno
        db.child(f"Students/{studentId}").set(student_data)
        
        # Faz upload da imagem para o Firebase Storage
        upload_error, upload_message = upload_database(filename)
        if upload_error:
            print(f"Erro no upload da imagem: {upload_message}")
            # Continua mesmo com erro de upload, pois a imagem já está salva localmente
        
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

def match_with_database(img, database, threshold=None):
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
        
        # Define o threshold: usa o passado como parâmetro ou o global baseado no zoom
        if threshold is None:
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
                    
                    # Tenta encontrar uma correspondência com score
                    match_result, similarity_score = match_face_with_score(embedding, database, threshold=threshold)
                    print(f"Resultado da correspondência: {match_result}, Score: {similarity_score}")
                    
                    if match_result:
                        match = match_result
                        return f"Match found: {match}:{similarity_score}"
                else:
                    print("Falha ao extrair características faciais")
            except Exception as e:
                print(f"Erro ao processar face {face_idx}: {e}")
                import traceback
                print(traceback.format_exc())
        
        # Se chegou aqui, é porque não encontrou correspondência para nenhuma face
        return "No match found:0.0"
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
    
    # Permite múltiplos registros do mesmo usuário - removido o bloqueio
    # session_recognized = set(attendance_registered)  # REMOVIDO: permite múltiplos registros
    
    # Verifica se a câmera está disponível
    if camera_manager.current_camera is None or camera_manager.current_camera_type is None:
        print("Câmera não disponível - retornando frame em branco")
        # Retorna um frame em branco em vez de tentar inicializar
        blank_frame = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(blank_frame, "Câmera não disponível", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        _, buffer = cv2.imencode(".jpg", blank_frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        return
    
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

            # NOVO: Verifica se alguma detecção foi perdida (timeout)
            users_to_remove = []
            for user, last_time in user_last_detection_time.items():
                time_diff = current_time - last_time
                if time_diff > DETECTION_TIMEOUT:
                    # Detecção perdida - marca como não detectado
                    if user in user_detection_state and user_detection_state[user]:
                        user_detection_state[user] = False
                        print(f"🔍 TIMEOUT: Detecção perdida para {user} após {time_diff:.2f}s - pode ser detectado novamente")
                    users_to_remove.append(user)
            
            # Remove usuários que não foram detectados há muito tempo
            for user in users_to_remove:
                if user in user_last_detection_time:
                    del user_last_detection_time[user]

            # --- Aplicar Zoom ---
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
                            frame = cv2.resize(cropped_frame, (w, h), interpolation=cv2.INTER_LINEAR)
                        else:
                            print("Aviso: Corte do zoom resultou em frame vazio. Usando frame original.")
                    else:
                        print("Aviso: Frame inválido para aplicar zoom (dimensões 0).")
                except Exception as e_zoom:
                    print(f"Erro ao aplicar zoom: {e_zoom}")
            
            # --- Aplicar Pré-processamento (independente do zoom) ---
            if global_preprocess_with_zoom:
                try:
                    frame = preprocess_frame(frame, apply_sharpen=True)
                except Exception as e_preprocess:
                    print(f"Erro ao aplicar pré-processamento: {e_preprocess}")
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
            cv2.putText(stats_frame, f"Camera: {(camera_manager.current_camera_type or 'NONE').upper()}", (10, y_offset + 50), 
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
                    
                    # Lógica para disparar o modal de reconhecimento baseada no estado de detecção
                    if is_match and label != "Desconhecido":
                        # Atualiza o tempo da última detecção
                        user_last_detection_time[label] = current_time
                        
                        # Verifica se é uma nova detecção (usuário não estava sendo detectado antes)
                        # OU se passou tempo suficiente desde a última detecção (permite múltiplos registros)
                        should_register = False
                        if label not in user_detection_state or not user_detection_state[label]:
                            should_register = True
                            print(f"🔍 NOVA DETECÇÃO: {label} - primeira detecção")
                        elif label in user_last_detection_time:
                            time_since_last = current_time - user_last_detection_time[label]
                            if time_since_last > DETECTION_TIMEOUT:
                                should_register = True
                                print(f"🔍 RE-DETECÇÃO: {label} - passou {time_since_last:.2f}s desde última detecção")
                        
                        if should_register:
                            # Nova detecção - registra presença
                            user_detection_state[label] = True
                            print(f"🔍 REGISTRANDO: {label} - registrando presença")
                            print(f"🔍 REGISTRANDO: Estado anterior: {user_detection_state.get(label, 'não existia')}")
                            recognized_events.append({"user": label, "timestamp": current_time})
                            
                            # NOVO: Salva captura do usuário reconhecido (frame original sem bounding box)
                            capture_info = None
                            try:
                                import datetime
                                capture_timestamp = datetime.datetime.now()
                                # Usa o frame original (antes de desenhar bounding boxes) para salvar
                                capture_info = save_monitoring_capture(frame, label, capture_timestamp)
                                if capture_info:
                                    print(f"Captura salva com sucesso para {label}: {capture_info['relative_path']}")
                                    print(f"Informações completas da captura: {capture_info}")
                                else:
                                    print(f"Falha ao salvar captura para {label}")
                            except Exception as e:
                                print(f"Erro ao salvar captura para {label}: {e}")
                                import traceback
                                print(traceback.format_exc())
                            
                            # Registra a presença no banco de dados (permite múltiplos registros do mesmo usuário)
                                try:
                                    print(f"🔍 DEBUG: Registrando presença para {label}")
                                    print(f"🔍 DEBUG: Estado atual de detecção: {user_detection_state}")
                                    print(f"🔍 DEBUG: Tempo atual: {current_time}")
                                    print(f"🔍 DEBUG: should_register: {should_register}")
                                    current_students_data = db.child("Students").get()
                                    
                                    if isinstance(current_students_data, list):
                                        for i, studentInfo in enumerate(current_students_data):
                                            if studentInfo and studentInfo.get("name") == label:
                                                classes_info = studentInfo.get("classes", {})
                                                
                                                for lab_code in classes_info:
                                                    current_count = classes_info.get(lab_code, 0)
                                                    print(f"🔍 INCREMENTANDO: Presença em {lab_code} de {current_count} para {current_count + 1}")
                                                    db.child(f"Students/{i}/classes/{lab_code}").set(current_count + 1)
                                                    print(f"🔍 CHAMANDO REGISTER_ATTENDANCE: {str(i)}, {label}, {lab_code}")
                                                    register_attendance(str(i), label, lab_code, "Monitoramento em Tempo Real")
                                                
                                            # Adiciona ao conjunto global (mantido para compatibilidade)
                                                attendance_registered.add(label)
                                                break
                                    
                                    elif isinstance(current_students_data, dict):
                                        for student_id, studentInfo in current_students_data.items():
                                            if studentInfo and studentInfo.get("name") == label:
                                                classes_info = studentInfo.get("classes", {})
                                                
                                                for lab_code in classes_info:
                                                    current_count = classes_info.get(lab_code, 0)
                                                    print(f"🔍 INCREMENTANDO: Presença em {lab_code} de {current_count} para {current_count + 1}")
                                                    db.child(f"Students/{student_id}/classes/{lab_code}").set(current_count + 1)
                                                
                                                # Debug: verifica se capture_info está disponível
                                                if capture_info:
                                                    print(f"🔍 REGISTRANDO: Presença com captura para {label} em {lab_code}")
                                                else:
                                                    print(f"🔍 REGISTRANDO: Presença SEM captura para {label} em {lab_code}")
                                                
                                                print(f"🔍 CHAMANDO REGISTER_ATTENDANCE: {str(student_id)}, {label}, {lab_code}")
                                                register_attendance(str(student_id), label, lab_code, "Monitoramento em Tempo Real", capture_info)
                                            
                                            # Adiciona ao conjunto global (mantido para compatibilidade)
                                                attendance_registered.add(label)
                                                break
                                    
                                    print(f"✅ Presença registrada com sucesso para {label}")
                                except Exception as e:
                                    print(f"❌ Erro ao registrar presença para {label}: {e}")
                                import traceback
                                print(traceback.format_exc())
            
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
    # Só inicializa a câmera se ela não estiver ativa
    if camera_manager.current_camera is None or camera_manager.current_camera_type is None:
        print("Inicializando câmera para feed de vídeo em tempo real...")
        try:
            camera_manager.initialize_local_camera()
            camera_manager.current_camera = camera_manager.local_camera
            camera_manager.current_camera_type = "local"
            camera_manager.consecutive_errors = 0
            print("Câmera inicializada com sucesso")
        except Exception as e:
            print(f"Erro ao inicializar câmera: {e}")
    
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
        classes = data.get('classes', [])
        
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
                
                # Processa as classes selecionadas
                if classes:
                    # Cria um dicionário com as classes selecionadas
                    classes_dict = {}
                    for class_code in classes:
                        if class_code:  # Só adiciona se não estiver vazio
                            classes_dict[class_code] = 0  # Inicializa com 0 presenças
                    updated_student["classes"] = classes_dict
                else:
                    # Se nenhuma classe foi selecionada, remove o campo classes
                    if "classes" in updated_student:
                        del updated_student["classes"]
                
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
        filter_type = request.args.get('type')  # 'manual' ou 'automatic'
        punch_control = request.args.get('punch_control') == 'true'
        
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
                                "id": record_id,  # Inclui o ID do registro
                                "timestamp": record.get("timestamp", ""),
                                "class": record.get("class", ""),
                                "source": record.get("source", ""),
                                "date": record.get("date", ""),
                                "is_manual": record.get("is_manual", False),
                                "is_disregarded": record.get("is_disregarded", False),
                                "manual_reason": record.get("manual_reason", ""),
                                "disregard_reason": record.get("disregard_reason", ""),
                                "capture_info": record.get("capture_info", None),  # NOVO: inclui informações de captura
                                # Campos de auditoria
                                "audit_status": record.get("audit_status", "pending"),
                                "audit_result": record.get("audit_result", None),
                                "audit_notes": record.get("audit_notes", None),
                                "audit_timestamp": record.get("audit_timestamp", None),
                                "audit_by": record.get("audit_by", None)
                            }
                            
                            # Debug: verifica se há informações de captura
                            if record.get("capture_info"):
                                print(f"Registro {record_id} tem informações de captura: {record.get('capture_info')}")
                            else:
                                print(f"Registro {record_id} NÃO tem informações de captura")
                                
                                # NOVO: Busca imagem correspondente baseada no nome do usuário e horário
                                # Apenas para registros que NÃO foram inseridos manualmente
                                source = record.get("source", "")
                                if source and "manual" not in source.lower():
                                    student_name = record.get("student_name", "")
                                    timestamp = record.get("timestamp", "")
                                    
                                    if student_name and timestamp:
                                        print(f"Buscando imagem correspondente para {student_name} às {timestamp}")
                                        matching_image = find_matching_capture_image(student_name, timestamp)
                                        
                                        if matching_image:
                                            print(f"✅ Imagem encontrada para {student_name}: {matching_image['filename']}")
                                            # Adiciona as informações da imagem ao registro
                                            record_data["capture_info"] = matching_image
                                        else:
                                            print(f"❌ Nenhuma imagem encontrada para {student_name} às {timestamp}")
                                else:
                                    print(f"Registro manual detectado - não buscando imagem: {source}")
                            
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
                                "date": record.get("date", ""),
                                "capture_info": record.get("capture_info", None),  # NOVO: inclui informações de captura
                                # Campos de auditoria
                                "audit_status": record.get("audit_status", "pending"),
                                "audit_result": record.get("audit_result", None),
                                "audit_notes": record.get("audit_notes", None),
                                "audit_timestamp": record.get("audit_timestamp", None),
                                "audit_by": record.get("audit_by", None)
                            }
                            
                            # NOVO: Busca imagem correspondente se não há capture_info
                            if not record_data["capture_info"]:
                                # Apenas para registros que NÃO foram inseridos manualmente
                                source = record.get("source", "")
                                if source and "manual" not in source.lower():
                                    student_name = record.get("student_name", "")
                                    timestamp = record.get("timestamp", "")
                                    
                                    if student_name and timestamp:
                                        print(f"Buscando imagem correspondente para {student_name} às {timestamp} (formato lista)")
                                        matching_image = find_matching_capture_image(student_name, timestamp)
                                        
                                        if matching_image:
                                            print(f"✅ Imagem encontrada para {student_name}: {matching_image['filename']}")
                                            record_data["capture_info"] = matching_image
                                        else:
                                            print(f"❌ Nenhuma imagem encontrada para {student_name} às {timestamp}")
                                else:
                                    print(f"Registro manual detectado (formato lista) - não buscando imagem: {source}")
                            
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
        
        # Aplica filtro de controle de ponto se solicitado
        if punch_control:
            # Agrupa registros por data
            grouped_by_date = {}
            for record in history:
                date = record.get("date", "")
                if date not in grouped_by_date:
                    grouped_by_date[date] = []
                grouped_by_date[date].append(record)
            
            # Para cada data, pega apenas o primeiro e último registro
            punch_control_history = []
            for date, records in grouped_by_date.items():
                if len(records) > 0:
                    # Ordena por timestamp
                    sorted_records = sorted(records, key=lambda x: x.get("timestamp", ""))
                    
                    # Adiciona o primeiro registro (entrada)
                    first_record = sorted_records[0].copy()
                    first_record["punch_type"] = "entry"
                    punch_control_history.append(first_record)
                    
                    # Se há mais de um registro, adiciona o último (saída)
                    if len(sorted_records) > 1:
                        last_record = sorted_records[-1].copy()
                        last_record["punch_type"] = "exit"
                        punch_control_history.append(last_record)
            
            history = punch_control_history
        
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

def register_attendance(student_id, student_name, class_name, source, capture_info=None):
    """
    Função auxiliar para registrar presença com detalhes
    """
    try:
        # Obtém o timestamp atual
        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        date = now.strftime("%d/%m/%Y")
        
        print(f"🔍 REGISTER_ATTENDANCE: Tentando registrar presença para aluno {student_name} (ID: {student_id}) na disciplina {class_name}")
        print(f"🔍 REGISTER_ATTENDANCE: Source: {source}")
        print(f"🔍 REGISTER_ATTENDANCE: Capture info: {capture_info}")
        
        # Cria o registro de presença
        attendance_record = {
            "timestamp": timestamp,
            "date": date,
            "class": class_name,
            "source": source,
            "student_name": student_name,
            # Campos de auditoria
            "audit_status": "pending",  # pending, audited
            "audit_result": None,  # tp, fp, tn, fn
            "audit_notes": None,
            "audit_timestamp": None,
            "audit_by": None,
            "processing_time": None,
            "recognition_time": None,
            "face_detection_time": None
        }
        
        # Adiciona informações da captura se disponível
        if capture_info:
            print(f"Adicionando informações de captura para {student_name}: {capture_info}")
            attendance_record["capture_info"] = {
                "uuid": capture_info.get("uuid"),
                "filename": capture_info.get("filename"),
                "capture_url": capture_info.get("capture_url"),
                "timestamp": capture_info.get("timestamp"),
                "width": capture_info.get("width"),
                "height": capture_info.get("height")
            }
            print(f"Informações de captura adicionadas: {attendance_record['capture_info']}")
        else:
            print(f"Nenhuma informação de captura disponível para {student_name}")
        
        print(f"Dados do registro: {attendance_record}")
        
        # Adiciona o registro ao histórico
        print(f"🔍 REGISTER_ATTENDANCE: Salvando no Firebase em AttendanceHistory/{student_id}")
        history_ref = db.child(f"AttendanceHistory/{student_id}")
        new_ref = history_ref.push(attendance_record)
        
        if new_ref:
            print(f"✅ REGISTER_ATTENDANCE: Presença registrada com sucesso! ID do registro: {new_ref.key}")
            print(f"🔍 REGISTER_ATTENDANCE: Dados salvos: {attendance_record}")
            
            # Verifica se as informações de captura foram salvas
            if capture_info:
                print(f"Verificando se capture_info foi salvo para {student_id}...")
                # Busca o registro recém-criado para verificar
                saved_record = db.child(f"AttendanceHistory/{student_id}/{new_ref.key}").get()
                if saved_record and saved_record.get("capture_info"):
                    print(f"✅ capture_info salvo com sucesso: {saved_record.get('capture_info')}")
                else:
                    print(f"❌ capture_info NÃO foi salvo corretamente")
            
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
    Recadastra uma nova imagem (via câmera ou upload) e atualiza os embeddings do aluno
    """
    try:
        # Verifica se há um arquivo enviado (upload)
        uploaded_file = request.files.get('file')
        
        if uploaded_file and uploaded_file.filename:
            # Processa upload de arquivo
            print(f"Processando upload de arquivo: {uploaded_file.filename}")
            
            # Salva o arquivo temporariamente
            filename = f"{student_id}.png"
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            uploaded_file.save(file_path)
            
            # Lê a imagem
            image = cv2.imread(file_path)
            if image is None:
                print(f"Erro ao ler a imagem enviada de {file_path}")
                return jsonify({"success": False, "message": "Erro ao processar a imagem enviada"}), 400
                
        else:
            # Processa captura via câmera (método antigo)
            print("Processando captura via câmera")
            video = None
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
                    
            finally:
                # Garante que a câmera seja liberada
                if video is not None:
                    video.release()
                    print("Câmera liberada")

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
        global user_detection_state, user_last_detection_time  # NOVO: limpar variáveis de estado
        
        # Obtém o tipo de câmera atual para referência no log
        current_camera = camera_manager.current_camera_type or "nenhuma"
        print(f"Liberando recursos da câmera ({current_camera})")
        
        # Limpa os caches de reconhecimento facial para permitir reconhecimentos na próxima vez
        user_detection_times = {}
        user_modal_triggered = {}
        face_cache = {}
        recognized_events = []
        user_detection_state = {}  # NOVO: limpar estado de detecção
        user_last_detection_time = {}  # NOVO: limpar tempos de detecção
        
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
        import time
        
        def release_with_timeout():
            try:
                # Força liberação imediata de todas as câmeras
                print("Iniciando liberação forçada de recursos...")
                
                # Libera câmera local
                if camera_manager.local_camera is not None:
                    try:
                        camera_manager.local_camera.release()
                        print("Câmera local liberada")
                    except Exception as e:
                        print(f"Erro ao liberar câmera local: {e}")
                    finally:
                        camera_manager.local_camera = None
                
                # Libera câmera IP
                if camera_manager.ip_camera is not None:
                    try:
                        camera_manager.ip_camera.release()
                        print("Câmera IP liberada")
                    except Exception as e:
                        print(f"Erro ao liberar câmera IP: {e}")
                    finally:
                        camera_manager.ip_camera = None
                
                # Limpa todas as referências
                camera_manager.current_camera = None
                camera_manager.current_camera_type = None
                camera_manager.consecutive_errors = 0
                
                print("Todos os recursos de câmera foram liberados com sucesso")
                return True
                
            except Exception as e:
                print(f"Erro durante liberação com timeout: {e}")
                # Força limpeza de referências mesmo em caso de erro
                camera_manager.local_camera = None
                camera_manager.ip_camera = None
                camera_manager.current_camera = None
                camera_manager.current_camera_type = None
                return False
        
        # Define timeout para 2 segundos (reduzido para ser mais agressivo)
        release_thread = threading.Thread(target=release_with_timeout)
        release_thread.daemon = True
        release_thread.start()
        release_thread.join(timeout=2)
        
        # Se o thread ainda estiver ativo após o timeout, forçamos limpeza das referências
        if release_thread.is_alive():
            print("AVISO: Timeout na liberação de recursos da câmera. Forçando limpeza de referências.")
            camera_manager.local_camera = None
            camera_manager.ip_camera = None
            camera_manager.current_camera = None
            camera_manager.current_camera_type = None
            camera_manager.consecutive_errors = 0
        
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
    """Verifica se a requisição é para uma rota de câmera e libera recursos quando necessário"""
    # Lista de rotas que usam a câmera (incluindo rotas auxiliares do real_time)
    camera_routes = ['/real_time', '/video_feed_real_time', '/video_feed', '/capture', '/recognize']
    camera_auxiliary_routes = ['/get_recognitions', '/set_zoom_level', '/set_preprocess_with_zoom', '/set_thresholds_real_time', '/switch_camera', '/release_camera']
    
    # Lista de rotas que NÃO precisam de câmera (rotas completamente diferentes)
    no_camera_routes = [
        '/', '/add_info', '/attendance', '/success', '/teacher_login', 
        '/select_class', '/upload', '/uploads/', '/list_cloud_files',
        '/migrate_cloud_files', '/check_image/', '/storage_diagnostics',
        '/api/cloud_files', '/api/download_file/', '/api/test_cloud_file/',
        '/get_student_classes/', '/debug_attendance/', '/add_manual_attendance/',
        '/disregard_attendance/', '/get_student_punch_clock/', '/tests/sessions'
    ]
    
    # Rotas de captura contínua que DEVEM manter a câmera ativa
    continuous_capture_routes = [
        '/tests/capture/', '/tests/sessions/', '/tests/release_camera'
    ]
    
    # Verifica se é uma rota de captura contínua - NÃO libera a câmera
    if any(route in request.path for route in continuous_capture_routes):
        print(f"Rota de captura contínua detectada: {request.path} - Mantendo câmera ativa")
        return
    
    # Se estiver acessando uma rota que NÃO precisa de câmera, libera recursos
    # Mas NÃO libera para rotas auxiliares do real_time (como /get_recognitions)
    if (request.path not in camera_routes and 
        not any(route in request.path for route in camera_routes) and
        not any(route in request.path for route in camera_auxiliary_routes)):
        
        if any(route in request.path for route in no_camera_routes) or request.path.startswith('/static/'):
            # Força liberação de recursos da câmera
            if camera_manager.current_camera is not None:
                print(f"Liberando câmera para rota não relacionada: {request.path}")
                try:
                    # Liberação mais agressiva
                    if camera_manager.local_camera is not None:
                        try:
                            camera_manager.local_camera.release()
                        except:
                            pass
                        camera_manager.local_camera = None
                    
                    if camera_manager.ip_camera is not None:
                        try:
                            camera_manager.ip_camera.release()
                        except:
                            pass
                        camera_manager.ip_camera = None
                    
                    camera_manager.current_camera = None
                    camera_manager.current_camera_type = None
                    camera_manager.consecutive_errors = 0
                    
                    # Limpa variáveis globais de reconhecimento
                    global user_detection_times, user_modal_triggered, face_cache, recognized_events, attendance_registered
                    global user_detection_state, user_last_detection_time
                    user_detection_times = {}
                    user_modal_triggered = {}
                    face_cache = {}
                    recognized_events = []
                    user_detection_state = {}
                    user_last_detection_time = {}
                    attendance_registered = set()
                    
                    print(f"Câmera liberada para rota: {request.path}")
                except Exception as e:
                    print(f"Erro ao liberar câmera para rota {request.path}: {e}")
    
    # Se estiver entrando em uma rota de câmera, verifica se o gerenciador está em um estado válido
    if request.path in camera_routes:
        # NÃO inicializa automaticamente a câmera
        # A câmera será inicializada apenas quando explicitamente solicitada
        print(f"Acessando rota de câmera: {request.path}")
        print(f"Estado atual da câmera: {camera_manager.current_camera_type}")
        
        # Apenas verifica se há algum problema, mas não inicializa
        if camera_manager.current_camera is None and camera_manager.current_camera_type is None:
            print("Câmera não inicializada - será inicializada quando necessário")
        else:
            print("Câmera já está ativa")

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

def upload_image_to_firebase_temp(image_path, user_name, timestamp_str):
    """
    Envia uma imagem para o Firebase Storage temporariamente para visualização
    
    Args:
        image_path: Caminho local da imagem
        user_name: Nome do usuário
        timestamp_str: Timestamp da captura
    
    Returns:
        str: URL temporária da imagem no Firebase ou None
    """
    try:
        import datetime
        import uuid
        
        print(f"Enviando imagem para Firebase: {image_path}")
        print(f"Arquivo existe: {os.path.exists(image_path)}")
        
        # Gera um nome único para o arquivo temporário
        temp_uuid = str(uuid.uuid4())
        temp_filename = f"temp_{user_name}_{temp_uuid}.png"
        
        print(f"Nome do arquivo temporário: {temp_filename}")
        
        # Envia para o Firebase Storage
        blob = bucket.blob(f"temp_captures/{temp_filename}")
        blob.upload_from_filename(image_path)
        
        print(f"Arquivo enviado para Firebase Storage")
        
        # Gera URL assinada válida por 1 hora
        url = get_signed_url(f"temp_captures/{temp_filename}", expiration_minutes=60)
        
        print(f"URL assinada gerada: {url}")
        print(f"Imagem temporária enviada para Firebase: {temp_filename}")
        return url
        
    except Exception as e:
        print(f"Erro ao enviar imagem temporária para Firebase: {e}")
        return None

def find_matching_capture_image(user_name, timestamp_str):
    """
    Busca uma imagem de captura correspondente ao usuário e horário
    
    Args:
        user_name: Nome do usuário
        timestamp_str: String do timestamp no formato "DD/MM/YYYY HH:MM:SS"
    
    Returns:
        dict: Informações da imagem encontrada ou None
    """
    try:
        import datetime
        import os
        import glob
        
        # Converte timestamp para formato de busca
        try:
            # Tenta diferentes formatos de timestamp
            if '/' in timestamp_str:
                # Formato DD/MM/YYYY HH:MM:SS
                dt = datetime.datetime.strptime(timestamp_str, "%d/%m/%Y %H:%M:%S")
            else:
                # Formato YYYY-MM-DD HH:MM:SS
                dt = datetime.datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
        except Exception as e:
            return None
        
        # Extrai hora, minuto e segundo
        time_str = dt.strftime("%H-%M-%S")
        date_str = dt.strftime("%Y-%m-%d")
        
        # Cria lista de horários com tolerância de ±1 segundo
        time_variations = []
        base_seconds = dt.second
        
        # Adiciona variações de tempo (±1 segundo)
        for offset in [-1, 0, 1]:
            adjusted_seconds = base_seconds + offset
            if 0 <= adjusted_seconds <= 59:
                adjusted_dt = dt.replace(second=adjusted_seconds)
                time_variations.append(adjusted_dt.strftime("%H-%M-%S"))
        
        # Busca na pasta do dia
        daily_dir = os.path.join(CAPTURES_BASE_DIR, date_str)
        if not os.path.exists(daily_dir):
            return None
        
        # Busca por arquivos que começam com o nome do usuário e contêm qualquer uma das variações de horário
        matching_files = []
        for time_variation in time_variations:
            pattern = f"{user_name}_{time_variation}_*.png"
            search_path = os.path.join(daily_dir, pattern)
            files_found = glob.glob(search_path)
            if files_found:
                matching_files.extend(files_found)
        
        if matching_files:
            # Pega o primeiro arquivo encontrado
            image_path = matching_files[0]
            filename = os.path.basename(image_path)
            
            # Retorna informações da imagem local (sem upload automático)
            return {
                'filename': filename,
                'file_path': image_path,
                'capture_url': f'/capture_images/{date_str}/{filename}',
                'user_name': user_name,
                'timestamp': timestamp_str,
                'date_folder': date_str,
                'is_temp': False,
                'needs_upload': True  # Flag para indicar que precisa fazer upload quando necessário
            }
        else:
            return None
            
    except Exception as e:
        print(f"Erro ao buscar imagem correspondente: {e}")
        return None

def save_monitoring_capture(frame, user_name, timestamp=None):
    """
    Salva uma captura do monitoramento em tempo real
    
    Args:
        frame: Frame da câmera (numpy array)
        user_name: Nome do usuário reconhecido
        timestamp: Timestamp da captura (opcional)
    
    Returns:
        dict: Informações sobre a captura salva
    """
    try:
        import uuid
        import datetime
        
        if timestamp is None:
            timestamp = datetime.datetime.now()
        
        # Cria estrutura de pastas por data
        date_str = timestamp.strftime("%Y-%m-%d")
        time_str = timestamp.strftime("%H-%M-%S")
        
        # Pasta do dia
        daily_dir = os.path.join(CAPTURES_BASE_DIR, date_str)
        os.makedirs(daily_dir, exist_ok=True)
        
        # Gera nome único para o arquivo
        capture_uuid = str(uuid.uuid4())
        filename = f"{user_name}_{time_str}_{capture_uuid}.png"
        
        # Caminho completo do arquivo
        file_path = os.path.join(daily_dir, filename)
        relative_path = os.path.relpath(file_path, os.getcwd()).replace("\\", "/")
        
        # Salva a imagem
        success = cv2.imwrite(file_path, frame)
        if not success:
            raise Exception(f"Falha ao salvar imagem: {file_path}")
        
        # Retorna informações da captura
        capture_info = {
            'uuid': capture_uuid,
            'user_name': user_name,
            'filename': filename,
            'file_path': file_path,
            'relative_path': relative_path,
            'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'date_folder': date_str,
            'width': frame.shape[1],
            'height': frame.shape[0],
            'capture_url': f'/capture_images/{date_str}/{filename}'
        }
        
        print(f"Captura salva para {user_name}: {relative_path}")
        return capture_info
        
    except Exception as e:
        print(f"Erro ao salvar captura do monitoramento: {e}")
        return None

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

# NOVO: Endpoint para servir imagens das capturas do monitoramento
@app.route('/monitoring_images/<path:filename>')
def monitoring_serve_image(filename):
    """Serve imagens das capturas do monitoramento em tempo real"""
    try:
        # Busca a imagem em todos os subdiretórios de data/capturas
        base_path = os.path.join(os.getcwd(), CAPTURES_BASE_DIR)
        image_path = None
        
        # Lista todos os subdiretórios (datas)
        if os.path.exists(base_path):
            for date_dir in os.listdir(base_path):
                date_path = os.path.join(base_path, date_dir)
                if os.path.isdir(date_path):
                    temp_path = os.path.join(date_path, filename)
                    if os.path.exists(temp_path):
                        image_path = temp_path
                        break
        
        if not image_path:
            return "Imagem não encontrada", 404
        
        # Retorna a imagem diretamente
        return send_file(image_path, mimetype='image/png')
            
    except Exception as e:
        print(f"Erro ao servir imagem do monitoramento: {e}")
        return jsonify({
            "success": False,
            "message": f"Erro ao carregar imagem: {e}"
        }), 500

@app.route('/capture_images/<path:filename>')
def capture_serve_image(filename):
    """
    Serve imagens de captura com cache headers para melhor performance
    """
    try:
        # Busca a imagem em todos os subdiretórios de data/capturas
        base_path = os.path.join(os.getcwd(), CAPTURES_BASE_DIR)
        image_path = None
        
        # Lista todos os subdiretórios (datas)
        if os.path.exists(base_path):
            for date_dir in os.listdir(base_path):
                date_path = os.path.join(base_path, date_dir)
                if os.path.isdir(date_path):
                    temp_path = os.path.join(date_path, filename)
                    if os.path.exists(temp_path):
                        image_path = temp_path
                        break
        
        if not image_path:
            return "Imagem não encontrada", 404
        
        # Retorna a imagem com headers de cache
        response = send_file(image_path, mimetype='image/png')
        response.headers['Cache-Control'] = 'public, max-age=3600'  # Cache por 1 hora
        return response
        
    except Exception as e:
        print(f"Erro ao servir imagem de captura: {e}")
        return "Erro ao carregar imagem", 500

@app.route('/audit_attendance/<student_id>/<record_id>', methods=['PUT'])
def audit_attendance(student_id, record_id):
    """
    Atualiza auditoria de um registro de presença
    """
    try:
        data = request.get_json()
        audit_result = data.get('audit_result')  # tp, fp, tn, fn
        audit_notes = data.get('audit_notes', '')
        
        if not audit_result:
            return jsonify({
                "success": False,
                "message": "Resultado da auditoria é obrigatório"
            }), 400
        
        print(f"🔍 AUDITORIA: Iniciando auditoria para estudante {student_id}, registro {record_id}")
        print(f"🔍 AUDITORIA: Resultado: {audit_result}, Notas: {audit_notes}")
        
        # Atualiza o registro no Firebase
        db = firebase_admin.db.reference()
        record_ref = db.child(f"AttendanceHistory/{student_id}/{record_id}")
        
        # Verifica se o registro existe
        record_data = record_ref.get()
        print(f"🔍 AUDITORIA: Registro encontrado no Firebase: {record_data is not None}")
        if not record_data:
            print(f"❌ AUDITORIA: Registro não encontrado no Firebase")
            return jsonify({
                "success": False,
                "message": "Registro não encontrado"
            }), 404
        
        # Dados de auditoria
        audit_data = {
            "audit_status": "audited",
            "audit_result": audit_result,
            "audit_notes": audit_notes,
            "audit_timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "audit_by": "admin"  # Pode ser melhorado com autenticação
        }
        
        print(f"🔍 AUDITORIA: Dados de auditoria a serem salvos: {audit_data}")
        
        # Atualiza o registro
        record_ref.update(audit_data)
        print(f"✅ AUDITORIA: Registro atualizado no Firebase")
        
        # Verifica se foi salvo corretamente
        updated_record = record_ref.get()
        print(f"🔍 AUDITORIA: Verificação pós-atualização: {updated_record.get('audit_status')} - {updated_record.get('audit_result')}")
        
        return jsonify({
            "success": True,
            "message": "Auditoria atualizada com sucesso",
            "audit_data": audit_data
        })
        
    except Exception as e:
        print(f"Erro ao atualizar auditoria: {e}")
        import traceback
        print(traceback.format_exc())
        return jsonify({
            "success": False,
            "message": f"Erro ao atualizar auditoria: {e}"
        }), 500

@app.route('/attendance_stats/<student_id>')
def get_attendance_stats(student_id):
    """
    Retorna estatísticas de presença para um estudante
    """
    try:
        # Busca todos os registros do estudante
        db = firebase_admin.db.reference()
        records = db.child(f"AttendanceHistory/{student_id}").get()
        
        if not records:
            return jsonify({
                "success": True,
                "stats": {
                    "total_records": 0,
                    "audited_records": 0,
                    "pending_records": 0,
                    "tp": 0, "fp": 0, "tn": 0, "fn": 0,
                    "accuracy": 0, "precision": 0, "recall": 0, "f1_score": 0
                }
            })
        
        # Filtra apenas registros não manuais e não desconsiderados
        valid_records = []
        
        # Verifica se records é um dicionário ou lista
        if isinstance(records, dict):
            for record_id, record in records.items():
                if (record and 
                    record.get("source", "").lower() != "manual" and 
                    not record.get("is_disregarded", False)):
                    # Verifica se tem imagem (capture_info ou pode encontrar)
                    has_image = record.get("capture_info") is not None
                    if not has_image:
                        # Tenta encontrar imagem correspondente
                        student_name = record.get("student_name", "")
                        timestamp = record.get("timestamp", "")
                        if student_name and timestamp:
                            matching_image = find_matching_capture_image(student_name, timestamp)
                            has_image = matching_image is not None
                    
                    if has_image:
                        valid_records.append(record)
        elif isinstance(records, list):
            for record in records:
                if (record and 
                    record.get("source", "").lower() != "manual" and 
                    not record.get("is_disregarded", False)):
                    # Verifica se tem imagem (capture_info ou pode encontrar)
                    has_image = record.get("capture_info") is not None
                    if not has_image:
                        # Tenta encontrar imagem correspondente
                        student_name = record.get("student_name", "")
                        timestamp = record.get("timestamp", "")
                        if student_name and timestamp:
                            matching_image = find_matching_capture_image(student_name, timestamp)
                            has_image = matching_image is not None
                    
                    if has_image:
                        valid_records.append(record)
        
        total_records = len(valid_records)
        audited_records = [r for r in valid_records if r.get("audit_status") == "audited"]
        pending_records = total_records - len(audited_records)
        
        # Conta resultados de auditoria
        tp = fp = tn = fn = 0
        for record in audited_records:
            audit_result = record.get("audit_result")
            if audit_result == "tp":
                tp += 1
            elif audit_result == "fp":
                fp += 1
            elif audit_result == "tn":
                tn += 1
            elif audit_result == "fn":
                fn += 1
        
        # Calcula métricas
        total_audited = tp + fp + tn + fn
        if total_audited > 0:
            accuracy = (tp + tn) / total_audited
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        else:
            accuracy = precision = recall = f1_score = 0
        
        return jsonify({
            "success": True,
            "stats": {
                "total_records": total_records,
                "audited_records": len(audited_records),
                "pending_records": pending_records,
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score
            }
        })
        
    except Exception as e:
        print(f"Erro ao calcular estatísticas: {e}")
        return jsonify({
            "success": False,
            "message": f"Erro ao calcular estatísticas: {e}"
        }), 500

@app.route('/global_attendance_stats')
def get_global_attendance_stats():
    """
    Retorna estatísticas globais de presença do sistema
    """
    try:
        # Busca todos os registros de todos os estudantes
        db = firebase_admin.db.reference()
        all_records = db.child("AttendanceHistory").get()
        
        print(f"Tipo de all_records: {type(all_records)}")
        print(f"Conteúdo de all_records: {all_records}")
        
        if not all_records:
            return jsonify({
                "success": True,
                "stats": {
                    "total_records": 0,
                    "audited_records": 0,
                    "pending_records": 0,
                    "tp": 0, "fp": 0, "tn": 0, "fn": 0,
                    "accuracy": 0, "precision": 0, "recall": 0, "f1_score": 0,
                    "success_rate": 0
                }
            })
        
        # Filtra apenas registros não manuais e não desconsiderados
        valid_records = []
        
        # Verifica se all_records é um dicionário ou lista
        if isinstance(all_records, dict):
            for student_id, student_records in all_records.items():
                if student_records:
                    if isinstance(student_records, dict):
                        for record_id, record in student_records.items():
                            if (record and 
                                record.get("source", "").lower() != "manual" and 
                                not record.get("is_disregarded", False)):
                                # Verifica se tem imagem (capture_info ou pode encontrar)
                                has_image = record.get("capture_info") is not None
                                if not has_image:
                                    # Tenta encontrar imagem correspondente
                                    student_name = record.get("student_name", "")
                                    timestamp = record.get("timestamp", "")
                                    if student_name and timestamp:
                                        matching_image = find_matching_capture_image(student_name, timestamp)
                                        has_image = matching_image is not None
                                
                                if has_image:
                                    valid_records.append(record)
                    elif isinstance(student_records, list):
                        for record in student_records:
                            if (record and 
                                record.get("source", "").lower() != "manual" and 
                                not record.get("is_disregarded", False)):
                                # Verifica se tem imagem (capture_info ou pode encontrar)
                                has_image = record.get("capture_info") is not None
                                if not has_image:
                                    # Tenta encontrar imagem correspondente
                                    student_name = record.get("student_name", "")
                                    timestamp = record.get("timestamp", "")
                                    if student_name and timestamp:
                                        matching_image = find_matching_capture_image(student_name, timestamp)
                                        has_image = matching_image is not None
                                
                                if has_image:
                                    valid_records.append(record)
        elif isinstance(all_records, list):
            # Processa lista de dicionários (estrutura do Firebase)
            for student_data in all_records:
                if student_data and isinstance(student_data, dict):
                    # Cada student_data é um dicionário com registros de um estudante
                    for record_id, record in student_data.items():
                        if (record and isinstance(record, dict) and
                            record.get("source", "").lower() != "manual" and 
                            not record.get("is_disregarded", False)):
                            # Verifica se tem imagem (capture_info ou pode encontrar)
                            has_image = record.get("capture_info") is not None
                            if not has_image:
                                # Tenta encontrar imagem correspondente
                                student_name = record.get("student_name", "")
                                timestamp = record.get("timestamp", "")
                                if student_name and timestamp:
                                    matching_image = find_matching_capture_image(student_name, timestamp)
                                    has_image = matching_image is not None
                            
                            if has_image:
                                valid_records.append(record)
        
        total_records = len(valid_records)
        audited_records = [r for r in valid_records if r.get("audit_status") == "audited"]
        pending_records = total_records - len(audited_records)
        
        print(f"📊 ESTATÍSTICAS: Total de registros válidos (com fotos): {total_records}")
        print(f"📊 ESTATÍSTICAS: Registros auditados: {len(audited_records)}")
        print(f"📊 ESTATÍSTICAS: Registros pendentes: {pending_records}")
        
        # Debug: mostra alguns registros válidos
        if valid_records:
            print(f"📊 ESTATÍSTICAS: Exemplo de registros válidos: {len(valid_records)} registros encontrados")
        else:
            print("📊 ESTATÍSTICAS: Nenhum registro válido encontrado (com fotos)")
        
        # Conta resultados de auditoria
        tp = fp = tn = fn = 0
        for record in audited_records:
            audit_result = record.get("audit_result")
            if audit_result == "tp":
                tp += 1
            elif audit_result == "fp":
                fp += 1
            elif audit_result == "tn":
                tn += 1
            elif audit_result == "fn":
                fn += 1
        
        print(f"📊 ESTATÍSTICAS: Resultados de auditoria - TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")
        
        # Calcula métricas
        total_audited = tp + fp + tn + fn
        if total_audited > 0:
            accuracy = (tp + tn) / total_audited
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        else:
            accuracy = precision = recall = f1_score = 0
        
        print(f"📊 ESTATÍSTICAS: Métricas calculadas - Acurácia: {accuracy:.3f}, Precisão: {precision:.3f}, Recall: {recall:.3f}, F1: {f1_score:.3f}")
        
        # Taxa de sucesso (baseada em registros não auditados - assume que são sucessos)
        success_rate = (total_records - pending_records) / total_records if total_records > 0 else 0
        
        return jsonify({
            "success": True,
            "stats": {
                "total_records": total_records,
                "audited_records": len(audited_records),
                "pending_records": pending_records,
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "success_rate": success_rate
            }
        })
        
    except Exception as e:
        print(f"Erro ao calcular estatísticas globais: {e}")
        return jsonify({
            "success": False,
            "message": f"Erro ao calcular estatísticas globais: {e}"
        }), 500

@app.route('/upload_image_on_demand', methods=['POST'])
def upload_image_on_demand():
    """
    Faz upload de uma imagem para Firebase Storage sob demanda
    """
    try:
        data = request.get_json()
        user_name = data.get('user_name')
        timestamp_str = data.get('timestamp')
        
        print(f"Upload sob demanda - user_name: {user_name}, timestamp: {timestamp_str}")
        
        if not user_name or not timestamp_str:
            return jsonify({
                "success": False,
                "message": "Nome do usuário e timestamp são obrigatórios"
            }), 400
        
        # Busca a imagem local
        matching_image = find_matching_capture_image(user_name, timestamp_str)
        
        if not matching_image:
            return jsonify({
                "success": False,
                "message": "Imagem não encontrada"
            }), 404
        
        # Faz upload para Firebase
        temp_url = upload_image_to_firebase_temp(
            matching_image['file_path'], 
            user_name, 
            timestamp_str
        )
        
        if temp_url:
            return jsonify({
                "success": True,
                "temp_url": temp_url,
                "message": "Imagem enviada para Firebase com sucesso"
            })
        else:
            return jsonify({
                "success": False,
                "message": "Erro ao fazer upload da imagem"
            }), 500
            
    except Exception as e:
        print(f"Erro ao fazer upload sob demanda: {e}")
        return jsonify({
            "success": False,
            "message": f"Erro ao fazer upload: {e}"
        }), 500

@app.route('/cleanup_temp_images', methods=['POST'])
def cleanup_temp_images():
    """
    Remove imagens temporárias do Firebase Storage
    """
    try:
        # Lista todos os arquivos na pasta temp_captures
        blobs = bucket.list_blobs(prefix="temp_captures/")
        
        deleted_count = 0
        for blob in blobs:
            try:
                blob.delete()
                deleted_count += 1
                print(f"Imagem temporária removida: {blob.name}")
            except Exception as e:
                print(f"Erro ao remover {blob.name}: {e}")
        
        return jsonify({
            "success": True,
            "message": f"{deleted_count} imagens temporárias removidas",
            "deleted_count": deleted_count
        })
        
    except Exception as e:
        print(f"Erro ao limpar imagens temporárias: {e}")
        return jsonify({
            "success": False,
            "message": f"Erro ao limpar imagens temporárias: {e}"
        }), 500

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

# Integração do módulo de testes - Versão simplificada para Firebase
try:
    # Cria as estruturas no Firebase para o módulo de testes
    def initialize_firebase_tests():
        """Inicializa as estruturas de teste no Firebase"""
        try:
            # Cria estrutura de testes no Firebase
            tests_ref = db.child("TestsModule")
            
            # Verifica se já existe
            if not tests_ref.get():
                # Cria estrutura inicial
                tests_ref.set({
                    "sessions": {},
                    "attempts": {},
                    "images": {},
                    "config": {
                        "enabled": True,
                        "default_threshold": 0.6,
                        "default_zoom": 1.0,
                        "max_tolerance_seconds": 30
                    }
                })
                print("✅ Estrutura de testes criada no Firebase")
            else:
                print("✅ Estrutura de testes já existe no Firebase")
            
            return True
        except Exception as e:
            print(f"❌ Erro ao inicializar Firebase para testes: {e}")
            return False
    
    # Inicializa Firebase para testes
    if db:
        initialize_firebase_tests()
        test_module_enabled = True
        print("✅ Módulo de testes integrado com Firebase!")
    else:
        test_module_enabled = False
        print("⚠️ Firebase não disponível, módulo de testes desabilitado")
        
except Exception as e:
    print(f"❌ Erro ao integrar módulo de testes: {e}")
    test_module_enabled = False

# Função para calcular métricas detalhadas
def calculate_detailed_metrics(attempts):
    """Calcula métricas detalhadas de reconhecimento facial"""
    if not attempts:
        return {
            'total_attempts': 0,
            'successful_attempts': 0,
            'failed_attempts': 0,
            'success_rate': 0,
            'accuracy': 0,
            'precision': 0,
            'recall': 0,
            'f1_score': 0,
            'fmr': 0,  # False Match Rate
            'fnmr': 0,  # False Non-Match Rate
            'eer': 0,   # Equal Error Rate
            'tp': 0,    # True Positives
            'fp': 0,    # False Positives
            'tn': 0,    # True Negatives
            'fn': 0     # False Negatives
        }
    
    # Inicializa contadores
    tp = fp = tn = fn = 0
    audited_attempts = 0
    
    for attempt in attempts:
        is_genuine = attempt.get('is_genuine', True)
        decision_accept = attempt.get('decision_accept', False)
        human_correct = attempt.get('human_correct')
        
        # Se há auditoria humana, usa ela para determinar TP/FP/TN/FN
        if human_correct is not None:
            audited_attempts += 1
            
            # NOVA LÓGICA SIMPLIFICADA: 
            # human_correct = True significa que a decisão foi correta (TP ou TN)
            # human_correct = False significa que a decisão foi incorreta (FP ou FN)
            
            # Para determinar se é TP/TN ou FP/FN, precisamos saber:
            # - Se a pessoa é genuína (is_genuine)
            # - Se o sistema aceitou (decision_accept)
            
            if human_correct:
                # Decisão correta: TP ou TN
                if is_genuine and decision_accept:
                    tp += 1  # True Positive: genuíno aceito corretamente
                elif not is_genuine and not decision_accept:
                    tn += 1  # True Negative: impostor rejeitado corretamente
                else:
                    # Casos especiais onde a decisão foi correta mas não se encaixa nos padrões
                    if is_genuine and not decision_accept:
                        tn += 1  # Genuíno rejeitado corretamente (caso especial)
                    elif not is_genuine and decision_accept:
                        tp += 1  # Impostor aceito corretamente (caso especial)
            else:
                # Decisão incorreta: FP ou FN
                if is_genuine and decision_accept:
                    fp += 1  # Falso Positivo: genuíno aceito incorretamente
                elif is_genuine and not decision_accept:
                    fn += 1  # Falso Negativo: genuíno rejeitado incorretamente
                elif not is_genuine and decision_accept:
                    fp += 1  # Falso Positivo: impostor aceito incorretamente
                elif not is_genuine and not decision_accept:
                    fn += 1  # Falso Negativo: impostor rejeitado incorretamente
        # CORREÇÃO: Só conta tentativas auditadas nas métricas
        # Tentativas não auditadas não entram nas estatísticas
    
    # Calcula métricas
    total_attempts = len(attempts)
    successful_attempts = tp + tn  # Tentativas corretas
    failed_attempts = fp + fn      # Tentativas incorretas
    
    # Taxa de sucesso geral
    success_rate = successful_attempts / total_attempts if total_attempts > 0 else 0
    
    # Acurácia: (TP + TN) / (TP + TN + FP + FN)
    accuracy = (tp + tn) / total_attempts if total_attempts > 0 else 0
    
    # Precisão: TP / (TP + FP)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    # Recall (Sensibilidade): TP / (TP + FN)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    # F1-Score: 2 * (Precision * Recall) / (Precision + Recall)
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # False Match Rate (FMR): FP / (FP + TN)
    fmr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    # False Non-Match Rate (FNMR): FN / (FN + TP)
    fnmr = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    # Equal Error Rate (EER): ponto onde FMR = FNMR
    eer = (fmr + fnmr) / 2
    
    return {
        'total_attempts': total_attempts,
        'audited_attempts': audited_attempts,
        'successful_attempts': successful_attempts,
        'failed_attempts': failed_attempts,
        'success_rate': success_rate,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'fmr': fmr,
        'fnmr': fnmr,
        'eer': eer,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn
    }

# Rotas do módulo de testes - Integração direta
@app.route('/tests')
def tests_dashboard():
    """Dashboard principal do módulo de testes"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    try:
        # Busca sessões de teste
        sessions_data = db.child("TestsModule/sessions").get()
        sessions = []
        
        if sessions_data:
            if isinstance(sessions_data, dict):
                for session_id, session_info in sessions_data.items():
                    if session_info:
                        sessions.append({
                            'id': session_id,
                            'title': session_info.get('title', 'Sessão sem título'),
                            'description': session_info.get('description', ''),
                            'operator_name': session_info.get('operator_name', 'Não informado'),
                            'started_at': session_info.get('started_at', ''),
                            'ended_at': session_info.get('ended_at', ''),
                            'camera_model': session_info.get('camera_model', 'N/A'),
                            'network_type': session_info.get('network_type', 'N/A'),
                            'pose_type': session_info.get('pose_type', 'N/A'),
                            'background_type': session_info.get('background_type', 'N/A'),
                            'default_threshold': session_info.get('default_threshold', 0.6),
                            'default_zoom': session_info.get('default_zoom', 1.0)
                        })
        
        # Calcula métricas de tempo
        attempts_data = db.child("TestsModule/attempts").get()
        total_attempts = 0
        total_processing_time = 0
        total_face_detection_time = 0
        total_recognition_time = 0
        successful_attempts = 0
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt_info in attempts_data.items():
                    if attempt_info:
                        total_attempts += 1
                        if attempt_info.get('decision_accept'):
                            successful_attempts += 1
                        
                        # Soma tempos
                        processing_time = attempt_info.get('processing_time_seconds', 0)
                        face_detection_time = attempt_info.get('face_detection_time', 0)
                        recognition_time = attempt_info.get('recognition_time', 0)
                        
                        if processing_time:
                            total_processing_time += processing_time
                        if face_detection_time:
                            total_face_detection_time += face_detection_time
                        if recognition_time:
                            total_recognition_time += recognition_time
        
        # Calcula médias
        avg_processing_time = total_processing_time / total_attempts if total_attempts > 0 else 0
        avg_face_detection_time = total_face_detection_time / total_attempts if total_attempts > 0 else 0
        avg_recognition_time = total_recognition_time / total_attempts if total_attempts > 0 else 0
        success_rate = (successful_attempts / total_attempts * 100) if total_attempts > 0 else 0
        
        metrics = {
            'total_attempts': total_attempts,
            'successful_attempts': successful_attempts,
            'success_rate': success_rate,
            'avg_processing_time': avg_processing_time,
            'avg_face_detection_time': avg_face_detection_time,
            'avg_recognition_time': avg_recognition_time
        }
        
        return render_template('tests/dashboard.html', sessions=sessions, metrics=metrics)
    except Exception as e:
        print(f"Erro no dashboard de testes: {e}")
        flash(f"Erro ao carregar dashboard: {e}", "error")
        return redirect(url_for("home"))

@app.route('/tests/sessions')
def tests_sessions():
    """Lista de sessões de teste"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    try:
        sessions_data = db.child("TestsModule/sessions").get()
        sessions = []
        
        if sessions_data:
            if isinstance(sessions_data, dict):
                for session_id, session_info in sessions_data.items():
                    if session_info:
                        sessions.append({
                            'id': session_id,
                            'title': session_info.get('title', 'Sessão sem título'),
                            'description': session_info.get('description', ''),
                            'operator_name': session_info.get('operator_name', 'Não informado'),
                            'started_at': session_info.get('started_at', ''),
                            'ended_at': session_info.get('ended_at', ''),
                            'camera_model': session_info.get('camera_model', 'N/A'),
                            'network_type': session_info.get('network_type', 'N/A'),
                            'pose_type': session_info.get('pose_type', 'N/A'),
                            'background_type': session_info.get('background_type', 'N/A'),
                            'default_threshold': session_info.get('default_threshold', 0.6),
                            'default_zoom': session_info.get('default_zoom', 1.0)
                        })
        
        return render_template('tests/sessions.html', sessions=sessions)
    except Exception as e:
        print(f"Erro na lista de sessões: {e}")
        flash(f"Erro ao carregar sessões: {e}", "error")
        return redirect(url_for("tests_dashboard"))

@app.route('/tests/sessions/new', methods=['GET', 'POST'])
def tests_new_session():
    """Criar nova sessão de teste"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    if request.method == 'POST':
        try:
            session_data = {
                'title': request.form.get('title', 'Nova Sessão'),
                'description': request.form.get('description', ''),
                'operator_name': request.form.get('operator_name', ''),
                'camera_model': request.form.get('camera_model', ''),
                'network_type': request.form.get('network_type', ''),
                'pose_type': request.form.get('pose_type', ''),
                'background_type': request.form.get('background_type', ''),
                'default_threshold': float(request.form.get('default_threshold', 0.6)),
                'default_zoom': float(request.form.get('default_zoom', 1.0)),
                'target_captures': int(request.form.get('target_captures', 50)),  # Meta de capturas
                'current_captures': 0,  # Contador atual
                'started_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'ended_at': None
            }
            
            # Salva no Firebase
            new_session_ref = db.child("TestsModule/sessions").push(session_data)
            session_id = new_session_ref.key
            
            flash(f"Sessão '{session_data['title']}' criada com sucesso! ID: {session_id}", "success")
            return redirect(url_for('tests_session_detail', session_id=session_id))
            
        except Exception as e:
            print(f"Erro ao criar sessão: {e}")
            flash(f"Erro ao criar sessão: {e}", "error")
    
    return render_template('tests/new_session.html')

@app.route('/tests/sessions/<session_id>/api', methods=['GET'])
def tests_session_api(session_id):
    """API para buscar dados da sessão"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Busca dados da sessão
        session_data = db.child(f"TestsModule/sessions/{session_id}").get()
        if not session_data:
            return jsonify({"success": False, "message": "Sessão não encontrada"}), 404
        
        # Busca tentativas da sessão para contar
        attempts_data = db.child(f"TestsModule/attempts").get()
        current_captures = 0
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt in attempts_data.items():
                    if attempt and attempt.get('session_id') == session_id:
                        current_captures += 1
        
        # Atualiza contador na sessão
        session_data['current_captures'] = current_captures
        
        return jsonify({
            "success": True,
            "session": session_data,
            "current_captures": current_captures
        })
        
    except Exception as e:
        print(f"Erro ao buscar dados da sessão: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/sessions/<session_id>')
def tests_session_detail(session_id):
    """Detalhes de uma sessão de teste"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    try:
        # Busca dados da sessão
        session_data = db.child(f"TestsModule/sessions/{session_id}").get()
        if not session_data:
            flash("Sessão não encontrada", "error")
            return redirect(url_for("tests_sessions"))
        
        # Busca tentativas da sessão
        attempts_data = db.child(f"TestsModule/attempts").get()
        attempts = []
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt_info in attempts_data.items():
                    if attempt_info and attempt_info.get('session_id') == session_id:
                        attempts.append({
                            'id': attempt_id,
                            'session_id': attempt_info.get('session_id'),
                            'claimed_identity': attempt_info.get('claimed_identity'),
                            'true_identity': attempt_info.get('true_identity'),
                            'is_genuine': attempt_info.get('is_genuine'),
                            'decision_accept': attempt_info.get('decision_accept'),
                            'recognized_identity': attempt_info.get('recognized_identity'),
                            'score_similarity': attempt_info.get('score_similarity'),
                            'liveness_decision_spoof': attempt_info.get('liveness_decision_spoof'),
                            'error_message': attempt_info.get('error_message'),
                            'created_at': attempt_info.get('created_at', ''),
                            'human_correct': attempt_info.get('human_correct'),
                            'human_notes': attempt_info.get('human_notes')
                        })
        
        # Adiciona valores padrão para campos que podem não existir em sessões antigas
        if 'target_captures' not in session_data:
            session_data['target_captures'] = 50
        if 'current_captures' not in session_data:
            session_data['current_captures'] = 0
        
        return render_template('tests/session_detail.html', 
                             session_id=session_id, 
                             session=session_data, 
                             attempts=attempts)
    except Exception as e:
        print(f"Erro ao carregar detalhes da sessão: {e}")
        flash(f"Erro ao carregar sessão: {e}", "error")
        return redirect(url_for("tests_sessions"))

# Rate limiting para captura contínua
capture_requests = {}
CAPTURE_RATE_LIMIT = 2  # máximo 2 capturas por segundo por sessão

@app.route('/tests/switch_camera', methods=['POST'])
def tests_switch_camera():
    """Troca a câmera ativa para captura com tolerância a erros"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        data = request.get_json()
        camera_id = data.get('camera_id', 'local')
        camera_type = data.get('camera_type', 'local')
        
        # Mapeia os IDs das câmeras para os tipos do camera_manager
        camera_mapping = {
            'local': 'local',
            'ip': 'ip'
        }
        
        # Mapeia câmeras USB para índices específicos
        if camera_id.startswith('usb_'):
            # Extrai o índice da câmera USB
            usb_index = int(camera_id.split('_')[1])
            camera_type = f'usb_{usb_index}'
        elif camera_id == 'ip':
            camera_type = 'ip'
        else:
            camera_type = 'local'
        
        # Salva a câmera atual para fallback
        original_camera_type = camera_manager.current_camera_type
        original_camera_ref = camera_manager.current_camera
        
        try:
            # Libera recursos da câmera atual se não for a mesma
            if camera_manager.current_camera_type != camera_type:
                print(f"Liberando recursos da câmera atual: {camera_manager.current_camera_type}")
                if camera_manager.current_camera:
                    try:
                        camera_manager.current_camera.release()
                    except:
                        pass
            
            # Conecta à nova câmera
            if camera_type == 'ip':
                # Conecta apenas à câmera IP quando selecionada
                success = camera_manager.initialize_ip_camera()
                if not success:
                    raise RuntimeError("Falha ao conectar à câmera IP")
                camera_manager.current_camera = camera_manager.ip_camera
                camera_manager.current_camera_type = 'ip'
                print("Câmera IP conectada com sucesso")
                
            elif camera_type.startswith('usb_'):
                # Conecta à câmera USB específica
                usb_index = int(camera_type.split('_')[1])
                camera_manager.current_camera = cv2.VideoCapture(usb_index)
                camera_manager.current_camera_type = camera_type
                
                if not camera_manager.current_camera.isOpened():
                    raise RuntimeError(f"Câmera USB {usb_index} não está disponível")
                
                # Configura propriedades da câmera USB
                camera_manager.current_camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera_manager.current_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera_manager.current_camera.set(cv2.CAP_PROP_FPS, 30)
                print(f"Câmera USB {usb_index} conectada com sucesso")
                
            else:
                # Câmera local - tenta diferentes índices
                local_camera_connected = False
                for index in [0, 1, 2]:  # Tenta índices 0, 1, 2
                    try:
                        cap = cv2.VideoCapture(index)
                        if cap.isOpened():
                            # Testa se consegue ler um frame
                            ret, frame = cap.read()
                            if ret and frame is not None:
                                # Configura propriedades da câmera
                                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                                cap.set(cv2.CAP_PROP_FPS, 15)
                                
                                camera_manager.current_camera = cap
                                camera_manager.current_camera_type = 'local'
                                local_camera_connected = True
                                print(f"Câmera local conectada com sucesso no índice {index}")
                                break
                            else:
                                cap.release()
                        else:
                            cap.release()
                    except Exception as e:
                        print(f"Erro ao testar câmera local no índice {index}: {e}")
                        if 'cap' in locals():
                            cap.release()
                        continue
                
                if not local_camera_connected:
                    raise RuntimeError("Nenhuma câmera local disponível nos índices testados")
            
            # Testa se a câmera está funcionando
            test_frame = camera_manager.read_frame()
            if test_frame is None:
                raise RuntimeError(f"Câmera {camera_type} não está funcionando corretamente")
            
            return jsonify({
                "success": True,
                "message": f"Câmera alterada para {camera_type}",
                "camera_type": camera_type,
                "camera_id": camera_id
            })
            
        except Exception as camera_error:
            print(f"Erro ao trocar para câmera {camera_type}: {camera_error}")
            
            # Fallback para câmera local se a IP falhar
            if camera_type == 'ip':
                try:
                    print("Tentando fallback para câmera local...")
                    camera_manager.switch_camera('local')
                    
                    # Testa se a câmera local está funcionando
                    test_frame = camera_manager.read_frame()
                    if test_frame is None:
                        raise RuntimeError("Câmera local também não está funcionando")
                    
                    return jsonify({
                        "success": True,
                        "message": f"Câmera IP indisponível. Usando câmera local como fallback.",
                        "camera_type": "local",
                        "camera_id": "local",
                        "fallback": True,
                        "original_error": str(camera_error)
                    })
                    
                except Exception as local_error:
                    print(f"Erro no fallback para câmera local: {local_error}")
                    
                    # Restaura a câmera original se possível
                    try:
                        if original_camera_type:
                            camera_manager.switch_camera(original_camera_type)
                        else:
                            camera_manager.current_camera = original_camera_ref
                    except:
                        pass
                    
                    return jsonify({
                        "success": False,
                        "message": f"Erro ao conectar à câmera {camera_type}: {camera_error}. Fallback para local também falhou: {local_error}",
                        "camera_type": original_camera_type or "none",
                        "camera_id": camera_id,
                        "fallback_failed": True
                    }), 500
            
            else:
                # Para câmera local, tenta restaurar a original
                try:
                    if original_camera_type:
                        camera_manager.switch_camera(original_camera_type)
                    else:
                        camera_manager.current_camera = original_camera_ref
                except:
                    pass
                
                return jsonify({
                    "success": False,
                    "message": f"Erro ao conectar à câmera {camera_type}: {camera_error}",
                    "camera_type": original_camera_type or "none",
                    "camera_id": camera_id
                }), 500
        
    except Exception as e:
        print(f"Erro geral ao trocar câmera: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/release_camera', methods=['POST'])
def tests_release_camera():
    """Libera recursos da câmera quando não estiver sendo utilizada"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Libera recursos da câmera atual
        if camera_manager.current_camera:
            try:
                camera_manager.current_camera.release()
                print(f"Recursos da câmera {camera_manager.current_camera_type} liberados")
            except Exception as e:
                print(f"Erro ao liberar câmera: {e}")
        
        # Limpa referências
        camera_manager.current_camera = None
        camera_manager.current_camera_type = None
        
        return jsonify({
            "success": True,
            "message": "Recursos da câmera liberados com sucesso"
        })
        
    except Exception as e:
        print(f"Erro ao liberar recursos da câmera: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/camera_feed')
def tests_camera_feed():
    """Feed da câmera para pré-visualização com suporte a zoom e pré-processamento"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Verifica se há uma câmera ativa
        if not camera_manager.current_camera:
            print("Nenhuma câmera ativa, tentando inicializar câmera local...")
            try:
                success = camera_manager.initialize_local_camera()
                if not success:
                    print("Falha ao inicializar câmera local")
                    return jsonify({"success": False, "message": "Câmera não disponível"}), 500
                    camera_manager.current_camera = camera_manager.local_camera
                camera_manager.current_camera_type = 'local'
            except Exception as init_error:
                print(f"Erro ao inicializar câmera local: {init_error}")
                return jsonify({"success": False, "message": "Câmera não disponível"}), 500
                
        # Captura frame da câmera atual
                frame = camera_manager.read_frame()
                if frame is None:
                    print("Frame nulo, câmera pode estar indisponível")
            # Retorna uma imagem de erro em vez de JSON
            error_img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(error_img, "Camera Unavailable", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            ret, buffer = cv2.imencode('.jpg', error_img)
            if ret:
                response = make_response(buffer.tobytes())
                response.headers['Content-Type'] = 'image/jpeg'
                response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
                response.headers['Pragma'] = 'no-cache'
                response.headers['Expires'] = '0'
                return response
            else:
                return jsonify({"success": False, "message": "Câmera indisponível"}), 500
        
        # Aplica zoom se especificado nos parâmetros da query
        zoom_factor = request.args.get('zoom', 1.0, type=float)
        if zoom_factor > 1.0:
            try:
                h, w = frame.shape[:2]
                if h > 0 and w > 0:
                    center_x, center_y = w // 2, h // 2
                    crop_w = int(w / zoom_factor)
                    crop_h = int(h / zoom_factor)
                    x_start = max(0, center_x - crop_w // 2)
                    y_start = max(0, center_y - crop_h // 2)
                    x_end = min(w, x_start + crop_w)
                    y_end = min(h, y_start + crop_h)
                    
                    cropped_frame = frame[y_start:y_end, x_start:x_end]
                    if cropped_frame.size > 0:
                        frame = cv2.resize(cropped_frame, (w, h), interpolation=cv2.INTER_LINEAR)
            except Exception as e_zoom:
                print(f"Erro ao aplicar zoom na pré-visualização: {e_zoom}")
        
        # Aplica pré-processamento se especificado nos parâmetros da query
        preprocess = request.args.get('preprocess', 'false').lower() == 'true'
        if preprocess:
            try:
                frame = preprocess_frame(frame, apply_sharpen=True)
            except Exception as e_preprocess:
                print(f"Erro ao aplicar pré-processamento na pré-visualização: {e_preprocess}")
        
        # Converte frame para JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            return jsonify({"success": False, "message": "Falha ao codificar frame"}), 500
        
        # Retorna como resposta HTTP
        response = make_response(buffer.tobytes())
        response.headers['Content-Type'] = 'image/jpeg'
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        
        return response
        
    except Exception as e:
        print(f"Erro no feed da câmera: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/capture/<session_id>', methods=['POST'])
def tests_capture(session_id):
    """Captura frame da câmera para teste"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    # Rate limiting para captura contínua
    current_time = time.time()
    if session_id in capture_requests:
        # Remove requisições antigas (mais de 1 segundo)
        capture_requests[session_id] = [req_time for req_time in capture_requests[session_id] if current_time - req_time < 1.0]
        
        # Verifica se excedeu o limite
        if len(capture_requests[session_id]) >= CAPTURE_RATE_LIMIT:
            return jsonify({"success": False, "message": "Rate limit excedido. Aguarde um momento."}), 429
    else:
        capture_requests[session_id] = []
    
    # Adiciona a requisição atual
    capture_requests[session_id].append(current_time)
    
    try:
        # Marca tempo de início do processamento
        processing_start_time = datetime.datetime.now()
        
        # Verifica se a sessão existe
        session_data = db.child(f"TestsModule/sessions/{session_id}").get()
        if not session_data:
            return jsonify({"success": False, "message": "Sessão não encontrada"}), 404
        
        # Processa camera_id se fornecido
        data = request.get_json() or {}
        camera_id = data.get('camera_id')
        is_test_capture = data.get('test_capture', False)
        
        if camera_id:
            print(f"🎥 Câmera selecionada para captura: {camera_id}")
            # Troca para a câmera selecionada antes de capturar
            try:
                # Mapeia o ID da câmera para o tipo correto
                if camera_id.startswith('camera_'):
                    # Para câmeras locais (camera_0, camera_1, etc.)
                    camera_index = int(camera_id.split('_')[1])
                    # Mapeia para tipos suportados pelo camera_manager
                    if camera_index == 0:
                        camera_type = 'local'
                    else:
                        # Para câmeras USB, usa local como fallback
                        camera_type = 'local'
                        print(f"⚠️ Câmera USB {camera_index} mapeada para 'local' (fallback)")
                elif camera_id == 'ip':
                    camera_type = 'ip'
                else:
                    camera_type = 'local'
                
                print(f"🔄 Trocando para câmera: {camera_type}")
                
                # Aguarda um pouco para garantir que a câmera anterior foi liberada
                time.sleep(0.5)
                
                camera_manager.switch_camera(camera_type)
                print(f"✅ Câmera alterada para: {camera_type}")
                
                # Aguarda um pouco para a câmera estabilizar
                time.sleep(1.0)
                
            except Exception as camera_error:
                print(f"⚠️ Erro ao trocar câmera: {camera_error}")
                # Continua com a câmera atual se não conseguir trocar
        
        # Captura frame da câmera com retry
        max_retries = 3
        frame = None
        
        for attempt in range(max_retries):
            try:
                print(f"🔄 Tentativa {attempt + 1} de captura de frame...")
                frame = camera_manager.read_frame()
                if frame is not None:
                    print(f"✅ Frame capturado com sucesso na tentativa {attempt + 1}")
                    break
                else:
                    print(f"⚠️ Frame nulo na tentativa {attempt + 1}")
                    if attempt < max_retries - 1:
                        time.sleep(0.5)  # Aguarda 500ms antes de tentar novamente
            except Exception as e:
                print(f"❌ Erro na tentativa {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(0.5)  # Aguarda 500ms antes de tentar novamente
                else:
                    print(f"❌ Todas as tentativas falharam")
                    return jsonify({
                        "success": False, 
                        "message": f"Falha ao capturar frame após {max_retries} tentativas: {e}",
                        "error_type": "camera_exception"
                    }), 500
        
        if frame is None:
            print("❌ Não foi possível capturar frame após todas as tentativas")
            return jsonify({
                "success": False, 
                "message": "Falha ao capturar frame - câmera indisponível após múltiplas tentativas",
                "error_type": "camera_error"
            }), 500
        
        # Se for um teste, não salva no banco de dados
        if is_test_capture:
            print("🧪 Teste de câmera - não salvando no banco de dados")
            return jsonify({
                "success": True, 
                "message": "Teste de câmera bem-sucedido",
                "test_capture": True
            })
        
        # Salva imagem
        today_str = datetime.datetime.now().strftime("%Y-%m-%d")
        session_dir = os.path.join("data", "recognition_tests", today_str)
        os.makedirs(session_dir, exist_ok=True)
        
        image_uuid = str(uuid.uuid4())
        filename = f"{image_uuid}.png"
        file_path = os.path.join(session_dir, filename)
        relative_path = os.path.relpath(file_path, os.getcwd()).replace("\\", "/")
        
        cv2.imwrite(file_path, frame)
        
        # Salva metadados da imagem no Firebase
        image_data = {
            'uuid': image_uuid,
            'relative_path': relative_path,
            'width': frame.shape[1],
            'height': frame.shape[0],
            'created_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        image_ref = db.child("TestsModule/images").push(image_data)
        image_id = image_ref.key
        
        # Processa o frame para reconhecimento
        try:
            if request.is_json and request.json:
                claimed_identity = request.json.get('claimed_identity', '')
                true_identity = request.json.get('true_identity', '')
                is_genuine = request.json.get('is_genuine', True)
                threshold = request.json.get('threshold', session_data.get('default_threshold', 0.6))
                distance_cm = request.json.get('distance_cm', '')
                illumination = request.json.get('illumination', '')
                notes = request.json.get('notes', '')
            else:
                claimed_identity = ''
                true_identity = ''
                is_genuine = True
                threshold = session_data.get('default_threshold', 0.6)
                distance_cm = ''
                illumination = ''
                notes = ''
        except Exception as e:
            print(f"Erro ao processar dados do request: {e}")
            claimed_identity = ''
            true_identity = ''
            is_genuine = True
            threshold = session_data.get('default_threshold', 0.6)
            distance_cm = ''
            illumination = ''
            notes = ''
        
        # Usa as funções existentes de reconhecimento com métricas temporais
        recognition_result = {
            'faces_detected': 0,
            'decision_accept': False,
            'recognized_identity': None,
            'score_similarity': None,
            'liveness_decision_spoof': None,
            'error_message': None,
            'face_detection_time': 0.0,
            'recognition_time': 0.0,
            'total_processing_time': 0.0
        }
        
        try:
            # Marca tempo de início do reconhecimento
            recognition_start_time = datetime.datetime.now()
            
            # Usa a função match_with_database existente com threshold da sessão
            detection_result = match_with_database(frame, database_cache, threshold=threshold)
            print(f"Resultado do reconhecimento: {detection_result}")
            
            # Marca tempo de fim do reconhecimento
            recognition_end_time = datetime.datetime.now()
            recognition_duration = (recognition_end_time - recognition_start_time).total_seconds()
            
            # Processa o resultado
            if "Match found:" in str(detection_result):
                # Extrai o nome do match e o score
                match_info = str(detection_result).replace("Match found: ", "")
                if ":" in match_info:
                    match_name, similarity_score = match_info.split(":", 1)
                    similarity_score = float(similarity_score)
                else:
                    match_name = match_info
                    similarity_score = 0.8  # Fallback
                
                recognition_result['recognized_identity'] = match_name
                recognition_result['score_similarity'] = similarity_score
                recognition_result['faces_detected'] = 1
                recognition_result['face_detection_time'] = recognition_duration * 0.3  # Estimativa
                recognition_result['recognition_time'] = recognition_duration * 0.7  # Estimativa
                
                # CORREÇÃO: Compara identidade reconhecida com reivindicada
                if claimed_identity and claimed_identity.strip():
                    # Se há identidade reivindicada, compara com a reconhecida
                    if match_name.lower().strip() == claimed_identity.lower().strip():
                        recognition_result['decision_accept'] = True
                        recognition_result['error_message'] = None
                    else:
                        recognition_result['decision_accept'] = False
                        recognition_result['error_message'] = f"Identidade reconhecida ({match_name}) não confere com a reivindicada ({claimed_identity})"
                else:
                    # Se não há identidade reivindicada, aceita qualquer reconhecimento
                    recognition_result['decision_accept'] = True
                    recognition_result['error_message'] = None
            elif "No match found" in str(detection_result):
                recognition_result['error_message'] = "Nenhuma correspondência encontrada"
                recognition_result['faces_detected'] = 1
                recognition_result['decision_accept'] = False
                recognition_result['recognized_identity'] = "Usuário não identificado"
                recognition_result['score_similarity'] = 0.0
                recognition_result['face_detection_time'] = recognition_duration * 0.3
                recognition_result['recognition_time'] = recognition_duration * 0.7
            elif "No face detected" in str(detection_result):
                recognition_result['error_message'] = "Nenhuma face detectada - falha do algoritmo de detecção"
                recognition_result['faces_detected'] = 0
                recognition_result['decision_accept'] = False
                recognition_result['recognized_identity'] = "Nenhuma face detectada"
                recognition_result['score_similarity'] = 0.0
                recognition_result['face_detection_time'] = recognition_duration
                recognition_result['recognition_time'] = 0.0
            else:
                recognition_result['error_message'] = f"Erro no reconhecimento: {detection_result}"
                recognition_result['faces_detected'] = 0
                recognition_result['decision_accept'] = False
                recognition_result['recognized_identity'] = "Erro no reconhecimento"
                recognition_result['score_similarity'] = 0.0
                recognition_result['face_detection_time'] = recognition_duration * 0.5
                recognition_result['recognition_time'] = recognition_duration * 0.5
                
        except Exception as e:
            print(f"Erro no processamento de reconhecimento: {e}")
            recognition_result['error_message'] = f"Erro no processamento: {e}"
            recognition_result['faces_detected'] = 0
            recognition_result['decision_accept'] = False
            recognition_result['recognized_identity'] = "Erro no processamento"
            recognition_result['score_similarity'] = 0.0
            recognition_result['face_detection_time'] = 0.0
            recognition_result['recognition_time'] = 0.0
        
        # Calcula tempos de processamento
        processing_end_time = datetime.datetime.now()
        total_processing_time = (processing_end_time - processing_start_time).total_seconds()
        
        # Salva tentativa no Firebase (sempre salva, mesmo com erro)
        try:
            attempt_data = {
                'session_id': session_id,
                'image_id': image_id,
                'claimed_identity': claimed_identity,
                'true_identity': true_identity,
                'is_genuine': is_genuine,
                'decision_accept': recognition_result['decision_accept'],
                'recognized_identity': recognition_result['recognized_identity'],
                'score_similarity': recognition_result['score_similarity'],
                'liveness_decision_spoof': recognition_result['liveness_decision_spoof'],
                'error_message': recognition_result['error_message'],
                'faces_detected': recognition_result['faces_detected'],
                'face_detection_time': recognition_result['face_detection_time'],
                'recognition_time': recognition_result['recognition_time'],
                'distance_cm': distance_cm,
                'illumination': illumination,
                'notes': notes,
                'threshold_used': threshold,
                'continuous_capture': request.json.get('continuous_capture', False) if request.is_json else False,
                'capture_timestamp': request.json.get('capture_timestamp', '') if request.is_json else '',
                'processing_time_seconds': total_processing_time,
                'created_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'human_correct': None,
                'human_notes': None
            }
            
            attempt_ref = db.child("TestsModule/attempts").push(attempt_data)
            attempt_id = attempt_ref.key
            
        except Exception as e:
            print(f"Erro ao salvar tentativa no Firebase: {e}")
            attempt_id = "error_" + str(uuid.uuid4())[:8]
        
        # Atualiza contador de capturas da sessão
        try:
            current_captures = session_data.get('current_captures', 0)
            db.child(f"TestsModule/sessions/{session_id}").update({
                'current_captures': current_captures + 1
            })
        except Exception as e:
            print(f"Erro ao atualizar contador de capturas: {e}")
        
        # Determina se foi sucesso ou erro baseado no resultado
        success = recognition_result['faces_detected'] > 0 and recognition_result['decision_accept']
        
        return jsonify({
            "success": True,  # Sempre retorna True para não quebrar o frontend
            "message": "Frame capturado e processado" if success else "Frame capturado com falha no reconhecimento",
            "attempt_id": attempt_id,
            "image_path": relative_path,
            "recognition_result": recognition_result,
            "processing_success": success,
            "error_type": "no_face_detected" if recognition_result['faces_detected'] == 0 else "no_match_found" if not recognition_result['decision_accept'] else None
        })
        
    except Exception as e:
        print(f"Erro na captura de teste: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/config')
def tests_config():
    """Página de configurações do módulo de testes"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    try:
        config_data = db.child("TestsModule/config").get()
        return render_template('tests/config.html', config=config_data)
    except Exception as e:
        print(f"Erro ao carregar configurações: {e}")
        flash(f"Erro ao carregar configurações: {e}", "error")
        return redirect(url_for("tests_dashboard"))

@app.route('/tests/config/system', methods=['POST'])
def tests_config_system():
    """Salva configurações do sistema principal"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "message": "Dados inválidos"}), 400
        
        # Atualiza variáveis globais do sistema
        global global_threshold_zoom, global_threshold_normal, global_zoom_factor, global_preprocess_with_zoom
        
        if 'threshold_zoom' in data:
            global_threshold_zoom = float(data['threshold_zoom'])
            print(f"✅ Threshold zoom atualizado para: {global_threshold_zoom}")
        if 'threshold_normal' in data:
            global_threshold_normal = float(data['threshold_normal'])
            print(f"✅ Threshold normal atualizado para: {global_threshold_normal}")
        if 'global_zoom' in data:
            global_zoom_factor = float(data['global_zoom'])
            print(f"✅ Zoom global atualizado para: {global_zoom_factor}")
        if 'preprocess_zoom' in data:
            global_preprocess_with_zoom = bool(data['preprocess_zoom'])
            print(f"✅ Pré-processamento com zoom: {global_preprocess_with_zoom}")
        
        # Salva também no Firebase para persistência
        try:
            if db:
                system_config_ref = db.child("TestsModule/system_config")
                system_config_ref.set({
                    'global_threshold_zoom': global_threshold_zoom,
                    'global_threshold_normal': global_threshold_normal,
                    'global_zoom_factor': global_zoom_factor,
                    'global_preprocess_with_zoom': global_preprocess_with_zoom,
                    'updated_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                })
                print("✅ Configurações do sistema salvas no Firebase")
            else:
                print("⚠️ Firebase não disponível, configurações salvas apenas em memória")
        except Exception as e:
            print(f"⚠️ Erro ao salvar configurações no Firebase: {e}")
            # Continua mesmo se o Firebase falhar
        
        return jsonify({"success": True, "message": "Configurações do sistema atualizadas com sucesso"})
    except Exception as e:
        print(f"Erro ao salvar configurações do sistema: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/config/module', methods=['POST'])
def tests_config_module():
    """Salva configurações do módulo de testes"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "message": "Dados inválidos"}), 400
        
        # Atualiza configurações no Firebase
        config_ref = db.child("TestsModule/config")
        current_config = config_ref.get() or {}
        
        # Atualiza com novos valores
        current_config.update({
            'default_threshold': float(data.get('default_threshold', 0.6)),
            'default_zoom': float(data.get('default_zoom', 1.0)),
            'max_tolerance_seconds': int(data.get('max_tolerance_seconds', 30)),
            'auto_cleanup_days': int(data.get('auto_cleanup_days', 30)),
            'max_file_size_mb': int(data.get('max_file_size_mb', 10)),
            'allowed_extensions': data.get('allowed_extensions', 'png,jpg,jpeg'),
            'updated_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
        config_ref.set(current_config)
        
        return jsonify({"success": True, "message": "Configurações do módulo atualizadas com sucesso"})
    except Exception as e:
        print(f"Erro ao salvar configurações do módulo: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/audit')
def tests_audit():
    """Página de auditoria de tentativas - DESABILITADA"""
    flash("Módulo de auditoria externa foi desabilitado. Use a auditoria dentro das sessões.", "info")
    return redirect(url_for("tests_sessions"))
    
    try:
        # Busca todas as tentativas
        attempts_data = db.child("TestsModule/attempts").get()
        attempts = []
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt_info in attempts_data.items():
                    if attempt_info:
                        attempts.append({
                            'id': attempt_id,
                            'session_id': attempt_info.get('session_id'),
                            'claimed_identity': attempt_info.get('claimed_identity'),
                            'true_identity': attempt_info.get('true_identity'),
                            'is_genuine': attempt_info.get('is_genuine'),
                            'decision_accept': attempt_info.get('decision_accept'),
                            'recognized_identity': attempt_info.get('recognized_identity'),
                            'score_similarity': attempt_info.get('score_similarity'),
                            'error_message': attempt_info.get('error_message'),
                            'created_at': attempt_info.get('created_at', ''),
                            'human_correct': attempt_info.get('human_correct'),
                            'human_notes': attempt_info.get('human_notes')
                        })
        
        # Busca todas as sessões para o filtro
        sessions_data = db.child("TestsModule/sessions").get()
        sessions = []
        
        if sessions_data:
            if isinstance(sessions_data, dict):
                for session_id, session_info in sessions_data.items():
                    if session_info:
                        sessions.append({
                            'id': session_id,
                            'title': session_info.get('title', 'Sessão sem título'),
                            'description': session_info.get('description', ''),
                            'operator_name': session_info.get('operator_name', 'N/A'),
                            'created_at': session_info.get('created_at', 'N/A')
                        })
        
        return render_template('tests/audit.html', attempts=attempts, sessions=sessions)
    except Exception as e:
        print(f"Erro na auditoria: {e}")
        flash(f"Erro ao carregar auditoria: {e}", "error")
        return redirect(url_for("tests_dashboard"))

@app.route('/tests/attempts/<attempt_id>', methods=['GET'])
def tests_get_attempt(attempt_id):
    """Busca dados de uma tentativa específica"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Busca a tentativa no Firebase
        attempt_ref = db.child(f"TestsModule/attempts/{attempt_id}")
        attempt_data = attempt_ref.get()
        
        if attempt_data:
            # Busca dados da imagem se disponível
            image_id = attempt_data.get('image_id')
            if image_id:
                image_ref = db.child(f"TestsModule/images/{image_id}")
                image_data = image_ref.get()
                if image_data:
                    attempt_data['image_path'] = image_data.get('relative_path')
            
            return jsonify({"success": True, "attempt": attempt_data})
        else:
            return jsonify({"success": False, "message": "Tentativa não encontrada"}), 404
            
    except Exception as e:
        print(f"Erro ao buscar tentativa: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/attempts/<attempt_id>', methods=['PUT'])
def tests_update_attempt(attempt_id):
    """Atualiza uma tentativa de reconhecimento"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        data = request.get_json()
        human_correct = data.get('human_correct')
        human_notes = data.get('human_notes', '')
        
        # Atualiza no Firebase
        attempt_ref = db.child(f"TestsModule/attempts/{attempt_id}")
        attempt_data = attempt_ref.get()
        
        if attempt_data:
            attempt_data['human_correct'] = human_correct
            attempt_data['human_notes'] = human_notes
            attempt_data['updated_at'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            attempt_ref.set(attempt_data)
            return jsonify({"success": True, "message": "Tentativa atualizada com sucesso"})
        else:
            return jsonify({"success": False, "message": "Tentativa não encontrada"}), 404
            
    except Exception as e:
        print(f"Erro ao atualizar tentativa: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/attempts/<attempt_id>', methods=['DELETE'])
def tests_delete_attempt(attempt_id):
    """Exclui uma tentativa de reconhecimento"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Remove do Firebase
        attempt_ref = db.child(f"TestsModule/attempts/{attempt_id}")
        attempt_data = attempt_ref.get()
        
        if attempt_data is not None:
            # Usa delete() para compatibilidade com Firebase
            attempt_ref.delete()
            return jsonify({"success": True, "message": "Tentativa excluída com sucesso"})
        else:
            return jsonify({"success": False, "message": "Tentativa não encontrada"}), 404
            
    except Exception as e:
        print(f"Erro ao excluir tentativa: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/analysis/<session_id>')
def tests_analysis(session_id):
    """Página de análise de métricas para uma sessão"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    try:
        # Busca dados da sessão
        session_data = db.child(f"TestsModule/sessions/{session_id}").get()
        if not session_data:
            flash("Sessão não encontrada", "error")
            return redirect(url_for("tests_sessions"))
        
        # Busca tentativas da sessão
        attempts_data = db.child(f"TestsModule/attempts").get()
        attempts = []
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt_info in attempts_data.items():
                    if attempt_info and attempt_info.get('session_id') == session_id:
                        attempts.append(attempt_info)
        
        # Calcula métricas detalhadas (apenas tentativas auditadas)
        audited_attempts = [a for a in attempts if a.get('human_correct') is not None]
        metrics = calculate_detailed_metrics(audited_attempts)
        
        # Prepara dados temporais para gráficos
        time_data = {
            'timestamps': [],
            'processing_times': [],
            'face_detection_times': [],
            'recognition_times': [],
            'attempt_numbers': []
        }
        
        for i, attempt in enumerate(attempts):
            if attempt.get('created_at'):
                time_data['timestamps'].append(attempt['created_at'])
                time_data['processing_times'].append(attempt.get('processing_time_seconds', 0))
                time_data['face_detection_times'].append(attempt.get('face_detection_time', 0))
                time_data['recognition_times'].append(attempt.get('recognition_time', 0))
                time_data['attempt_numbers'].append(i + 1)
        
        # Calcula médias de tempo
        avg_processing_time = sum(time_data['processing_times']) / len(time_data['processing_times']) if time_data['processing_times'] else 0
        avg_face_detection_time = sum(time_data['face_detection_times']) / len(time_data['face_detection_times']) if time_data['face_detection_times'] else 0
        avg_recognition_time = sum(time_data['recognition_times']) / len(time_data['recognition_times']) if time_data['recognition_times'] else 0
        
        # Adiciona métricas de tempo ao objeto metrics
        metrics['avg_processing_time'] = avg_processing_time
        metrics['avg_face_detection_time'] = avg_face_detection_time
        metrics['avg_recognition_time'] = avg_recognition_time
        metrics['time_data'] = time_data
        
        return render_template('tests/analysis.html', 
                             session_id=session_id, 
                             session=session_data, 
                             metrics=metrics)
    except Exception as e:
        print(f"Erro na análise: {e}")
        flash(f"Erro ao carregar análise: {e}", "error")
        return redirect(url_for("tests_dashboard"))

@app.route('/tests/ranking')
def tests_ranking():
    """Página de ranking de equipamentos e performance geral"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    try:
        # Busca todas as sessões
        sessions_data = db.child("TestsModule/sessions").get()
        sessions = []
        
        if sessions_data:
            if isinstance(sessions_data, dict):
                for session_id, session_info in sessions_data.items():
                    if session_info:
                        sessions.append({
                            'id': session_id,
                            'title': session_info.get('title', 'Sessão sem título'),
                            'camera_model': session_info.get('camera_model', 'N/A'),
                            'network_type': session_info.get('network_type', 'N/A'),
                            'started_at': session_info.get('started_at', ''),
                            'ended_at': session_info.get('ended_at', '')
                        })
        
        # Busca todas as tentativas
        attempts_data = db.child("TestsModule/attempts").get()
        attempts = []
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt_info in attempts_data.items():
                    if attempt_info:
                        attempts.append(attempt_info)
        
        # Calcula métricas por câmera
        camera_stats = {}
        for session in sessions:
            camera = session['camera_model']
            if camera not in camera_stats:
                camera_stats[camera] = {
                    'sessions': 0,
                    'attempts': 0,
                    'successful_attempts': 0,
                    'accuracy': 0,
                    'precision': 0,
                    'recall': 0,
                    'f1_score': 0,
                    'fmr': 0,
                    'fnmr': 0,
                    'eer': 0
                }
            camera_stats[camera]['sessions'] += 1
        
        # Calcula métricas para cada câmera
        for camera, stats in camera_stats.items():
            camera_attempts = [a for a in attempts if a.get('session_id') in [s['id'] for s in sessions if s['camera_model'] == camera]]
            if camera_attempts:
                # Apenas tentativas auditadas
                audited_camera_attempts = [a for a in camera_attempts if a.get('human_correct') is not None]
                metrics = calculate_detailed_metrics(audited_camera_attempts)
                stats.update({
                    'attempts': metrics['total_attempts'],
                    'successful_attempts': metrics['successful_attempts'],
                    'accuracy': metrics['accuracy'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1_score': metrics['f1_score'],
                    'fmr': metrics['fmr'],
                    'fnmr': metrics['fnmr'],
                    'eer': metrics['eer']
                })
        
        # Calcula métricas gerais (apenas tentativas auditadas)
        audited_attempts = [a for a in attempts if a.get('human_correct') is not None]
        general_metrics = calculate_detailed_metrics(audited_attempts)
        
        # Ordena câmeras por F1-Score
        sorted_cameras = sorted(camera_stats.items(), key=lambda x: x[1]['f1_score'], reverse=True)
        
        return render_template('tests/ranking.html', 
                             cameras=sorted_cameras,
                             general_metrics=general_metrics,
                             total_sessions=len(sessions),
                             total_attempts=len(attempts))
    except Exception as e:
        print(f"Erro no ranking: {e}")
        flash(f"Erro ao carregar ranking: {e}", "error")
        return redirect(url_for("tests_dashboard"))

@app.route('/tests/cameras')
def tests_get_cameras():
    """Retorna lista de câmeras disponíveis no sistema"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        import cv2
        import time
        cameras = []
        
        print("=== DETECTANDO CÂMERAS ===")
        
        # Testa índices de 0 a 15 para detectar todas as câmeras possíveis
        for i in range(16):  # Aumentado para detectar mais câmeras
            try:
                print(f"Testando câmera índice {i}...")
                cap = cv2.VideoCapture(i)
                
                if cap.isOpened():
                    # Configura propriedades básicas
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    
                    # Testa se consegue ler um frame com timeout
                    start_time = time.time()
                    ret = False
                    frame = None
                    
                    # Tenta ler frame por até 3 segundos
                    while time.time() - start_time < 3.0:
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            break
                        time.sleep(0.1)
                    
                    if ret and frame is not None:
                        # Obtém informações da câmera
                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        fps = int(cap.get(cv2.CAP_PROP_FPS))
                        
                        # Determina o tipo de câmera baseado no índice
                        if i == 0:
                            camera_type = 'integrated'
                            camera_name = 'Câmera Integrada'
                            camera_model = 'Sistema'
                        else:
                            camera_type = 'usb'
                            camera_name = f'Câmera USB {i}'
                            camera_model = f'USB Camera {i}'
                        
                        camera_info = {
                            'id': f'camera_{i}',
                            'index': i,
                            'name': camera_name,
                            'type': camera_type,
                            'model': camera_model,
                            'resolution': f'{width}x{height}',
                            'fps': str(fps),
                            'available': True
                        }
                        
                        cameras.append(camera_info)
                        print(f"✅ Câmera {i} detectada: {camera_name} - {width}x{height} @ {fps}fps")
                    else:
                        print(f"❌ Câmera {i} não conseguiu capturar frame")
                
                cap.release()
                time.sleep(0.2)  # Pausa maior entre testes para evitar conflitos
                
            except Exception as e:
                print(f"❌ Erro ao testar câmera {i}: {e}")
                continue
        
        # Se não detectou nenhuma câmera, adiciona opções genéricas
        if not cameras:
            print("⚠️ Nenhuma câmera detectada, adicionando opções genéricas")
            cameras.extend([
                {
                    'id': 'camera_0',
                    'index': 0,
                    'name': 'Câmera Integrada',
                    'type': 'integrated',
                    'model': 'Sistema',
                    'resolution': '640x480',
                    'fps': '30',
                    'available': True
                },
                {
                    'id': 'camera_1',
                    'index': 1,
                    'name': 'Câmera USB',
                    'type': 'usb',
                    'model': 'USB Camera',
                    'resolution': '640x480',
                    'fps': '30',
                    'available': True
                }
            ])

        # Câmera IP (sempre disponível, mas não testa conexão)
        cameras.append({
            'id': 'ip',
            'index': -1,
            'name': 'Câmera IP LIA',
            'type': 'ip',
            'model': 'IP Camera',
            'resolution': '854x480',
            'fps': '30',
            'available': True
        })
        
        print(f"=== TOTAL DE CÂMERAS DETECTADAS: {len(cameras)} ===")
        for cam in cameras:
            print(f"  - {cam['name']} (ID: {cam['id']}, Índice: {cam['index']})")
        
        return jsonify({"success": True, "cameras": cameras})
    except Exception as e:
        print(f"Erro ao buscar câmeras: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/users')
def tests_get_users():
    """Retorna lista de usuários cadastrados para seleção"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        users = []
        
        # Busca usuários na tabela Students (mesma lógica da rota /attendance)
        users_data = db.child("Students").get()
        
        if users_data:
            # Se os dados forem uma lista
            if isinstance(users_data, list):
                for i, studentInfo in enumerate(users_data):
                    if studentInfo is None:
                        continue  # Pula entradas inválidas
                    users.append({
                        'id': str(i),
                        'name': studentInfo.get("name", "Sem nome"),
                        'email': studentInfo.get("email", "Sem email"),
                        'class': studentInfo.get("classes", {}),
                        'userType': studentInfo.get("userType", "Desconhecido")
                    })
            # Se os dados forem um dicionário
            elif isinstance(users_data, dict):
                for key, studentInfo in users_data.items():
                    if studentInfo is None:
                        continue
                    users.append({
                        'id': key,
                        'name': studentInfo.get("name", "Sem nome"),
                        'email': studentInfo.get("email", "Sem email"),
                        'class': studentInfo.get("classes", {}),
                        'userType': studentInfo.get("userType", "Desconhecido")
                    })
        
        return jsonify({"success": True, "users": users})
    except Exception as e:
        print(f"Erro ao buscar usuários: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/debug/firebase')
def tests_debug_firebase():
    """Debug: Lista todas as tabelas do Firebase"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Busca todas as tabelas principais
        all_data = db.get()
        tables_info = {}
        
        if all_data:
            for table_name, table_data in all_data.items():
                if isinstance(table_data, dict):
                    tables_info[table_name] = {
                        'count': len(table_data),
                        'sample_keys': list(table_data.keys())[:5]  # Primeiros 5 IDs
                    }
        
        return jsonify({"success": True, "tables": tables_info})
    except Exception as e:
        print(f"Erro ao debug Firebase: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/audit/pending/<session_id>')
def tests_audit_pending(session_id):
    """Retorna tentativas pendentes de auditoria de uma sessão"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Busca tentativas da sessão
        attempts_data = db.child("TestsModule/attempts").get()
        pending_attempts = []
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt_info in attempts_data.items():
                    if attempt_info and attempt_info.get('session_id') == session_id:
                        # Só inclui tentativas não auditadas
                        if attempt_info.get('human_correct') is None:
                            # Busca dados da imagem
                            image_id = attempt_info.get('image_id')
                            image_data = None
                            if image_id:
                                image_ref = db.child(f"TestsModule/images/{image_id}")
                                image_data = image_ref.get()
                            
                            pending_attempts.append({
                                'id': attempt_id,
                                'is_genuine': attempt_info.get('is_genuine'),
                                'decision_accept': attempt_info.get('decision_accept'),
                                'claimed_identity': attempt_info.get('claimed_identity'),
                                'true_identity': attempt_info.get('true_identity'),
                                'recognized_identity': attempt_info.get('recognized_identity'),
                                'score_similarity': attempt_info.get('score_similarity'),
                                'error_message': attempt_info.get('error_message'),
                                'created_at': attempt_info.get('created_at'),
                                'image_path': image_data.get('relative_path') if image_data else None
                            })
        
        return jsonify({
            "success": True, 
            "pending_attempts": pending_attempts
        })
    except Exception as e:
        print(f"Erro ao buscar tentativas pendentes: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/images/<path:filename>')
def tests_serve_image(filename):
    """Serve imagens de teste via upload temporário para Firebase Storage"""
    if not test_module_enabled:
        return "Módulo de testes desabilitado", 403
    
    try:
        # Busca a imagem em todos os subdiretórios de data
        base_path = os.path.join(os.getcwd(), 'data', 'recognition_tests')
        image_path = None
        
        # Lista todos os subdiretórios (datas)
        for date_dir in os.listdir(base_path):
            date_path = os.path.join(base_path, date_dir)
            if os.path.isdir(date_path):
                temp_path = os.path.join(date_path, filename)
                if os.path.exists(temp_path):
                    image_path = temp_path
                    break
        
        # Se não encontrou em nenhum subdiretório, tenta no diretório raiz
        if not image_path:
            temp_path = os.path.join(base_path, filename)
            if os.path.exists(temp_path):
                image_path = temp_path
        
        if not image_path:
            return "Imagem não encontrada", 404
        
        # Faz upload temporário para Firebase Storage
        bucket = storage.bucket()
        blob_name = f"temp_audit_images/{filename}"
        blob = bucket.blob(blob_name)
        
        # Upload da imagem
        blob.upload_from_filename(image_path)
        
        # Gera URL temporária (válida por 1 hora)
        url = blob.generate_signed_url(
            version="v4",
            expiration=datetime.timedelta(hours=1),
            method="GET"
        )
        
        # Retorna a URL da imagem
        return jsonify({
            "success": True,
            "image_url": url,
            "filename": filename
        })
            
    except Exception as e:
        print(f"Erro ao servir imagem: {e}")
        return jsonify({
            "success": False,
            "message": f"Erro ao carregar imagem: {e}"
        }), 500

@app.route('/tests/debug/audit/<session_id>')
def tests_debug_audit(session_id):
    """Debug: Verifica dados de auditoria de uma sessão"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Busca tentativas da sessão
        attempts_data = db.child("TestsModule/attempts").get()
        session_attempts = []
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt_info in attempts_data.items():
                    if attempt_info and attempt_info.get('session_id') == session_id:
                        session_attempts.append({
                            'id': attempt_id,
                            'is_genuine': attempt_info.get('is_genuine'),
                            'decision_accept': attempt_info.get('decision_accept'),
                            'human_correct': attempt_info.get('human_correct'),
                            'human_notes': attempt_info.get('human_notes'),
                            'claimed_identity': attempt_info.get('claimed_identity'),
                            'true_identity': attempt_info.get('true_identity'),
                            'recognized_identity': attempt_info.get('recognized_identity')
                        })
        
        # Calcula métricas (apenas tentativas auditadas)
        audited_session_attempts = [a for a in session_attempts if a.get('human_correct') is not None]
        metrics = calculate_detailed_metrics(audited_session_attempts)
        
        return jsonify({
            "success": True, 
            "attempts": session_attempts,
            "metrics": metrics
        })
    except Exception as e:
        print(f"Erro ao debug auditoria: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/cameras/crud')
def tests_cameras_crud():
    """CRUD de câmeras do sistema"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    try:
        # Busca câmeras cadastradas
        cameras_data = db.child("TestsModule/cameras").get()
        cameras = []
        
        if cameras_data:
            if isinstance(cameras_data, dict):
                for camera_id, camera_info in cameras_data.items():
                    if camera_info:
                        cameras.append({
                            'id': camera_id,
                            'name': camera_info.get('name', ''),
                            'type': camera_info.get('type', ''),
                            'model': camera_info.get('model', ''),
                            'resolution': camera_info.get('resolution', ''),
                            'fps': camera_info.get('fps', ''),
                            'description': camera_info.get('description', ''),
                            'active': camera_info.get('active', True)
                        })
        
        return render_template('tests/cameras_crud.html', cameras=cameras)
    except Exception as e:
        print(f"Erro no CRUD de câmeras: {e}")
        flash(f"Erro ao carregar câmeras: {e}", "error")
        return redirect(url_for("tests_dashboard"))

@app.route('/tests/cameras/new', methods=['GET', 'POST'])
def tests_new_camera():
    """Criar nova câmera"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    if request.method == 'POST':
        try:
            camera_data = {
                'name': request.form.get('name', ''),
                'type': request.form.get('type', ''),
                'model': request.form.get('model', ''),
                'resolution': request.form.get('resolution', ''),
                'fps': request.form.get('fps', ''),
                'description': request.form.get('description', ''),
                'active': request.form.get('active') == 'on',
                'created_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            # Salva no Firebase
            new_camera_ref = db.child("TestsModule/cameras").push(camera_data)
            camera_id = new_camera_ref.key
            
            flash(f"Câmera '{camera_data['name']}' criada com sucesso! ID: {camera_id}", "success")
            return redirect(url_for('tests_cameras_crud'))
            
        except Exception as e:
            print(f"Erro ao criar câmera: {e}")
            flash(f"Erro ao criar câmera: {e}", "error")
    
    return render_template('tests/new_camera.html')

@app.route('/tests/cameras/<camera_id>/edit', methods=['GET', 'POST'])
def tests_edit_camera(camera_id):
    """Editar câmera existente"""
    if not test_module_enabled:
        flash("Módulo de testes desabilitado", "warning")
        return redirect(url_for("home"))
    
    try:
        # Busca dados da câmera
        camera_data = db.child(f"TestsModule/cameras/{camera_id}").get()
        if not camera_data:
            flash("Câmera não encontrada", "error")
            return redirect(url_for("tests_cameras_crud"))
        
        if request.method == 'POST':
            try:
                updated_data = {
                    'name': request.form.get('name', ''),
                    'type': request.form.get('type', ''),
                    'model': request.form.get('model', ''),
                    'resolution': request.form.get('resolution', ''),
                    'fps': request.form.get('fps', ''),
                    'description': request.form.get('description', ''),
                    'active': request.form.get('active') == 'on',
                    'updated_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }
                
                # Atualiza no Firebase
                db.child(f"TestsModule/cameras/{camera_id}").update(updated_data)
                
                flash(f"Câmera '{updated_data['name']}' atualizada com sucesso!", "success")
                return redirect(url_for('tests_cameras_crud'))
                
            except Exception as e:
                print(f"Erro ao atualizar câmera: {e}")
                flash(f"Erro ao atualizar câmera: {e}", "error")
        
        return render_template('tests/edit_camera.html', camera=camera_data, camera_id=camera_id)
        
    except Exception as e:
        print(f"Erro ao carregar câmera: {e}")
        flash(f"Erro ao carregar câmera: {e}", "error")
        return redirect(url_for("tests_cameras_crud"))

@app.route('/tests/sessions/<session_id>/delete', methods=['POST'])
def tests_delete_session(session_id):
    """Exclui uma sessão e todos os seus registros"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Verifica se a sessão existe
        session_data = db.child(f"TestsModule/sessions/{session_id}").get()
        if not session_data:
            return jsonify({"success": False, "message": "Sessão não encontrada"}), 404
        
        # Busca todas as tentativas da sessão
        attempts_data = db.child("TestsModule/attempts").get()
        attempts_to_delete = []
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt_info in attempts_data.items():
                    if attempt_info and attempt_info.get('session_id') == session_id:
                        attempts_to_delete.append(attempt_id)
        
        # Busca todas as imagens da sessão
        images_data = db.child("TestsModule/images").get()
        images_to_delete = []
        
        if images_data:
            if isinstance(images_data, dict):
                for image_id, image_info in images_data.items():
                    if image_info and image_info.get('session_id') == session_id:
                        images_to_delete.append(image_id)
        
        # Remove tentativas
        for attempt_id in attempts_to_delete:
            try:
                db.child(f"TestsModule/attempts/{attempt_id}").delete()
            except Exception as e:
                print(f"Erro ao excluir tentativa {attempt_id}: {e}")
        
        # Remove imagens
        for image_id in images_to_delete:
            try:
                db.child(f"TestsModule/images/{image_id}").delete()
            except Exception as e:
                print(f"Erro ao excluir imagem {image_id}: {e}")
        
        # Remove a sessão
        try:
            db.child(f"TestsModule/sessions/{session_id}").delete()
        except Exception as e:
            print(f"Erro ao excluir sessão {session_id}: {e}")
            return jsonify({"success": False, "message": f"Erro ao excluir sessão: {e}"}), 500
        
        return jsonify({
            "success": True, 
            "message": f"Sessão excluída com sucesso. Removidos: {len(attempts_to_delete)} tentativas e {len(images_to_delete)} imagens"
        })
        
    except Exception as e:
        print(f"Erro ao excluir sessão: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/cameras/<camera_id>/delete', methods=['POST'])
def tests_delete_camera(camera_id):
    """Excluir câmera"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Remove do Firebase
        camera_ref = db.child(f"TestsModule/cameras/{camera_id}")
        camera_data = camera_ref.get()
        
        if camera_data is not None:
            camera_ref.delete()
            return jsonify({"success": True, "message": "Câmera excluída com sucesso"})
        else:
            return jsonify({"success": False, "message": "Câmera não encontrada"}), 404
            
    except Exception as e:
        print(f"Erro ao excluir câmera: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/tests/export/<session_id>')
def tests_export(session_id):
    """Exporta dados de uma sessão em CSV"""
    if not test_module_enabled:
        return jsonify({"success": False, "message": "Módulo de testes desabilitado"}), 403
    
    try:
        # Busca dados da sessão
        session_data = db.child(f"TestsModule/sessions/{session_id}").get()
        if not session_data:
            return jsonify({"success": False, "message": "Sessão não encontrada"}), 404
        
        # Busca tentativas da sessão
        attempts_data = db.child(f"TestsModule/attempts").get()
        attempts = []
        
        if attempts_data:
            if isinstance(attempts_data, dict):
                for attempt_id, attempt_info in attempts_data.items():
                    if attempt_info and attempt_info.get('session_id') == session_id:
                        attempts.append(attempt_info)
        
        # Cria CSV
        import csv
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Cabeçalho com informações da sessão
        writer.writerow([
            'SESSION_ID', 'SESSION_TITLE', 'SESSION_DESCRIPTION', 'OPERATOR_NAME',
            'CAMERA_MODEL', 'NETWORK_TYPE', 'POSE_TYPE', 'BACKGROUND_TYPE',
            'DEFAULT_THRESHOLD', 'DEFAULT_ZOOM', 'STARTED_AT', 'ENDED_AT',
            'ATTEMPT_ID', 'CLAIMED_IDENTITY', 'TRUE_IDENTITY', 'IS_GENUINE',
            'DECISION_ACCEPT', 'RECOGNIZED_IDENTITY', 'SCORE_SIMILARITY',
            'ERROR_MESSAGE', 'DISTANCE_CM', 'ILLUMINATION', 'NOTES',
            'THRESHOLD_USED', 'HUMAN_CORRECT', 'HUMAN_NOTES', 'CREATED_AT',
            'CONTINUOUS_CAPTURE', 'CAPTURE_TIMESTAMP', 'PROCESSING_TIME_SECONDS'
        ])
        
        # Dados
        for attempt in attempts:
            writer.writerow([
                session_id,
                session_data.get('title', ''),
                session_data.get('description', ''),
                session_data.get('operator_name', ''),
                session_data.get('camera_model', ''),
                session_data.get('network_type', ''),
                session_data.get('pose_type', ''),
                session_data.get('background_type', ''),
                session_data.get('default_threshold', ''),
                session_data.get('default_zoom', ''),
                session_data.get('started_at', ''),
                session_data.get('ended_at', ''),
                attempt.get('id', ''),
                attempt.get('claimed_identity', ''),
                attempt.get('true_identity', ''),
                attempt.get('is_genuine', ''),
                attempt.get('decision_accept', ''),
                attempt.get('recognized_identity', ''),
                attempt.get('score_similarity', ''),
                attempt.get('error_message', ''),
                attempt.get('distance_cm', ''),
                attempt.get('illumination', ''),
                attempt.get('notes', ''),
                attempt.get('threshold_used', ''),
                attempt.get('human_correct', ''),
                attempt.get('human_notes', ''),
                attempt.get('created_at', ''),
                attempt.get('continuous_capture', ''),
                attempt.get('capture_timestamp', ''),
                attempt.get('processing_time_seconds', '')
            ])
        
        # Retorna CSV
        output.seek(0)
        response = make_response(output.getvalue())
        response.headers["Content-Disposition"] = f"attachment; filename=session_{session_id}_export.csv"
        response.headers["Content-type"] = "text/csv"
        return response
        
    except Exception as e:
        print(f"Erro na exportação: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

# ==================== ROTAS PARA GERENCIAMENTO DE LABORATÓRIOS ====================

@app.route("/api/laboratories", methods=["GET"])
def get_laboratories():
    """Obtém todos os laboratórios cadastrados"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        laboratories_data = db.child("Laboratories").get()
        
        if not laboratories_data:
            return jsonify({"success": True, "laboratories": []})
        
        laboratories = []
        if isinstance(laboratories_data, dict):
            for key, lab_data in laboratories_data.items():
                if lab_data:
                    laboratories.append({
                        "id": key,
                        "code": lab_data.get("code", ""),
                        "name": lab_data.get("name", ""),
                        "description": lab_data.get("description", "")
                    })
        
        return jsonify({"success": True, "laboratories": laboratories})
        
    except Exception as e:
        print(f"Erro ao obter laboratórios: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/laboratories", methods=["POST"])
def create_laboratory():
    """Cria um novo laboratório"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        data = request.get_json()
        code = data.get("code", "").strip()
        name = data.get("name", "").strip()
        description = data.get("description", "").strip()
        
        if not code or not name:
            return jsonify({"success": False, "message": "Código e nome são obrigatórios"}), 400
        
        # Verifica se já existe um laboratório com o mesmo código
        existing_labs = db.child("Laboratories").get()
        if existing_labs:
            for lab_id, lab_data in existing_labs.items():
                if lab_data and lab_data.get("code") == code:
                    return jsonify({"success": False, "message": "Já existe um laboratório com este código"}), 400
        
        # Cria o novo laboratório
        current_time = datetime.datetime.now().isoformat()
        lab_data = {
            "code": code,
            "name": name,
            "description": description,
            "created_at": current_time
        }
        
        new_lab_ref = db.child("Laboratories").push(lab_data)
        lab_id = new_lab_ref.key
        
        return jsonify({
            "success": True, 
            "message": "Laboratório criado com sucesso",
            "laboratory": {
                "id": lab_id,
                "code": code,
                "name": name,
                "description": description
            }
        })
        
    except Exception as e:
        print(f"Erro ao criar laboratório: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/laboratories/<lab_id>", methods=["PUT"])
def update_laboratory(lab_id):
    """Atualiza um laboratório existente"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        data = request.get_json()
        code = data.get("code", "").strip()
        name = data.get("name", "").strip()
        description = data.get("description", "").strip()
        
        if not code or not name:
            return jsonify({"success": False, "message": "Código e nome são obrigatórios"}), 400
        
        # Verifica se o laboratório existe
        lab_data = db.child("Laboratories").child(lab_id).get()
        if not lab_data:
            return jsonify({"success": False, "message": "Laboratório não encontrado"}), 404
        
        # Verifica se já existe outro laboratório com o mesmo código
        existing_labs = db.child("Laboratories").get()
        if existing_labs:
            for existing_id, existing_data in existing_labs.items():
                if existing_id != lab_id and existing_data and existing_data.get("code") == code:
                    return jsonify({"success": False, "message": "Já existe um laboratório com este código"}), 400
        
        # Atualiza o laboratório
        current_time = datetime.datetime.now().isoformat()
        updated_data = {
            "code": code,
            "name": name,
            "description": description,
            "updated_at": current_time
        }
        
        db.child("Laboratories").child(lab_id).update(updated_data)
        
        return jsonify({
            "success": True, 
            "message": "Laboratório atualizado com sucesso",
            "laboratory": {
                "id": lab_id,
                "code": code,
                "name": name,
                "description": description
            }
        })
        
    except Exception as e:
        print(f"Erro ao atualizar laboratório: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/laboratories/<lab_id>", methods=["DELETE"])
def delete_laboratory(lab_id):
    """Remove um laboratório"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        # Verifica se o laboratório existe
        lab_data = db.child("Laboratories").child(lab_id).get()
        if not lab_data:
            return jsonify({"success": False, "message": "Laboratório não encontrado"}), 404
        
        # Verifica se há estudantes associados a este laboratório
        students_data = db.child("Students").get()
        if students_data:
            for student_id, student_data in students_data.items():
                if student_data and student_data.get("classes"):
                    classes = student_data.get("classes", {})
                    if isinstance(classes, dict):
                        for class_code in classes.keys():
                            if class_code == lab_data.get("code"):
                                return jsonify({
                                    "success": False, 
                                    "message": "Não é possível excluir este laboratório pois há estudantes associados a ele"
                                }), 400
        
        # Remove o laboratório
        db.child("Laboratories").child(lab_id).remove()
        
        return jsonify({"success": True, "message": "Laboratório removido com sucesso"})
        
    except Exception as e:
        print(f"Erro ao remover laboratório: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/laboratories/initialize", methods=["POST"])
def initialize_laboratories():
    """Inicializa os laboratórios padrão do sistema"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        # Verifica se já existem laboratórios
        existing_labs = db.child("Laboratories").get()
        if existing_labs:
            return jsonify({"success": False, "message": "Laboratórios já foram inicializados"}), 400
        
        # Laboratórios padrão do sistema
        default_laboratories = [
            {
                "code": "CS",
                "name": "Introdução à Ciência da Computação",
                "description": "Laboratório para disciplinas de introdução à computação"
            },
            {
                "code": "LIA",
                "name": "Laboratório de Inteligência Aplicada",
                "description": "Laboratório especializado em inteligência artificial e machine learning"
            },
            {
                "code": "LEDS",
                "name": "Laboratório de Sistemas Embarcados e Distribuídos",
                "description": "Laboratório para desenvolvimento de sistemas embarcados e distribuídos"
            },
            {
                "code": "DS",
                "name": "Ciência de Dados",
                "description": "Laboratório para análise e processamento de dados"
            }
        ]
        
        # Adiciona os laboratórios ao Firebase
        current_time = datetime.datetime.now().isoformat()
        for lab_data in default_laboratories:
            lab_data["created_at"] = current_time
            db.child("Laboratories").push(lab_data)
        
        return jsonify({
            "success": True, 
            "message": "Laboratórios padrão inicializados com sucesso",
            "count": len(default_laboratories)
        })
        
    except Exception as e:
        print(f"Erro ao inicializar laboratórios: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/get_student_classes/<student_id>", methods=["GET"])
def get_student_classes(student_id):
    """Obtém as classes de um estudante específico"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        student_data = db.child("Students").child(student_id).get()
        
        if not student_data:
            return jsonify({"success": False, "message": "Estudante não encontrado"}), 404
        
        classes = student_data.get("classes", {})
        
        return jsonify({"success": True, "classes": classes})
        
    except Exception as e:
        print(f"Erro ao obter classes do estudante: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/debug_attendance/<student_id>", methods=["GET"])
def debug_attendance(student_id):
    """Rota de debug para verificar a estrutura dos dados de presença"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        # Busca todos os dados de presença
        all_attendance = db.child("AttendanceHistory").get()
        student_attendance = db.child(f"AttendanceHistory/{student_id}").get()
        
        return jsonify({
            "success": True,
            "all_attendance_keys": list(all_attendance.keys()) if all_attendance else [],
            "student_attendance": student_attendance,
            "student_id": student_id
        })
        
    except Exception as e:
        print(f"Erro no debug: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/add_manual_attendance/<student_id>", methods=["POST"])
def add_manual_attendance(student_id):
    """Adiciona um registro manual de presença"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        data = request.json
        date = data.get('date')
        time = data.get('time')
        class_name = data.get('class')
        reason = data.get('reason', '')
        
        if not all([date, time, class_name]):
            return jsonify({"success": False, "message": "Data, horário e laboratório são obrigatórios"}), 400
        
        # Converte a data para o formato DD/MM/YYYY usado pelo sistema
        try:
            # Se a data vem no formato YYYY-MM-DD, converte para DD/MM/YYYY
            if "-" in date:
                date_obj = datetime.datetime.strptime(date, "%Y-%m-%d")
                formatted_date = date_obj.strftime("%d/%m/%Y")
            else:
                formatted_date = date
        except ValueError:
            formatted_date = date
        
        # Padroniza o horário para incluir segundos (formato HH:MM:SS)
        if len(time.split(':')) == 2:  # Se só tem HH:MM, adiciona segundos
            time_with_seconds = f"{time}:00"
        else:
            time_with_seconds = time
        
        # Cria o timestamp completo no formato usado pelo sistema (DD/MM/YYYY HH:MM:SS)
        timestamp = f"{formatted_date} {time_with_seconds}"
        
        # Cria o registro manual
        manual_record = {
            "timestamp": timestamp,
            "date": formatted_date,
            "class": class_name,
            "source": "Registro Manual",
            "student_name": data.get('student_name', ''),
            "is_manual": True,
            "manual_reason": reason,
            "added_by": "admin",  # Pode ser expandido para incluir usuário logado
            "created_at": datetime.datetime.now().isoformat()
        }
        
        # Adiciona o registro ao histórico
        history_ref = db.child(f"AttendanceHistory/{student_id}")
        new_ref = history_ref.push(manual_record)
        
        if new_ref:
            return jsonify({
                "success": True,
                "message": "Registro manual adicionado com sucesso",
                "record_id": new_ref.key
            })
        else:
            return jsonify({"success": False, "message": "Erro ao salvar registro"}), 500
            
    except Exception as e:
        print(f"Erro ao adicionar registro manual: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/disregard_attendance/<student_id>/<record_id>", methods=["POST"])
def disregard_attendance(student_id, record_id):
    """Desconsidera um registro de presença"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        data = request.json
        reason = data.get('reason', '')
        
        # Busca o registro atual
        record_ref = db.child(f"AttendanceHistory/{student_id}/{record_id}")
        current_record = record_ref.get()
        
        if not current_record:
            return jsonify({"success": False, "message": "Registro não encontrado"}), 404
        
        # Atualiza o registro com as informações de desconsideração
        updated_record = dict(current_record)
        updated_record.update({
            "is_disregarded": True,
            "disregard_reason": reason,
            "disregarded_at": datetime.datetime.now().isoformat(),
            "disregarded_by": "admin"  # Pode ser expandido para incluir usuário logado
        })
        
        # Salva o registro atualizado
        record_ref.set(updated_record)
        
        return jsonify({
            "success": True,
            "message": "Registro desconsiderado com sucesso"
        })
        
    except Exception as e:
        print(f"Erro ao desconsiderar registro: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/get_audit_status/<student_id>", methods=["GET"])
def get_audit_status(student_id):
    """
    Retorna o status de auditoria de um estudante específico
    Conta apenas registros auditáveis (com imagem)
    """
    try:
        # Busca o histórico de presenças do aluno
        history_ref = db.child(f"AttendanceHistory/{student_id}").get()
        
        if not history_ref:
            return jsonify({
                "success": True,
                "pending_count": 0,
                "total_count": 0,
                "message": "Nenhum registro encontrado"
            })
        
        pending_count = 0
        total_count = 0
        
        # Processa os registros
        if isinstance(history_ref, dict):
            for record_id, record in history_ref.items():
                if isinstance(record, dict):
                    # Verifica se o registro é auditável (tem imagem)
                    if is_auditable_record(record):
                        total_count += 1
                        audit_status = record.get("audit_status", "pending")
                        if audit_status != "audited":
                            pending_count += 1
        elif isinstance(history_ref, list):
            for record in history_ref:
                if isinstance(record, dict):
                    # Verifica se o registro é auditável (tem imagem)
                    if is_auditable_record(record):
                        total_count += 1
                        audit_status = record.get("audit_status", "pending")
                        if audit_status != "audited":
                            pending_count += 1
        
        return jsonify({
            "success": True,
            "pending_count": pending_count,
            "total_count": total_count,
            "message": f"{pending_count} registros pendentes de {total_count} auditáveis"
        })
        
    except Exception as e:
        print(f"Erro ao buscar status de auditoria: {e}")
        import traceback
        print(traceback.format_exc())
        return jsonify({
            "success": False,
            "message": f"Erro ao buscar status de auditoria: {e}"
        }), 500

def is_auditable_record(record):
    """
    Verifica se um registro é auditável (possui imagem)
    """
    try:
        # Verifica se não é um registro manual
        source = record.get("source", "")
        if source and "manual" in source.lower():
            return False
        
        # Verifica se não está desconsiderado
        if record.get("is_disregarded", False):
            return False
        
        # Verifica se tem informações de captura
        capture_info = record.get("capture_info")
        if capture_info and capture_info.get("capture_url"):
            return True
        
        # Se não tem capture_info, verifica se pode encontrar imagem correspondente
        student_name = record.get("student_name", "")
        timestamp = record.get("timestamp", "")
        
        if student_name and timestamp:
            # Busca imagem correspondente
            matching_image = find_matching_capture_image(student_name, timestamp)
            if matching_image:
                return True
        
        return False
        
    except Exception as e:
        print(f"Erro ao verificar se registro é auditável: {e}")
        return False

@app.route("/get_student_punch_clock/<student_id>", methods=["GET"])
def get_student_punch_clock(student_id):
    """Busca os dados de ponto (entrada/saída) de um estudante"""
    try:
        if not db:
            return jsonify({"success": False, "message": "Firebase não inicializado"}), 500
        
        # Busca o histórico de presenças do estudante
        attendance_data = db.child(f"AttendanceHistory/{student_id}").get()
        
        if not attendance_data:
            return jsonify({
                "success": True,
                "punch_data": {
                    "status": "Nenhum registro",
                    "first_entry": None,
                    "last_exit": None,
                    "is_open": False
                }
            })
        
        # Converte os dados para uma lista de registros (apenas os não desconsiderados)
        student_records = []
        if isinstance(attendance_data, dict):
            for record_id, record_data in attendance_data.items():
                if isinstance(record_data, dict):
                    # Ignora registros desconsiderados
                    if record_data.get("is_disregarded", False):
                        continue
                    
                    student_records.append({
                        "date": record_data.get("date", ""),
                        "timestamp": record_data.get("timestamp", ""),
                        "time": record_data.get("timestamp", "").split(" ")[1] if " " in record_data.get("timestamp", "") else "",
                        "class": record_data.get("class", ""),
                        "source": record_data.get("source", ""),
                        "is_manual": record_data.get("is_manual", False),
                        "is_disregarded": record_data.get("is_disregarded", False)
                    })
        
        if not student_records:
            return jsonify({
                "success": True,
                "punch_data": {
                    "status": "Nenhum registro",
                    "first_entry": None,
                    "last_exit": None,
                    "is_open": False
                }
            })
        
        # Função auxiliar para ordenação cronológica correta
        def parse_timestamp_for_sort(timestamp_str):
            """Converte timestamp para datetime para ordenação correta"""
            try:
                # Tenta diferentes formatos de timestamp
                formats = [
                    "%d/%m/%Y %H:%M:%S",      # 23/09/2025 14:30:00
                    "%Y-%m-%d %H:%M:%S",      # 2025-09-23 14:30:00
                    "%d/%m/%Y %H:%M",         # 23/09/2025 14:30
                    "%Y-%m-%d %H:%M",         # 2025-09-23 14:30
                ]
                
                for fmt in formats:
                    try:
                        return datetime.datetime.strptime(timestamp_str, fmt)
                    except ValueError:
                        continue
                
                # Se nenhum formato funcionar, tenta parse manual
                return datetime.datetime.fromisoformat(timestamp_str.replace(' ', 'T'))
            except:
                # Se tudo falhar, retorna datetime atual
                return datetime.datetime.now()
        
        # Ordena registros por timestamp cronológico
        student_records.sort(key=lambda x: parse_timestamp_for_sort(x["timestamp"]))
        
        # Agrupa por data (inclui registros manuais e automáticos)
        records_by_date = {}
        for record in student_records:
            date = record["date"]
            if date not in records_by_date:
                records_by_date[date] = []
            records_by_date[date].append(record)
        
        # Ordena registros dentro de cada data por timestamp cronológico
        for date in records_by_date:
            records_by_date[date].sort(key=lambda x: parse_timestamp_for_sort(x["timestamp"]))
            print(f"DEBUG: Registros ordenados para {date}:")
            for i, record in enumerate(records_by_date[date]):
                print(f"  {i+1}. {record['timestamp']} - {record.get('source', 'N/A')} - Manual: {record.get('is_manual', False)}")
        
        # Pega a data mais recente (converte para datetime para comparação correta)
        
        # Converte as datas para datetime para comparação
        date_objects = {}
        for date_str in records_by_date.keys():
            try:
                # Tenta diferentes formatos de data
                if "/" in date_str:
                    # Formato DD/MM/YYYY
                    date_obj = datetime.datetime.strptime(date_str, "%d/%m/%Y")
                elif "-" in date_str:
                    # Formato YYYY-MM-DD
                    date_obj = datetime.datetime.strptime(date_str, "%Y-%m-%d")
                else:
                    # Formato padrão
                    date_obj = datetime.datetime.strptime(date_str, "%Y-%m-%d")
                
                date_objects[date_str] = date_obj
            except ValueError:
                # Se não conseguir converter, usa a data como string
                date_objects[date_str] = datetime.datetime.min
        
        # Encontra a data mais recente
        latest_date = max(date_objects.keys(), key=lambda x: date_objects[x])
        latest_records = records_by_date[latest_date]
        
        print(f"DEBUG: Data mais recente encontrada: {latest_date}")
        print(f"DEBUG: Registros da data mais recente: {len(latest_records)}")
        
        # Ordena registros do dia por timestamp cronológico
        latest_records.sort(key=lambda x: parse_timestamp_for_sort(x["timestamp"]))
        
        print(f"DEBUG: Registros ordenados cronologicamente:")
        for i, record in enumerate(latest_records):
            print(f"  {i+1}. {record['timestamp']} - {record.get('source', 'N/A')} - Manual: {record.get('is_manual', False)}")
        
        # Primeira entrada do dia (registro mais antigo)
        first_entry = latest_records[0]
        
        # Última saída do dia (registro mais recente)
        last_exit = latest_records[-1]
        
        print(f"DEBUG: Primeira entrada: {first_entry['timestamp']} - {first_entry.get('source', 'N/A')}")
        print(f"DEBUG: Última saída: {last_exit['timestamp']} - {last_exit.get('source', 'N/A')}")
        
        # Determina se está em aberto (apenas uma entrada no dia)
        is_open = len(latest_records) == 1
        
        # Calcula a duração em minutos
        def parse_timestamp(timestamp_str):
            """Função auxiliar para fazer parse de timestamp em diferentes formatos"""
            # Lista de formatos possíveis
            formats = [
                "%Y-%m-%d %H:%M:%S",      # 2025-09-23 16:20:04
                "%d/%m/%Y %H:%M:%S",      # 23/09/2025 16:20:04
                "%Y-%m-%d %H:%M",         # 2025-09-23 16:20
                "%d/%m/%Y %H:%M",         # 23/09/2025 16:20
                "%Y-%m-%dT%H:%M:%S",      # 2025-09-23T16:20:04
                "%d/%m/%YT%H:%M",         # 23/09/2025T18:01
            ]
            
            for fmt in formats:
                try:
                    return datetime.datetime.strptime(timestamp_str, fmt)
                except ValueError:
                    continue
            
            # Se nenhum formato funcionar, tenta fromisoformat
            try:
                return datetime.datetime.fromisoformat(timestamp_str.replace(' ', 'T'))
            except ValueError:
                # Último recurso: tenta parse manual
                try:
                    # Remove caracteres especiais e tenta parse
                    clean_timestamp = timestamp_str.replace('T', ' ').replace('/', '-')
                    return datetime.datetime.fromisoformat(clean_timestamp)
                except:
                    # Se tudo falhar, retorna datetime atual
                    print(f"AVISO: Não foi possível fazer parse do timestamp: {timestamp_str}")
                    return datetime.datetime.now()
        
        entry_datetime = parse_timestamp(first_entry["timestamp"])
        exit_datetime = parse_timestamp(last_exit["timestamp"])
        
        # Verifica se é a data atual
        today = datetime.datetime.now().strftime("%d/%m/%Y")
        is_today = latest_date == today
        
        # Calcula a duração
        if is_open:
            # Se o ponto está em aberto, calcula duração até agora
            current_time = datetime.datetime.now()
            duration_minutes = int((current_time - entry_datetime).total_seconds() / 60)
        else:
            # Se o ponto está fechado, calcula duração entre entrada e saída
            duration_minutes = int((exit_datetime - entry_datetime).total_seconds() / 60)
        
        # Formata a duração
        hours = duration_minutes // 60
        minutes = duration_minutes % 60
        
        if is_open:
            if is_today:
                formatted_duration = f"{hours}h {minutes}min (dia atual)"
            else:
                formatted_duration = f"{hours}h {minutes}min (em aberto)"
        else:
            formatted_duration = f"{hours}h {minutes}min"
        
        punch_data = {
            "status": "EM ABERTO" if is_open else "Fechado",
            "date": latest_date,
            "entry_time": first_entry["time"],
            "exit_time": last_exit["time"] if not is_open else None,
            "entry_class": first_entry["class"],
            "exit_class": last_exit["class"] if not is_open else None,
            "entry_source": first_entry["source"],
            "exit_source": last_exit["source"] if not is_open else None,
            "is_open": is_open,
            "is_today": is_today,
            "total_records": len(latest_records),
            "duration_minutes": duration_minutes,
            "formatted_duration": formatted_duration,
            "first_entry": {
                "time": first_entry["time"],
                "class": first_entry["class"],
                "source": first_entry["source"]
            },
            "last_exit": {
                "time": last_exit["time"],
                "class": last_exit["class"],
                "source": last_exit["source"]
            } if not is_open else None
        }
        
        return jsonify({
            "success": True,
            "punch_data": punch_data
        })
        
    except Exception as e:
        print(f"Erro ao buscar dados de ponto do estudante: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
