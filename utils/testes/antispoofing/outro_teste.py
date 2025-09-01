import cv2
import numpy as np
import os
import time
from threading import Thread, Lock
try:
    import onnxruntime as ort
except ImportError:
    print("Erro: onnxruntime não encontrado. Instalando...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "onnxruntime"])
    import onnxruntime as ort

from ultralytics import YOLO
from ultralytics.utils import LOGGER  

LOGGER.setLevel(50)

# Verificar se os modelos existem
model_path = "models/anti-spoof-mn3.onnx"
yolo_model_path = "models/yolov8n.pt"

if not os.path.exists(model_path):
    print(f"Erro: Modelo ONNX não encontrado: {model_path}")
    exit(1)

try:
    session = ort.InferenceSession(model_path)
    print(f"Modelo ONNX carregado: {model_path}")
except Exception as e:
    print(f"Erro ao carregar modelo ONNX: {e}")
    exit(1)

try:
    yolo_model = YOLO(yolo_model_path, verbose=False)
    print(f"Modelo YOLO carregado: {yolo_model_path}")
except Exception as e:
    print(f"Erro ao carregar modelo YOLO: {e}")
    exit(1)

# Carregar detector de faces do OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_cascade.empty():
    print("Erro: Não foi possível carregar o detector de faces!")
    exit(1)
print("Detector de faces carregado com sucesso!")

# Variáveis globais para detecção em paralelo
phone_detection_lock = Lock()
current_phones = []
phone_detection_active = True
phone_detection_frequency = 0.1  # Detectar celulares a cada 100ms

def preprocess(img):
    """Preprocess image for the anti-spoof model"""
    img = cv2.resize(img, (128, 128))  
    img = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0  # Normalize
    img = np.expand_dims(img, axis=0) 
    return img

def detect_faces(frame):
    """Detecta faces na imagem usando OpenCV Cascade"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    return faces

def detect_phones_robust(frame):
    """Detecção robusta de celulares usando múltiplas estratégias"""
    phones = []
    
    try:
        # Estratégia 1: YOLO Detection (principal)
        results = yolo_model(frame, conf=0.3, iou=0.5)  # Reduzir threshold para maior sensibilidade
        
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                if cls_id == 67:  # Class ID 67 = "Cell Phone" in COCO dataset
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].item())
                    phones.append({
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': conf,
                        'method': 'YOLO'
                    })
        
        # Estratégia 2: Detecção por forma e proporção (backup)
        phones.extend(detect_phones_by_shape(frame))
        
        # Estratégia 3: Detecção por cor e textura (backup)
        phones.extend(detect_phones_by_color_texture(frame))
        
        # Estratégia 4: Detecção por movimento (se aplicável)
        phones.extend(detect_phones_by_motion(frame))
        
    except Exception as e:
        print(f"Erro na detecção robusta de celulares: {e}")
    
    return phones

def detect_phones_by_shape(frame):
    """Detecta celulares por forma retangular e proporção"""
    phones = []
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Detectar bordas
        edges = cv2.Canny(blurred, 50, 150)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:  # Filtrar contornos pequenos
                x, y, w, h = cv2.boundingRect(contour)
                
                # Verificar proporção típica de celular (altura > largura)
                aspect_ratio = h / w if w > 0 else 0
                if 1.2 < aspect_ratio < 3.0:  # Proporção típica de celular
                    # Verificar se é retangular
                    rect_area = w * h
                    contour_area = cv2.contourArea(contour)
                    if contour_area / rect_area > 0.7:  # Pelo menos 70% retangular
                        phones.append({
                            'bbox': (x, y, x + w, y + h),
                            'confidence': 0.4,  # Confiança média
                            'method': 'Shape'
                        })
    except Exception as e:
        print(f"Erro na detecção por forma: {e}")
    
    return phones

def detect_phones_by_color_texture(frame):
    """Detecta celulares por cor e textura"""
    phones = []
    try:
        # Converter para HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Detectar regiões com cores típicas de telas (preto, branco, azul)
        # Máscara para telas pretas
        lower_black = np.array([0, 0, 0])
        upper_black = np.array([180, 255, 50])
        mask_black = cv2.inRange(hsv, lower_black, upper_black)
        
        # Máscara para telas brancas/brilhantes
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])
        mask_white = cv2.inRange(hsv, lower_white, upper_white)
        
        # Máscara para telas azuis
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([130, 255, 255])
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
        
        # Combinar máscaras
        mask_combined = cv2.bitwise_or(mask_black, cv2.bitwise_or(mask_white, mask_blue))
        
        # Encontrar contornos
        contours, _ = cv2.findContours(mask_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 2000:  # Área mínima para ser um celular
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = h / w if w > 0 else 0
                
                if 1.0 < aspect_ratio < 2.5:  # Proporção típica
                    phones.append({
                        'bbox': (x, y, x + w, y + h),
                        'confidence': 0.3,
                        'method': 'Color'
                    })
    except Exception as e:
        print(f"Erro na detecção por cor: {e}")
    
    return phones

def detect_phones_by_motion(frame):
    """Detecta celulares por movimento (placeholder para implementação futura)"""
    # Esta função pode ser implementada para detectar movimento de celulares
    # Por enquanto, retorna lista vazia
    return []

def phone_detection_thread():
    """Thread dedicada para detecção contínua de celulares"""
    global current_phones, phone_detection_active
    
    while phone_detection_active:
        try:
            # Esta thread será alimentada com frames do loop principal
            time.sleep(phone_detection_frequency)
        except Exception as e:
            print(f"Erro na thread de detecção de celulares: {e}")

def merge_phone_detections(phones_list):
    """Combina múltiplas detecções de celulares, removendo duplicatas"""
    if not phones_list:
        return []
    
    merged = []
    used_areas = []
    
    for phone in phones_list:
        x1, y1, x2, y2 = phone['bbox']
        current_area = (x2 - x1) * (y2 - y1)
        
        # Verificar se esta detecção se sobrepõe significativamente com alguma existente
        is_duplicate = False
        for used_area in used_areas:
            used_x1, used_y1, used_x2, used_y2 = used_area['bbox']
            used_area_size = (used_x2 - used_x1) * (used_y2 - used_y1)
            
            # Calcular sobreposição
            overlap_x1 = max(x1, used_x1)
            overlap_y1 = max(y1, used_y1)
            overlap_x2 = min(x2, used_x2)
            overlap_y2 = min(y2, used_y2)
            
            if overlap_x2 > overlap_x1 and overlap_y2 > overlap_y1:
                overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
                overlap_ratio = overlap_area / min(current_area, used_area_size)
                
                if overlap_ratio > 0.5:  # Mais de 50% de sobreposição
                    is_duplicate = True
                    # Manter a detecção com maior confiança
                    if phone['confidence'] > used_area['confidence']:
                        used_area.update(phone)
                    break
        
        if not is_duplicate:
            merged.append(phone)
            used_areas.append(phone)
    
    return merged

def is_face_in_phone_zone(face_bbox, phone_bboxes):
    """Verifica se uma face está dentro de uma zona de celular"""
    fx, fy, fw, fh = face_bbox
    face_center_x = fx + fw // 2
    face_center_y = fy + fh // 2
    
    for phone in phone_bboxes:
        px1, py1, px2, py2 = phone['bbox']
        
        # Verificar se o centro da face está dentro da zona do celular
        if px1 <= face_center_x <= px2 and py1 <= face_center_y <= py2:
            return True
        
        # Verificar sobreposição significativa
        overlap_x1 = max(fx, px1)
        overlap_y1 = max(fy, py1)
        overlap_x2 = min(fx + fw, px2)
        overlap_y2 = min(fy + fh, py2)
        
        if overlap_x2 > overlap_x1 and overlap_y2 > overlap_y1:
            overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
            face_area = fw * fh
            overlap_ratio = overlap_area / face_area
            
            if overlap_ratio > 0.3:  # Mais de 30% da face sobreposta
                return True
    
    return False

# Tentar diferentes índices de câmera
camera_indices = [0, 1, 2]
cap = None

for camera_id in camera_indices:
    cap = cv2.VideoCapture(camera_id)
    if cap.isOpened():
        print(f"Câmera inicializada com sucesso (ID: {camera_id})")
        break

if cap is None or not cap.isOpened():
    print("Erro: Não foi possível abrir nenhuma câmera!")
    exit(1)

# Configurar brilho da câmera
default_brightness = cap.get(cv2.CAP_PROP_BRIGHTNESS)
cap.set(cv2.CAP_PROP_BRIGHTNESS, default_brightness-20)

print("=== Anti-Spoofing SUPER ROBUSTO - Foco em Detecção de Celulares ===")
print("Controles:")
print("- Pressione 'q' para sair")
print("- Pressione 's' para salvar screenshot")
print("- Pressione 'r' para resetar estatísticas")
print("- Pressione 'd' para modo debug (mostrar todas as detecções)")
print()

# Estatísticas
total_frames = 0
real_faces = 0
fake_faces = 0
phones_detected = 0
no_detection = 0
debug_mode = False

# Histórico de detecções para estabilidade
phone_detection_history = []
max_history = 5

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Erro ao capturar frame")
        break
    
    frame = cv2.flip(frame, 1)
    total_frames += 1
    
    # DETECÇÃO SUPER ROBUSTA DE CELULARES
    all_phone_detections = detect_phones_robust(frame)
    
    # Combinar detecções e remover duplicatas
    merged_phones = merge_phone_detections(all_phone_detections)
    
    # Adicionar ao histórico para estabilidade
    phone_detection_history.append(merged_phones)
    if len(phone_detection_history) > max_history:
        phone_detection_history.pop(0)
    
    # Determinar se há celulares baseado no histórico (reduzir falsos positivos)
    phones_in_history = sum(len(phones) for phones in phone_detection_history)
    has_phones = phones_in_history >= 2  # Pelo menos 2 detecções no histórico
    
    if has_phones:
        # Celular detectado - marcar como FAKE e não processar faces
        phones_detected += 1
        
        # Mostrar todas as detecções se em modo debug
        if debug_mode:
            for i, phone in enumerate(merged_phones):
                x1, y1, x2, y2 = phone['bbox']
                conf = phone['confidence']
                method = phone['method']
                
                # Cores diferentes para diferentes métodos
                if method == 'YOLO':
                    color = (0, 0, 255)  # Vermelho
                elif method == 'Shape':
                    color = (0, 255, 255)  # Amarelo
                elif method == 'Color':
                    color = (255, 0, 255)  # Magenta
                else:
                    color = (255, 255, 0)  # Ciano
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{method} ({conf:.2f})", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            # Mostrar apenas a detecção mais confiável
            if merged_phones:
                best_phone = max(merged_phones, key=lambda x: x['confidence'])
                x1, y1, x2, y2 = best_phone['bbox']
                conf = best_phone['confidence']
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f"CELULAR ({conf:.2f})", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Mostrar status de FAKE por causa do celular
        cv2.putText(frame, "FAKE (Celular detectado)", (30, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.putText(frame, "Nenhuma face processada", (30, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        print(f"Frame {total_frames}: CELULAR DETECTADO - FAKE (Métodos: {[p['method'] for p in merged_phones]})")
        
    else:
        # Se não há celulares, detectar faces
        faces = detect_faces(frame)
        
        if len(faces) > 0:
            # Processar cada face detectada
            for (x, y, w, h) in faces:
                # Verificar se a face está em zona de celular (mesmo que celulares não tenham sido detectados ainda)
                face_in_phone_zone = is_face_in_phone_zone((x, y, w, h), merged_phones)
                
                if face_in_phone_zone:
                    # Face está em zona de celular - marcar como FAKE
                    fake_faces += 1
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(frame, "FAKE (Zona de celular)", (x, y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    print(f"Frame {total_frames}: FAKE - Face em zona de celular")
                else:
                    # Extrair região da face
                    face_region = frame[y:y+h, x:x+w]
                    
                    if face_region.size > 0:
                        try:
                            # Preprocessar e fazer inferência
                            img = preprocess(face_region)
                            input_name = session.get_inputs()[0].name
                            output = session.run(None, {input_name: img})[0]
                            
                            is_real = output[0][0] < 0.5  
                            confidence = output[0][0]
                            
                            if is_real:
                                real_faces += 1
                                color = (0, 255, 0)  # Verde
                                status = "REAL"
                            else:
                                fake_faces += 1
                                color = (0, 0, 255)  # Vermelho
                                status = "FAKE"
                            
                            # Desenhar bounding box da face
                            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                            cv2.putText(frame, f"{status} ({confidence:.3f})", 
                                      (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                            
                            print(f"Frame {total_frames}: {status} - Conf: {confidence:.3f}")
                            
                        except Exception as e:
                            print(f"Erro na inferência da face: {e}")
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                            cv2.putText(frame, "ERRO", (x, y - 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        else:
            no_detection += 1
            cv2.putText(frame, "NENHUMA FACE DETECTADA", (200, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            print(f"Frame {total_frames}: Nenhuma face detectada")
    
    # Mostrar estatísticas na tela
    cv2.putText(frame, f"Frames: {total_frames}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Real: {real_faces} | Fake: {fake_faces}", (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Celulares: {phones_detected} | Sem detecção: {no_detection}", (10, 90), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    if debug_mode:
        cv2.putText(frame, "MODO DEBUG ATIVO", (10, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Anti-Spoofing Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"antispofing_robust_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Screenshot salvo: {filename}")
    elif key == ord('r'):
        # Resetar estatísticas
        total_frames = 0
        real_faces = 0
        fake_faces = 0
        phones_detected = 0
        no_detection = 0
        phone_detection_history.clear()
        print("Estatísticas resetadas!")
    elif key == ord('d'):
        # Alternar modo debug
        debug_mode = not debug_mode
        print(f"Modo debug: {'ATIVADO' if debug_mode else 'DESATIVADO'}")

# Parar thread de detecção
phone_detection_active = False

cap.release()
cv2.destroyAllWindows()

# Relatório final
print("\n" + "="*50)
print("RELATÓRIO FINAL - DETECÇÃO SUPER ROBUSTA")
print("="*50)
print(f"Total de frames processados: {total_frames}")
print(f"Faces reais detectadas: {real_faces}")
print(f"Faces fake detectadas: {fake_faces}")
print(f"Celulares detectados: {phones_detected}")
print(f"Frames sem detecção: {no_detection}")

if real_faces + fake_faces > 0:
    real_percentage = (real_faces / (real_faces + fake_faces)) * 100
    fake_percentage = (fake_faces / (real_faces + fake_faces)) * 100
    print(f"Taxa de faces reais: {real_percentage:.1f}%")
    print(f"Taxa de faces fake: {fake_percentage:.1f}%")

print("="*50)
print("Programa finalizado.")