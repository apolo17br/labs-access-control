# -*- coding: utf-8 -*-
"""
Anti-Spoofing Detection Implementation
Baseado no código original do Minivision
Adaptado para uso com câmera local
"""

import os
import cv2
import math
import torch
import numpy as np
import torch.nn.functional as F
import time
from datetime import datetime

# Simulação dos módulos necessários (você precisará implementar ou instalar)
try:
    from src.model_lib.MiniFASNet import MiniFASNetV1, MiniFASNetV2, MiniFASNetV1SE, MiniFASNetV2SE
    from src.data_io import transform as trans
    from src.utility import get_kernel, parse_model_name
except ImportError:
    # Fallback para implementação simplificada
    print("Módulos originais não encontrados. Usando implementação simplificada.")
    
    # Simulação das classes necessárias
    class MiniFASNetV1(torch.nn.Module):
        def __init__(self, conv6_kernel=7):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 64, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(64, 128, 3, padding=1)
            self.conv3 = torch.nn.Conv2d(128, 256, 3, padding=1)
            self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
            self.fc = torch.nn.Linear(256, 2)
            
        def forward(self, x):
            x = F.relu(self.conv1(x))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.conv2(x))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.conv3(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x
    
    class MiniFASNetV2(MiniFASNetV1):
        pass
    
    class MiniFASNetV1SE(MiniFASNetV1):
        pass
    
    class MiniFASNetV2SE(MiniFASNetV1):
        pass
    
    # Simulação das funções utilitárias
    def get_kernel(h_input, w_input):
        return 7
    
    def parse_model_name(model_name):
        # Simulação do parsing do nome do modelo
        return 80, 80, 'MiniFASNetV2', 0
    
    # Simulação das transformações
    class Compose:
        def __init__(self, transforms):
            self.transforms = transforms
            
        def __call__(self, img):
            for t in self.transforms:
                img = t(img)
            return img
    
    class ToTensor:
        def __call__(self, img):
            if isinstance(img, np.ndarray):
                img = torch.from_numpy(img.transpose((2, 0, 1))).float()
            return img / 255.0
    
    # Criar módulo trans simulado
    class TransModule:
        pass
    
    trans = TransModule()
    trans.Compose = Compose
    trans.ToTensor = ToTensor

MODEL_MAPPING = {
    'MiniFASNetV1': MiniFASNetV1,
    'MiniFASNetV2': MiniFASNetV2,
    'MiniFASNetV1SE': MiniFASNetV1SE,
    'MiniFASNetV2SE': MiniFASNetV2SE
}

class Detection:
    """Classe para detecção de faces usando RetinaFace"""
    
    def __init__(self):
        # Tentar carregar o modelo RetinaFace
        try:
            caffemodel = "./resources/detection_model/Widerface-RetinaFace.caffemodel"
            deploy = "./resources/detection_model/deploy.prototxt"
            
            if os.path.exists(caffemodel) and os.path.exists(deploy):
                self.detector = cv2.dnn.readNetFromCaffe(deploy, caffemodel)
                self.use_dnn = True
            else:
                print("Modelos RetinaFace não encontrados. Usando OpenCV face detection.")
                self.use_dnn = False
                self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        except Exception as e:
            print(f"Erro ao carregar modelo de detecção: {e}")
            print("Usando OpenCV face detection como fallback.")
            self.use_dnn = False
            self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        self.detector_confidence = 0.6

    def get_bbox(self, img):
        """Detecta faces e retorna bounding boxes"""
        if self.use_dnn:
            return self._get_bbox_dnn(img)
        else:
            return self._get_bbox_opencv(img)
    
    def _get_bbox_dnn(self, img):
        """Detecção usando DNN (RetinaFace)"""
        height, width = img.shape[0], img.shape[1]
        aspect_ratio = width / height
        
        if img.shape[1] * img.shape[0] >= 192 * 192:
            img = cv2.resize(img,
                           (int(192 * math.sqrt(aspect_ratio)),
                            int(192 / math.sqrt(aspect_ratio))), interpolation=cv2.INTER_LINEAR)

        blob = cv2.dnn.blobFromImage(img, 1, mean=(104, 117, 123))
        self.detector.setInput(blob, 'data')
        out = self.detector.forward('detection_out').squeeze()
        
        if len(out.shape) == 1:
            out = out.reshape(1, -1)
            
        max_conf_index = np.argmax(out[:, 2])
        left, top, right, bottom = out[max_conf_index, 3]*width, out[max_conf_index, 4]*height, \
                                   out[max_conf_index, 5]*width, out[max_conf_index, 6]*height
        bbox = [int(left), int(top), int(right-left+1), int(bottom-top+1)]
        return bbox
    
    def _get_bbox_opencv(self, img):
        """Detecção usando OpenCV Cascade"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            # Retorna a face com maior área
            areas = [w * h for (x, y, w, h) in faces]
            max_area_idx = np.argmax(areas)
            x, y, w, h = faces[max_area_idx]
            return [x, y, w, h]
        else:
            return None

class AntiSpoofPredict(Detection):
    """Classe principal para predição de anti-spoofing"""
    
    def __init__(self, device_id=0):
        super(AntiSpoofPredict, self).__init__()
        self.device = torch.device("cuda:{}".format(device_id)
                                   if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_loaded = False
        print(f"Usando dispositivo: {self.device}")

    def _load_model(self, model_path):
        """Carrega o modelo de anti-spoofing"""
        try:
            # Define model
            model_name = os.path.basename(model_path)
            h_input, w_input, model_type, _ = parse_model_name(model_name)
            self.kernel_size = get_kernel(h_input, w_input)
            self.model = MODEL_MAPPING[model_type](conv6_kernel=self.kernel_size).to(self.device)

            # Load model weight
            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location=self.device)
                keys = iter(state_dict)
                first_layer_name = keys.__next__()
                if first_layer_name.find('module.') >= 0:
                    from collections import OrderedDict
                    new_state_dict = OrderedDict()
                    for key, value in state_dict.items():
                        name_key = key[7:]
                        new_state_dict[name_key] = value
                    self.model.load_state_dict(new_state_dict)
                else:
                    self.model.load_state_dict(state_dict)
                self.model_loaded = True
                print(f"Modelo carregado: {model_path}")
            else:
                print(f"Modelo não encontrado: {model_path}")
                print("Usando modelo simulado para demonstração.")
                self.model = MODEL_MAPPING['MiniFASNetV2'](conv6_kernel=7).to(self.device)
                self.model_loaded = True
        except Exception as e:
            print(f"Erro ao carregar modelo: {e}")
            print("Usando modelo simulado para demonstração.")
            self.model = MODEL_MAPPING['MiniFASNetV2'](conv6_kernel=7).to(self.device)
            self.model_loaded = True

    def predict(self, img, model_path=None):
        """Prediz se a face é real ou fake"""
        if not self.model_loaded and model_path:
            self._load_model(model_path)
        elif not self.model_loaded:
            # Carregar modelo simulado se nenhum modelo foi especificado
            self.model = MODEL_MAPPING['MiniFASNetV2'](conv6_kernel=7).to(self.device)
            self.model_loaded = True
        
        # Preprocessamento da imagem
        test_transform = trans.Compose([
            trans.ToTensor(),
        ])
        
        # Redimensionar para o tamanho esperado pelo modelo
        img_resized = cv2.resize(img, (80, 80))
        img_tensor = test_transform(img_resized)
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        # Predição
        self.model.eval()
        with torch.no_grad():
            result = self.model.forward(img_tensor)
            result = F.softmax(result, dim=1).cpu().numpy()
        
        return result

class AntiSpoofingCamera:
    """Classe para usar anti-spoofing com câmera"""
    
    def __init__(self, model_path=None, device_id=0):
        self.predictor = AntiSpoofPredict(device_id)
        self.model_path = model_path
        self.cap = None
        self.running = False
        
        # Estatísticas
        self.total_frames = 0
        self.real_faces = 0
        self.fake_faces = 0
        self.no_faces = 0
        
        print("=== Anti-Spoofing Camera System ===")
        print("Controles:")
        print("- Pressione 'q' para sair")
        print("- Pressione 's' para salvar screenshot")
        print("- Pressione 'r' para resetar estatísticas")
        print()
    
    def start_camera(self, camera_id=0):
        """Inicia a câmera"""
        self.cap = cv2.VideoCapture(camera_id)
        self.cap.set(3, 640)
        self.cap.set(4, 480)
        
        if not self.cap.isOpened():
            print("Erro: Não foi possível abrir a câmera!")
            return False
        
        print("Câmera inicializada com sucesso!")
        return True
    
    def process_frame(self, frame):
        """Processa um frame para detecção de anti-spoofing"""
        try:
            # Detectar face
            bbox = self.predictor.get_bbox(frame)
            
            if bbox is not None:
                x, y, w, h = bbox
                
                # Extrair região da face
                face_region = frame[y:y+h, x:x+w]
                
                if face_region.size > 0:
                    # Predição de anti-spoofing
                    result = self.predictor.predict(face_region, self.model_path)
                    
                    # Interpretar resultado
                    fake_prob = result[0][0]  # Probabilidade de ser fake
                    real_prob = result[0][1]  # Probabilidade de ser real
                    
                    is_real = real_prob > fake_prob
                    confidence = max(real_prob, fake_prob)
                    
                    # Atualizar estatísticas
                    if is_real:
                        self.real_faces += 1
                        color = (0, 255, 0)  # Verde
                        status = "REAL"
                    else:
                        self.fake_faces += 1
                        color = (0, 0, 255)  # Vermelho
                        status = "FAKE"
                    
                    # Desenhar resultados
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, f"{status} ({confidence:.2f})", 
                              (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    return frame, status, confidence
                else:
                    self.no_faces += 1
                    cv2.putText(frame, "FACE INVÁLIDA", (x, y - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                self.no_faces += 1
                cv2.putText(frame, "NENHUMA FACE DETECTADA", (200, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            return frame, "NO_FACE", 0.0
            
        except Exception as e:
            print(f"Erro no processamento: {e}")
            return frame, "ERROR", 0.0
    
    def run(self):
        """Executa o loop principal da câmera"""
        if not self.start_camera():
            return
        
        self.running = True
        start_time = time.time()
        
        print("Iniciando detecção de anti-spoofing...")
        print("Pressione 'q' para sair")
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("Erro ao capturar frame")
                break
            
            self.total_frames += 1
            
            # Processar frame
            processed_frame, status, confidence = self.process_frame(frame)
            
            # Adicionar informações na tela
            elapsed_time = time.time() - start_time
            fps = self.total_frames / elapsed_time if elapsed_time > 0 else 0
            
            cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(processed_frame, f"Real: {self.real_faces} | Fake: {self.fake_faces}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Mostrar frame
            cv2.imshow("Anti-Spoofing Detection", processed_frame)
            
            # Processar teclas
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"antispofing_{timestamp}.jpg"
                cv2.imwrite(filename, processed_frame)
                print(f"Screenshot salvo: {filename}")
            elif key == ord('r'):
                self.reset_stats()
        
        # Limpeza
        self.cap.release()
        cv2.destroyAllWindows()
        
        # Relatório final
        self.print_final_report(start_time)
    
    def reset_stats(self):
        """Reseta as estatísticas"""
        self.total_frames = 0
        self.real_faces = 0
        self.fake_faces = 0
        self.no_faces = 0
        print("Estatísticas resetadas!")
    
    def print_final_report(self, start_time):
        """Imprime relatório final"""
        total_time = time.time() - start_time
        avg_fps = self.total_frames / total_time if total_time > 0 else 0
        
        print("\n" + "="*50)
        print("RELATÓRIO FINAL")
        print("="*50)
        print(f"Tempo total: {total_time:.2f} segundos")
        print(f"Frames processados: {self.total_frames}")
        print(f"FPS médio: {avg_fps:.2f}")
        print(f"Faces reais detectadas: {self.real_faces}")
        print(f"Faces fake detectadas: {self.fake_faces}")
        print(f"Frames sem face: {self.no_faces}")
        
        if self.real_faces + self.fake_faces > 0:
            real_percentage = (self.real_faces / (self.real_faces + self.fake_faces)) * 100
            fake_percentage = (self.fake_faces / (self.real_faces + self.fake_faces)) * 100
            print(f"Taxa de faces reais: {real_percentage:.1f}%")
            print(f"Taxa de faces fake: {fake_percentage:.1f}%")
        
        print("="*50)

def main():
    """Função principal"""
    print("=== Sistema de Anti-Spoofing Avançado ===")
    print("Este sistema usa modelos especializados para detecção de spoofing.")
    print()
    
    # Configurações
    model_path = r"C:\Users\Caio Soares\Documents\Visual Studio 2024\Cursor\new-cursor-lia-maio01\labs-access-control\models\2.7_80x80_MiniFASNetV2.pth"
    
    # Verificar se o modelo existe
    if not os.path.exists(model_path):
        print(f"Modelo não encontrado: {model_path}")
        print("Usando modelo simulado para demonstração.")
        model_path = None
    else:
        print(f"Modelo encontrado: {model_path}")
    
    device_id = 0  # GPU 0 ou CPU
    
    try:
        # Criar instância
        anti_spoofing = AntiSpoofingCamera(model_path, device_id)
        
        # Executar
        anti_spoofing.run()
        
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário")
    except Exception as e:
        print(f"Erro: {e}")
        print("Verifique se sua câmera está funcionando corretamente")

if __name__ == "__main__":
    main()
