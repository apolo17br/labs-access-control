import math
import time
import os
import cv2
import cvzone
from ultralytics import YOLO

from cvzone.FaceDetectionModule import FaceDetector

class LivenessDetection:
    def __init__(self):
        self.confidence = 0.6
        self.cap = cv2.VideoCapture(0)
        self.cap.set(3, 640)
        self.cap.set(4, 480)
        self.detector = FaceDetector()
        
        # Verificar se o modelo existe
        model_path = "models/l_version_1_300.pt"
        if os.path.exists(model_path):
            self.model = YOLO(model_path)
            self.classNames = ["fake", "real"]
        else:
            print(f"Modelo {model_path} não encontrado!")
            self.model = None
            
    def collect_data(self, class_id, output_folder="Dataset/DataCollect"):
        """
        Coleta dados para treinamento
        class_id: 0 para fake, 1 para real
        """
        os.makedirs(output_folder, exist_ok=True)
        
        confidence = 0.8
        blur_threshold = 35
        offset_percentage_w = 10
        offset_percentage_h = 20
        floating_point = 6
        
        print(f"Coletando dados para classe: {'fake' if class_id == 0 else 'real'}")
        print("Pressione 's' para salvar, 'q' para sair")
        
        while True:
            success, img = self.cap.read()
            if not success:
                print("Erro ao capturar frame")
                break
                
            img_out = img.copy()
            img, bboxs = self.detector.findFaces(img, draw=False)
            
            list_blur = []
            list_info = []
            
            if bboxs:
                for bbox in bboxs:
                    x, y, w, h = bbox["bbox"]
                    score = bbox["score"][0]
                    
                    if score > confidence:
                        # Adicionar offset
                        offset_w = (offset_percentage_w / 100) * w
                        x = int(x - offset_w)
                        w = int(w + offset_w * 2)
                        offset_h = (offset_percentage_h / 100) * h
                        y = int(y - offset_h * 3)
                        h = int(h + offset_h * 3.5)
                        
                        # Evitar valores negativos
                        x = max(0, x)
                        y = max(0, y)
                        w = max(0, w)
                        h = max(0, h)
                        
                        # Verificar blur
                        img_face = img[y:y + h, x:x + w]
                        if img_face.size > 0:
                            blur_value = int(cv2.Laplacian(img_face, cv2.CV_64F).var())
                            is_focused = blur_value > blur_threshold
                            list_blur.append(is_focused)
                            
                            # Normalizar valores
                            ih, iw, _ = img.shape
                            xc, yc = x + w / 2, y + h / 2
                            xcn = round(xc / iw, floating_point)
                            ycn = round(yc / ih, floating_point)
                            wn = round(w / iw, floating_point)
                            hn = round(h / ih, floating_point)
                            
                            # Evitar valores acima de 1
                            xcn = min(1, xcn)
                            ycn = min(1, ycn)
                            wn = min(1, wn)
                            hn = min(1, hn)
                            
                            list_info.append(f"{class_id} {xcn} {ycn} {wn} {hn}\n")
                            
                            # Desenhar
                            color = (0, 255, 0) if is_focused else (0, 0, 255)
                            cv2.rectangle(img_out, (x, y, w, h), color, 3)
                            cvzone.putTextRect(img_out, f'Score: {int(score * 100)}% Blur: {blur_value}', 
                                             (x, y - 0), scale=2, thickness=3)
            
            cv2.imshow("Data Collection", img_out)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s') and list_blur and all(list_blur):
                # Salvar dados
                time_now = str(time.time()).replace('.', '')
                cv2.imwrite(f"{output_folder}/{time_now}.jpg", img)
                
                for info in list_info:
                    with open(f"{output_folder}/{time_now}.txt", 'a') as f:
                        f.write(info)
                
                print(f"Dados salvos: {time_now}")
                
            elif key == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()
    
    def run_detection(self):
        """
        Executa a detecção de liveness
        """
        if self.model is None:
            print("Modelo não carregado!")
            return
            
        prev_frame_time = 0
        new_frame_time = 0
        
        print("Executando detecção de liveness...")
        print("Pressione 'q' para sair")
        
        while True:
            new_frame_time = time.time()
            success, img = self.cap.read()
            
            if not success:
                print("Erro ao capturar frame")
                break
                
            results = self.model(img, stream=True, verbose=False)
            
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    # Bounding Box
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    w, h = x2 - x1, y2 - y1
                    
                    # Confidence
                    conf = math.ceil((box.conf[0] * 100)) / 100
                    
                    # Class Name
                    cls = int(box.cls[0])
                    
                    if conf > self.confidence:
                        if self.classNames[cls] == 'real':
                            color = (0, 255, 0)  # Verde para real
                        else:
                            color = (0, 0, 255)  # Vermelho para fake
                        
                        cvzone.cornerRect(img, (x1, y1, w, h), colorC=color, colorR=color)
                        cvzone.putTextRect(img, f'{self.classNames[cls].upper()} {int(conf*100)}%',
                                         (max(0, x1), max(35, y1)), scale=2, thickness=4,
                                         colorR=color, colorB=color)
            
            fps = 1 / (new_frame_time - prev_frame_time)
            prev_frame_time = new_frame_time
            
            # Mostrar FPS
            cvzone.putTextRect(img, f'FPS: {int(fps)}', (20, 70), scale=2, thickness=2)
            
            cv2.imshow("Liveness Detection", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

def main():
    liveness = LivenessDetection()
    
    print("=== Sistema de Detecção de Liveness ===")
    print("1. Coletar dados para classe FAKE")
    print("2. Coletar dados para classe REAL")
    print("3. Executar detecção")
    print("4. Sair")
    
    while True:
        choice = input("\nEscolha uma opção (1-4): ")
        
        if choice == '1':
            liveness.collect_data(0)  # Fake
        elif choice == '2':
            liveness.collect_data(1)  # Real
        elif choice == '3':
            liveness.run_detection()
        elif choice == '4':
            break
        else:
            print("Opção inválida!")

if __name__ == "__main__":
    main()
