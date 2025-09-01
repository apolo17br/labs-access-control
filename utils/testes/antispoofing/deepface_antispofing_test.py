import cv2
import numpy as np
import time
import os
from deepface import DeepFace
import threading
from datetime import datetime

class DeepFaceAntiSpoofing:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)  # Câmera local
        self.cap.set(3, 640)  # Largura
        self.cap.set(4, 480)  # Altura
        
        # Configurações
        self.confidence_threshold = 0.5
        self.anti_spoofing_enabled = True
        self.face_detection_enabled = True
        
        # Estatísticas
        self.total_frames = 0
        self.real_faces = 0
        self.fake_faces = 0
        self.no_faces = 0
        
        # Controles
        self.running = False
        self.show_face_analysis = False
        
        print("=== DeepFace Anti-Spoofing Test ===")
        print("Controles:")
        print("- Pressione 'a' para ativar/desativar anti-spoofing")
        print("- Pressione 'd' para ativar/desativar detecção de faces")
        print("- Pressione 'f' para mostrar análise detalhada da face")
        print("- Pressione 's' para salvar screenshot")
        print("- Pressione 'q' para sair")
        print("- Pressione 'r' para resetar estatísticas")
        print()
        
    def analyze_frame(self, frame):
        """
        Analisa um frame para detecção de faces e anti-spoofing
        """
        try:
            # Converter frame para RGB (DeepFace espera RGB)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            if self.face_detection_enabled:
                # Extrair faces com anti-spoofing
                if self.anti_spoofing_enabled:
                    face_objs = DeepFace.extract_faces(
                        img_path=frame_rgb, 
                        anti_spoofing=True,
                        detector_backend='opencv'
                    )
                else:
                    face_objs = DeepFace.extract_faces(
                        img_path=frame_rgb,
                        detector_backend='opencv'
                    )
                
                return face_objs
            else:
                return []
                
        except Exception as e:
            # Se não encontrar faces ou erro
            return []
    
    def draw_results(self, frame, face_objs):
        """
        Desenha os resultados na tela
        """
        height, width = frame.shape[:2]
        
        # Desenhar informações no topo
        info_text = f"Anti-Spoofing: {'ON' if self.anti_spoofing_enabled else 'OFF'}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Estatísticas
        stats_text = f"Real: {self.real_faces} | Fake: {self.fake_faces} | Sem Face: {self.no_faces}"
        cv2.putText(frame, stats_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # FPS
        fps_text = f"FPS: {self.calculate_fps():.1f}"
        cv2.putText(frame, fps_text, (width - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if face_objs:
            for i, face_obj in enumerate(face_objs):
                # Coordenadas da face
                facial_area = face_obj.get("facial_area", {})
                x = facial_area.get("x", 0)
                y = facial_area.get("y", 0)
                w = facial_area.get("w", 0)
                h = facial_area.get("h", 0)
                
                # Verificar se é real ou fake
                is_real = face_obj.get("is_real", True)
                
                # Cor baseada no resultado
                if self.anti_spoofing_enabled:
                    color = (0, 255, 0) if is_real else (0, 0, 255)  # Verde = Real, Vermelho = Fake
                    status = "REAL" if is_real else "FAKE"
                else:
                    color = (255, 255, 0)  # Amarelo = Sem anti-spoofing
                    status = "DETECTED"
                
                # Desenhar retângulo
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                # Texto do status
                cv2.putText(frame, status, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # Análise detalhada se solicitado
                if self.show_face_analysis:
                    analysis_text = f"Face {i+1}: {status}"
                    cv2.putText(frame, analysis_text, (10, 100 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Informações adicionais da face
                    confidence = face_obj.get("confidence", 0)
                    if confidence > 0:
                        conf_text = f"Confidence: {confidence:.2f}"
                        cv2.putText(frame, conf_text, (10, 120 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            # Nenhuma face detectada
            cv2.putText(frame, "NENHUMA FACE DETECTADA", (width//2 - 150, height//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    def calculate_fps(self):
        """
        Calcula FPS (simplificado)
        """
        return 30.0  # Valor aproximado
    
    def save_screenshot(self, frame):
        """
        Salva um screenshot
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"antispofing_screenshot_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Screenshot salvo: {filename}")
    
    def reset_stats(self):
        """
        Reseta as estatísticas
        """
        self.total_frames = 0
        self.real_faces = 0
        self.fake_faces = 0
        self.no_faces = 0
        print("Estatísticas resetadas!")
    
    def run(self):
        """
        Executa o loop principal
        """
        self.running = True
        start_time = time.time()
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("Erro ao capturar frame da câmera")
                break
            
            self.total_frames += 1
            
            # Analisar frame
            face_objs = self.analyze_frame(frame)
            
            # Atualizar estatísticas
            if face_objs:
                for face_obj in face_objs:
                    if self.anti_spoofing_enabled:
                        is_real = face_obj.get("is_real", True)
                        if is_real:
                            self.real_faces += 1
                        else:
                            self.fake_faces += 1
                    else:
                        self.real_faces += 1  # Sem anti-spoofing, considera como real
            else:
                self.no_faces += 1
            
            # Desenhar resultados
            self.draw_results(frame, face_objs)
            
            # Mostrar frame
            cv2.imshow("DeepFace Anti-Spoofing Test", frame)
            
            # Processar teclas
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('a'):
                self.anti_spoofing_enabled = not self.anti_spoofing_enabled
                status = "ATIVADO" if self.anti_spoofing_enabled else "DESATIVADO"
                print(f"Anti-spoofing {status}")
            elif key == ord('d'):
                self.face_detection_enabled = not self.face_detection_enabled
                status = "ATIVADO" if self.face_detection_enabled else "DESATIVADO"
                print(f"Detecção de faces {status}")
            elif key == ord('f'):
                self.show_face_analysis = not self.show_face_analysis
                status = "ATIVADO" if self.show_face_analysis else "DESATIVADO"
                print(f"Análise detalhada {status}")
            elif key == ord('s'):
                self.save_screenshot(frame)
            elif key == ord('r'):
                self.reset_stats()
        
        # Limpeza
        self.cap.release()
        cv2.destroyAllWindows()
        
        # Relatório final
        self.print_final_report(start_time)
    
    def print_final_report(self, start_time):
        """
        Imprime relatório final
        """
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
    """
    Função principal
    """
    try:
        print("Iniciando DeepFace Anti-Spoofing Test...")
        print("Aguarde, carregando modelos...")
        
        # Criar instância
        anti_spoofing = DeepFaceAntiSpoofing()
        
        # Executar
        anti_spoofing.run()
        
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário")
    except Exception as e:
        print(f"Erro: {e}")
        print("Verifique se sua câmera está funcionando e se o DeepFace está instalado corretamente")

if __name__ == "__main__":
    main()
