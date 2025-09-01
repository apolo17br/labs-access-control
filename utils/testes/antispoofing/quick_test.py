import cv2
from deepface import DeepFace
import time

def quick_test():
    """
    Teste rápido de anti-spoofing
    """
    print("=== Teste Rápido Anti-Spoofing DeepFace ===")
    print("Pressione 'q' para sair")
    print()
    
    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)
    
    if not cap.isOpened():
        print("Erro: Câmera não encontrada!")
        return
    
    print("Câmera OK! Iniciando...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Converter para RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        try:
            # Anti-spoofing
            face_objs = DeepFace.extract_faces(
                img_path=frame_rgb,
                anti_spoofing=True,
                detector_backend='opencv'
            )
            
            if face_objs:
                for face_obj in face_objs:
                    facial_area = face_obj.get("facial_area", {})
                    x = facial_area.get("x", 0)
                    y = facial_area.get("y", 0)
                    w = facial_area.get("w", 0)
                    h = facial_area.get("h", 0)
                    
                    is_real = face_obj.get("is_real", True)
                    
                    if is_real:
                        color = (0, 255, 0)  # Verde
                        status = "REAL"
                    else:
                        color = (0, 0, 255)  # Vermelho
                        status = "FAKE"
                    
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, status, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            else:
                cv2.putText(frame, "SEM FACE", (250, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        except:
            pass
        
        cv2.imshow("Anti-Spoofing Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Teste finalizado!")

if __name__ == "__main__":
    quick_test()
