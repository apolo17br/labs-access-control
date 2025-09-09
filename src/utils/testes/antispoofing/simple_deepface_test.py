import cv2
import numpy as np
from deepface import DeepFace
import time

def simple_anti_spoofing_test():
    """
    Teste simples de anti-spoofing com DeepFace
    """
    print("=== Teste Simples de Anti-Spoofing DeepFace ===")
    print("Pressione 'q' para sair")
    print("Pressione 's' para salvar screenshot")
    print()
    
    # Inicializar câmera
    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)
    
    if not cap.isOpened():
        print("Erro: Não foi possível abrir a câmera!")
        return
    
    print("Câmera inicializada com sucesso!")
    print("Aguarde, carregando modelos do DeepFace...")
    
    frame_count = 0
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro ao capturar frame")
            break
        
        frame_count += 1
        
        # Converter para RGB (DeepFace espera RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        try:
            # Extrair faces com anti-spoofing
            face_objs = DeepFace.extract_faces(
                img_path=frame_rgb,
                anti_spoofing=True,
                detector_backend='opencv'
            )
            
            # Processar resultados
            if face_objs:
                for face_obj in face_objs:
                    # Coordenadas da face
                    facial_area = face_obj.get("facial_area", {})
                    x = facial_area.get("x", 0)
                    y = facial_area.get("y", 0)
                    w = facial_area.get("w", 0)
                    h = facial_area.get("h", 0)
                    
                    # Verificar se é real ou fake
                    is_real = face_obj.get("is_real", True)
                    
                    # Cor e texto baseado no resultado
                    if is_real:
                        color = (0, 255, 0)  # Verde = Real
                        status = "REAL"
                    else:
                        color = (0, 0, 255)  # Vermelho = Fake
                        status = "FAKE"
                    
                    # Desenhar retângulo
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    
                    # Texto do status
                    cv2.putText(frame, status, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    
                    # Informações adicionais
                    confidence = face_obj.get("confidence", 0)
                    if confidence > 0:
                        conf_text = f"Conf: {confidence:.2f}"
                        cv2.putText(frame, conf_text, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Mostrar resultado no console a cada 30 frames (1 segundo)
                if frame_count % 30 == 0:
                    for i, face_obj in enumerate(face_objs):
                        is_real = face_obj.get("is_real", True)
                        status = "REAL" if is_real else "FAKE"
                        print(f"Frame {frame_count}: Face {i+1} = {status}")
            else:
                # Nenhuma face detectada
                cv2.putText(frame, "NENHUMA FACE DETECTADA", (200, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        except Exception as e:
            # Em caso de erro, mostrar mensagem
            cv2.putText(frame, f"ERRO: {str(e)[:30]}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Informações na tela
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Frame: {frame_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Anti-Spoofing: ON", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Mostrar frame
        cv2.imshow("DeepFace Anti-Spoofing Test", frame)
        
        # Processar teclas
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Salvar screenshot
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"antispofing_screenshot_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Screenshot salvo: {filename}")
    
    # Limpeza
    cap.release()
    cv2.destroyAllWindows()
    
    # Relatório final
    total_time = time.time() - start_time
    avg_fps = frame_count / total_time if total_time > 0 else 0
    
    print("\n" + "="*40)
    print("RELATÓRIO FINAL")
    print("="*40)
    print(f"Tempo total: {total_time:.2f} segundos")
    print(f"Frames processados: {frame_count}")
    print(f"FPS médio: {avg_fps:.2f}")
    print("="*40)

def test_with_image():
    """
    Teste com uma imagem específica
    """
    print("=== Teste com Imagem ===")
    
    # Criar uma imagem de teste (você pode substituir por um arquivo real)
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    test_image[:] = (128, 128, 128)  # Cinza
    
    # Adicionar um "rosto" simples (retângulo)
    cv2.rectangle(test_image, (200, 150), (440, 330), (255, 255, 255), -1)
    
    try:
        # Testar anti-spoofing
        face_objs = DeepFace.extract_faces(
            img_path=test_image,
            anti_spoofing=True,
            detector_backend='opencv'
        )
        
        print(f"Faces detectadas: {len(face_objs)}")
        
        for i, face_obj in enumerate(face_objs):
            is_real = face_obj.get("is_real", True)
            status = "REAL" if is_real else "FAKE"
            print(f"Face {i+1}: {status}")
            
    except Exception as e:
        print(f"Erro no teste com imagem: {e}")

if __name__ == "__main__":
    print("Escolha o tipo de teste:")
    print("1. Teste com câmera (tempo real)")
    print("2. Teste com imagem")
    
    choice = input("Digite 1 ou 2: ").strip()
    
    if choice == "1":
        simple_anti_spoofing_test()
    elif choice == "2":
        test_with_image()
    else:
        print("Opção inválida!")
