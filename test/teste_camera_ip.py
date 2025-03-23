import cv2
import sys
import time
import os

def testar_camera_ip():
    # URL RTSP que funciona no VLC
    rtsp_url = "rtsp://admin:A7b9C2d8E5f3G6h1I4j7K9l2M8n0O5@10.1.210.17:554/onvif2"
    
    print("Iniciando conexão com a câmera...")
    
    try:
        # Configurações específicas para melhorar a conexão e reduzir erros de decodificação
        os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|max_delay;0|buffer_size;512000|reorder_queue_size;0|flags;low_delay'
        
        # Tenta diferentes configurações de captura
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        
        # Configurações mais conservadoras para estabilidade
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 854)  # 480p
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)  # Aumentado para 30 FPS
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Buffer único para reduzir latência
        
        # Verifica se a conexão foi bem-sucedida
        if not cap.isOpened():
            print("Erro: Não foi possível conectar à câmera.")
            sys.exit()
            
        print("Conexão estabelecida com sucesso!")
        print(f"Largura: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
        print(f"Altura: {cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
        print(f"FPS: {cap.get(cv2.CAP_PROP_FPS)}")
        
        # Loop principal para exibir o vídeo
        frame_count = 0
        last_time = time.time()
        fps = 0
        frames_processed = 0
        consecutive_errors = 0
        last_reconnect = time.time()
        
        while True:
            # Captura frame por frame
            ret, frame = cap.read()
            
            # Verifica se o frame foi capturado corretamente
            if not ret:
                print(f"Erro ao capturar o frame {frame_count}.")
                frame_count += 1
                consecutive_errors += 1
                
                # Verifica tempo desde última reconexão
                current_time = time.time()
                if consecutive_errors > 5 and (current_time - last_reconnect) > 5:  # Se falhar 5 vezes seguidas e passou 5 segundos
                    print("Tentando reconectar...")
                    cap.release()
                    time.sleep(1)
                    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
                    consecutive_errors = 0
                    last_reconnect = current_time
                    continue
                    
                if frame_count > 20:  # Se falhar 20 vezes no total
                    break
                    
                time.sleep(0.1)  # Pausa maior para estabilidade
                continue
                
            # Reseta os contadores de falhas
            frame_count = 0
            consecutive_errors = 0
            frames_processed += 1
            
            # Calcula e mostra FPS a cada segundo
            current_time = time.time()
            if current_time - last_time > 1.0:
                print(f"FPS atual: {fps} | Frames processados: {frames_processed}")
                fps = 0
                frames_processed = 0
                last_time = current_time
            fps += 1
                
            # Exibe o frame
            cv2.imshow('Camera IP', frame)
            
            # Pressione 'q' para sair
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"Ocorreu um erro: {str(e)}")
        
    finally:
        # Libera os recursos
        if 'cap' in locals():
            cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    testar_camera_ip()