import cv2
import os
import time

class CameraManager:
    def __init__(self):
        self.local_camera = None
        self.ip_camera = None
        self.current_camera = None
        self.rtsp_url = "rtsp://admin:A7b9C2d8E5f3G6h1I4j7K9l2M8n0O5@10.1.210.17:554/onvif2"
        self.current_camera_type = None
        self.consecutive_errors = 0
        self.last_reconnect = time.time()
        success = self.initialize_local_camera()  # Inicializa com a câmera local por padrão
        if success:
            self.current_camera = self.local_camera
            self.current_camera_type = "local"
        else:
            print("Aviso: Câmera local não pôde ser inicializada no construtor")
        
    def initialize_local_camera(self):
        """Inicializa a câmera local"""
        if self.local_camera is None:
            print("Inicializando câmera local...")
            self.local_camera = cv2.VideoCapture(0)
            if not self.local_camera.isOpened():
                print("Erro: Câmera local não pôde ser aberta")
                return False
            self.local_camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.local_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.local_camera.set(cv2.CAP_PROP_FPS, 15)
            print("Câmera local inicializada com sucesso")
            return True
        return True
            
    def initialize_ip_camera(self):
        """Inicializa a câmera IP seguindo a lógica de teste_camera_ip.py"""
        print("Inicializando câmera IP do LIA...")
        try:
            # Libera a câmera anterior se existir
            if self.ip_camera is not None:
                self.ip_camera.release()
                self.ip_camera = None
                
            # Configurações específicas para melhorar a conexão RTSP
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|max_delay;0|buffer_size;512000|reorder_queue_size;0|flags;low_delay'
            
            # Cria o objeto VideoCapture com parâmetros especiais para RTSP
            self.ip_camera = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            
            # Configurações mais conservadoras para estabilidade
            self.ip_camera.set(cv2.CAP_PROP_FRAME_WIDTH, 854)
            self.ip_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.ip_camera.set(cv2.CAP_PROP_FPS, 30)
            self.ip_camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Verifica se a conexão foi bem-sucedida
            if not self.ip_camera.isOpened():
                print("Erro: Não foi possível conectar à câmera IP.")
                return False
                
            print("Câmera IP inicializada com sucesso!")
            print(f"Largura: {self.ip_camera.get(cv2.CAP_PROP_FRAME_WIDTH)}")
            print(f"Altura: {self.ip_camera.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
            print(f"FPS: {self.ip_camera.get(cv2.CAP_PROP_FPS)}")
            
            # Reseta os contadores de erro
            self.consecutive_errors = 0
            self.last_reconnect = time.time()
            
            return True
        except Exception as e:
            print(f"Erro ao inicializar câmera IP: {e}")
            return False
            
    def switch_camera(self, camera_type):
        """Muda para a câmera especificada"""
        print(f"Trocando para câmera: {camera_type}")
        if camera_type == "local":
            if self.local_camera is None:
                self.initialize_local_camera()
            self.current_camera = self.local_camera
            self.current_camera_type = "local"
            print("Câmera local ativada com sucesso")
        elif camera_type == "ip":
            # Inicializa ou reinicializa a câmera IP
            success = self.initialize_ip_camera()
            if not success:
                raise RuntimeError("Falha ao conectar à câmera IP")
            self.current_camera = self.ip_camera
            self.current_camera_type = "ip"
            print("Câmera IP ativada com sucesso")
        else:
            raise ValueError(f"Tipo de câmera não suportado: {camera_type}")
            
    def read_frame(self):
        """Lê um frame da câmera atual com tratamento de erros aprimorado"""
        if self.current_camera is None:
            print("Erro: Nenhuma câmera selecionada. Tentando inicializar a câmera local...")
            success = self.initialize_local_camera()
            if success:
                self.current_camera = self.local_camera
                self.current_camera_type = "local"
            else:
                print("Falha ao inicializar câmera local")
                return None
            
        try:
            ret, frame = self.current_camera.read()
            
            if not ret:
                # Registra erro e tenta reconexão
                print(f"Erro ao ler frame da câmera {self.current_camera_type}")
                self.consecutive_errors += 1
                
                # Se for a câmera IP e houver muitos erros consecutivos, tenta reconectar
                if self.current_camera_type == "ip" and self.consecutive_errors >= 100:
                    current_time = time.time()
                    if current_time - self.last_reconnect > 3:  # Limita tentativas de reconexão a cada 3 segundos
                        print(f"Tentando reconectar à câmera IP após {self.consecutive_errors} erros consecutivos")
                        self.reconnect_ip_camera()
                        self.last_reconnect = current_time
                    return None
                
                # Se for a câmera local com muitos erros, tenta reinicializar
                if self.current_camera_type == "local" and self.consecutive_errors >= 10:
                    print("Tentando reinicializar a câmera local")
                    success = self.initialize_local_camera()
                    if success:
                        self.current_camera = self.local_camera
                        self.consecutive_errors = 0
                    else:
                        print("Falha ao reinicializar câmera local")
                        return None
                
                return None
            
            # Se chegou aqui, a leitura foi bem-sucedida
            self.consecutive_errors = 0
            return frame
            
        except Exception as e:
            print(f"Exceção ao ler frame: {e}")
            self.consecutive_errors += 1
            return None
        
    def reconnect_ip_camera(self):
        """Reconecta a câmera IP em caso de falha com lógica aprimorada"""
        print("Reconectando à câmera IP...")
        
        # Libera a câmera atual
        if self.ip_camera is not None:
            self.ip_camera.release()
            self.ip_camera = None
            
        # Pequena pausa antes de tentar novamente
        time.sleep(1)
        
        # Tenta inicializar novamente
        success = self.initialize_ip_camera()
        
        # Atualiza a referência da câmera atual se necessário
        if success and self.current_camera_type == "ip":
            self.current_camera = self.ip_camera
            print("Câmera IP reconectada com sucesso")
        elif not success and self.current_camera_type == "ip":
            print("Falha na reconexão da câmera IP. Alternando para câmera local.")
            self.initialize_local_camera()
            self.current_camera = self.local_camera
            self.current_camera_type = "local"
            
    def release(self):
        """Libera todas as câmeras e limpa recursos"""
        print("Liberando recursos de todas as câmeras...")
        
        try:
            # Libera a câmera local
            if self.local_camera is not None:
                print("Liberando câmera local")
                try:
                    # Estabelece um timeout para operação de liberação
                    start_time = time.time()
                    timeout = 2.0  # timeout de 2 segundos
                    
                    # Tenta fazer a liberação com timeout
                    self.local_camera.release()
                    
                    # Verifica se a operação demorou demais
                    if time.time() - start_time > timeout:
                        print("Aviso: liberação da câmera local demorou mais que o esperado")
                except Exception as e:
                    print(f"Erro ao liberar câmera local: {e}")
                finally:
                    self.local_camera = None
            
            # Libera a câmera IP
            if self.ip_camera is not None:
                print("Liberando câmera IP")
                try:
                    # Estabelece um timeout para operação de liberação
                    start_time = time.time()
                    timeout = 2.0  # timeout de 2 segundos
                    
                    # Tenta fazer a liberação com timeout
                    self.ip_camera.release()
                    
                    # Verifica se a operação demorou demais
                    if time.time() - start_time > timeout:
                        print("Aviso: liberação da câmera IP demorou mais que o esperado")
                except Exception as e:
                    print(f"Erro ao liberar câmera IP: {e}")
                finally:
                    self.ip_camera = None
            
            # Limpa as referências
            self.current_camera = None
            self.current_camera_type = None
            self.consecutive_errors = 0
            
            # Força a liberação de memória em alguns sistemas
            import gc
            gc.collect()
            
            print("Todos os recursos de câmera foram liberados com sucesso")
            return True
        except Exception as e:
            print(f"Erro ao liberar recursos da câmera: {e}")
            # Continua tentando liberar os outros recursos mesmo se ocorrer erro
            self.local_camera = None
            self.ip_camera = None
            self.current_camera = None
            self.current_camera_type = None
            return False 