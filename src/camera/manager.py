# src/camera/manager.py
import cv2
import os
import time

class CameraManager:
    def __init__(self, rtsp_url: str | None = None, local_index: int = 0):
        self.local_camera = None
        self.ip_camera = None
        self.current_camera = None

        self.rtsp_url = rtsp_url
        self.local_index = local_index

        self.current_camera_type = None
        self.consecutive_errors = 0
        self.last_reconnect = time.time()

        # Inicializa com a câmera local por padrão
        self.initialize_local_camera()
        self.current_camera = self.local_camera
        self.current_camera_type = "local"

    # ---------- Inicializações ----------
    def initialize_local_camera(self):
        """Inicializa a câmera local."""
        if self.local_camera is None:
            print("Inicializando câmera local...")
            cam = cv2.VideoCapture(self.local_index)
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cam.set(cv2.CAP_PROP_FPS, 15)
            self.local_camera = cam

    def initialize_ip_camera(self) -> bool:
        """Inicializa a câmera IP."""
        if not self.rtsp_url:
            print("Erro: RTSP URL não configurada para câmera IP.")
            return False

        print("Inicializando câmera IP...")
        try:
            # Libera a anterior se existir
            if self.ip_camera is not None:
                self.ip_camera.release()
                self.ip_camera = None

            # Opções para RTSP via FFMPEG (reduz latência)
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|max_delay;0|buffer_size;512000|reorder_queue_size;0|flags;low_delay"
            )

            cam = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 854)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cam.set(cv2.CAP_PROP_FPS, 30)
            cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cam.isOpened():
                print("Erro: Não foi possível conectar à câmera IP.")
                return False

            self.ip_camera = cam
            self.consecutive_errors = 0
            self.last_reconnect = time.time()

            print("Câmera IP inicializada com sucesso!")
            print(f"Largura: {self.ip_camera.get(cv2.CAP_PROP_FRAME_WIDTH)}")
            print(f"Altura:  {self.ip_camera.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
            print(f"FPS:     {self.ip_camera.get(cv2.CAP_PROP_FPS)}")
            return True
        except Exception as e:
            print(f"Erro ao inicializar câmera IP: {e}")
            return False

    # ---------- Operações ----------
    def switch_camera(self, camera_type: str):
        """Alterna entre 'local' e 'ip'."""
        camera_type = (camera_type or "").lower()
        print(f"Trocando para câmera: {camera_type}")

        if camera_type == "local":
            if self.local_camera is None:
                self.initialize_local_camera()
            self.current_camera = self.local_camera
            self.current_camera_type = "local"
            print("Câmera local ativada com sucesso")

        elif camera_type == "ip":
            ok = self.initialize_ip_camera()
            if not ok:
                raise RuntimeError("Falha ao conectar à câmera IP")
            self.current_camera = self.ip_camera
            self.current_camera_type = "ip"
            print("Câmera IP ativada com sucesso")

        else:
            raise ValueError(f"Tipo de câmera não suportado: {camera_type}")

    def read_frame(self):
        """Lê um frame da câmera atual com tratamento de erros."""
        if self.current_camera is None:
            print("Nenhuma câmera selecionada. Inicializando a câmera local...")
            self.initialize_local_camera()
            self.current_camera = self.local_camera
            self.current_camera_type = "local"

        try:
            ret, frame = self.current_camera.read()
            if not ret:
                print(f"Erro ao ler frame da câmera {self.current_camera_type}")
                self.consecutive_errors += 1

                if self.current_camera_type == "ip" and self.consecutive_errors >= 100:
                    now = time.time()
                    if now - self.last_reconnect > 3:
                        print(f"Tentando reconectar à câmera IP ({self.consecutive_errors} erros consecutivos)")
                        self.reconnect_ip_camera()
                        self.last_reconnect = now
                    return None

                if self.current_camera_type == "local" and self.consecutive_errors >= 10:
                    print("Tentando reinicializar a câmera local")
                    self.initialize_local_camera()
                    self.current_camera = self.local_camera
                    self.consecutive_errors = 0

                return None

            self.consecutive_errors = 0
            return frame

        except Exception as e:
            print(f"Exceção ao ler frame: {e}")
            self.consecutive_errors += 1
            return None

    def reconnect_ip_camera(self):
        """Reconecta a câmera IP em caso de falha."""
        print("Reconectando à câmera IP...")
        if self.ip_camera is not None:
            self.ip_camera.release()
            self.ip_camera = None

        time.sleep(1)
        ok = self.initialize_ip_camera()

        if ok and self.current_camera_type == "ip":
            self.current_camera = self.ip_camera
            print("Câmera IP reconectada com sucesso")
        elif not ok and self.current_camera_type == "ip":
            print("Falha na reconexão da câmera IP. Alternando para câmera local.")
            self.initialize_local_camera()
            self.current_camera = self.local_camera
            self.current_camera_type = "local"

    def release(self):
        """Libera todas as câmeras e limpa recursos."""
        print("Liberando recursos de todas as câmeras...")
        try:
            if self.local_camera is not None:
                try:
                    start = time.time()
                    self.local_camera.release()
                    if time.time() - start > 2.0:
                        print("Aviso: liberação da câmera local demorou")
                except Exception as e:
                    print(f"Erro ao liberar câmera local: {e}")
                finally:
                    self.local_camera = None

            if self.ip_camera is not None:
                try:
                    start = time.time()
                    self.ip_camera.release()
                    if time.time() - start > 2.0:
                        print("Aviso: liberação da câmera IP demorou")
                except Exception as e:
                    print(f"Erro ao liberar câmera IP: {e}")
                finally:
                    self.ip_camera = None

            self.current_camera = None
            self.current_camera_type = None
            self.consecutive_errors = 0

            import gc
            gc.collect()

            print("Todos os recursos de câmera foram liberados com sucesso")
            return True
        except Exception as e:
            print(f"Erro ao liberar recursos da câmera: {e}")
            self.local_camera = None
            self.ip_camera = None
            self.current_camera = None
            self.current_camera_type = None
            return False
