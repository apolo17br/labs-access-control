# detection/anti_spoofing.py
import cv2
import numpy as np
from deepface import DeepFace
import os
import math

class AntiSpoofingDetector:
    def __init__(self):
        self.liveness_threshold = 0.650
        self.face_quality_threshold = 0.8
        self.enabled = True
        
        # Carrega cascades para detecção de características faciais
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.nose_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_nose.xml'
        )
        
    def detect_screen_patterns(self, face_img):
        """
        Detecta padrões específicos de telas de celular/computador
        """
        try:
            # Converte para diferentes espaços de cor
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
            
            screen_score = 0
            screen_indicators = {}
            
            # 1. Detecção de pixels LCD (padrão de subpixels)
            # Telas têm padrões de subpixels RGB que podem ser detectados
            blue_channel = face_img[:, :, 0]
            green_channel = face_img[:, :, 1]
            red_channel = face_img[:, :, 2]
            
            # Calcula correlação entre canais (telas têm correlação diferente)
            blue_green_corr = np.corrcoef(blue_channel.flatten(), green_channel.flatten())[0, 1]
            blue_red_corr = np.corrcoef(blue_channel.flatten(), red_channel.flatten())[0, 1]
            green_red_corr = np.corrcoef(green_channel.flatten(), red_channel.flatten())[0, 1]
            
            # Telas têm correlação mais alta entre canais
            avg_correlation = (blue_green_corr + blue_red_corr + green_red_corr) / 3
            screen_indicators["pixel_correlation"] = avg_correlation
            
            #LIMITE DE CORRELAÇÃO DE PIXELS
            if avg_correlation > 0.85:  # Alta correlação indica tela
                screen_score += 0.3
                screen_indicators["pixel_correlation_detected"] = True
            else:
                screen_indicators["pixel_correlation_detected"] = False
            
            # 2. Detecção de moiré (padrão de interferência)
            # Aplica filtros para detectar padrões de moiré
            kernel_moire = np.array([[1, -1, 1], [-1, 4, -1], [1, -1, 1]]) / 4
            moire_response = cv2.filter2D(gray, -1, kernel_moire)
            moire_variance = moire_response.var()
            
            #LIMITE DE VARIÂNCIA DE MOIRÉ
            screen_indicators["moire_variance"] = moire_variance
            if moire_variance > 2000:  # Alto padrão de moiré
                screen_score += 0.25
                screen_indicators["moire_detected"] = True
            else:
                screen_indicators["moire_detected"] = False
            
            # 3. Detecção de bordas retangulares (formato de tela)
            # Procura por bordas retangulares ao redor da face
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            rectangular_contours = 0
            for contour in contours:
                if len(contour) >= 4:
                    # Aproxima o contorno a um polígono
                    epsilon = 0.02 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    
                    # Se tem 4 vértices, é retangular
                    if len(approx) == 4:
                        # Verifica se é aproximadamente retangular
                        rect = cv2.minAreaRect(contour)
                        width, height = rect[1]
                        aspect_ratio = max(width, height) / min(width, height)
                        
                        if 0.5 < aspect_ratio < 2.0:  # Proporção razoável para tela
                            rectangular_contours += 1
            
            #LIMITE DE BORDAS RETANGULARES
            screen_indicators["rectangular_contours"] = rectangular_contours
            if rectangular_contours >= 2:  # Múltiplas bordas retangulares
                screen_score += 0.2
                screen_indicators["rectangular_borders_detected"] = True
            else:
                screen_indicators["rectangular_borders_detected"] = False
            
            # 4. Detecção de reflexos específicos de tela
            # Telas têm reflexos característicos
            hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
            
            # Detecta reflexos azulados/verdes de telas
            blue_reflection = cv2.inRange(hsv, (100, 50, 150), (130, 255, 255))
            green_reflection = cv2.inRange(hsv, (40, 50, 150), (80, 255, 255))
            
            blue_pixels = cv2.countNonZero(blue_reflection)
            green_pixels = cv2.countNonZero(green_reflection)
            total_pixels = face_img.shape[0] * face_img.shape[1]
            
            blue_ratio = blue_pixels / total_pixels
            green_ratio = green_pixels / total_pixels
            
            screen_indicators["blue_reflection_ratio"] = blue_ratio
            screen_indicators["green_reflection_ratio"] = green_ratio
            
            #LIMITE DE REFLEXOS DA TELA
            if blue_ratio > 0.05 or green_ratio > 0.05:  # Reflexos de tela detectados
                screen_score += 0.25
                screen_indicators["screen_reflections_detected"] = True
            else:
                screen_indicators["screen_reflections_detected"] = False
            
            # 5. Detecção de padrões de refresh rate (simulado)
            # Analisa variações temporais que podem indicar tela
            # Como estamos analisando uma imagem estática, simulamos com análise de gradientes
            
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            # Calcula a distribuição dos gradientes
            gradient_hist = cv2.calcHist([gradient_magnitude.astype(np.uint8)], [0], None, [256], [0, 256])
            gradient_hist = gradient_hist.flatten() / gradient_hist.sum()
            
            # Telas têm distribuição de gradientes mais uniforme
            gradient_entropy = -np.sum(gradient_hist * np.log2(gradient_hist + 1e-10))
            
            #LIMITE DE GRADIENTE DE ENTROPIA
            screen_indicators["gradient_entropy"] = gradient_entropy
            if gradient_entropy < 6.0:  # Baixa entropia indica tela
                screen_score += 0.2
                screen_indicators["uniform_gradients_detected"] = True
            else:
                screen_indicators["uniform_gradients_detected"] = False
            
            # Score final para detecção de tela
            #LIMITE DE SCORE FINAL da tela
            screen_detected = screen_score >= 0.85  # Threshold para considerar tela
            
            return screen_detected, screen_score, screen_indicators
            
        except Exception as e:
            print(f"Erro na detecção de padrões de tela: {e}")
            return False, 0.0, {"error": str(e)}
    
    def check_face_quality(self, face_img):
        """
        Verifica a qualidade da face para detectar imagens muito borradas
        ou de baixa qualidade (indicativo de spoofing)
        """
        try:
            # Converte para escala de cinza
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            
            # Calcula a variância do Laplaciano (medida de nitidez)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Calcula o contraste
            contrast = gray.std()
            
            # Calcula a entropia (medida de complexidade da imagem)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = hist / hist.sum()
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            
            # Score de qualidade combinado mais rigoroso
            quality_score = (laplacian_var / 1500) * (contrast / 60) * (entropy / 7.0)
            
            return quality_score > self.face_quality_threshold, quality_score
            
        except Exception as e:
            print(f"Erro ao verificar qualidade da face: {e}")
            return False, 0.0
    
    def check_face_depth(self, face_img):
        """
        Verifica se há variação de profundidade na face
        (faces reais têm variação, fotos planas não)
        """
        try:
            # Converte para escala de cinza
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            
            # Aplica filtro de profundidade simulada mais sofisticado
            kernel = np.array([[-1,-1,-1], [-1,8,-1], [-1,-1,-1]])
            depth_map = cv2.filter2D(gray, -1, kernel)
            
            # Calcula a variância do mapa de profundidade
            depth_variance = depth_map.var()
            
            # Calcula a assimetria da distribuição (faces reais são mais assimétricas)
            depth_mean = depth_map.mean()
            depth_skew = np.mean(((depth_map - depth_mean) / depth_map.std()) ** 3)
            
            # Score combinado de profundidade
            depth_score = (depth_variance / 800) * (abs(depth_skew) / 2.0)
            
            return depth_score > 0.4, depth_score
            
        except Exception as e:
            print(f"Erro ao verificar profundidade da face: {e}")
            return False, 0.0
    
    def check_eye_blink_detection(self, face_img):
        """
        Verifica se há olhos detectáveis e sua qualidade
        """
        try:
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            eyes = self.eye_cascade.detectMultiScale(gray, 1.1, 5)
            
            if len(eyes) >= 2:
                # Analisa a qualidade dos olhos detectados
                eye_quality_scores = []
                for (x, y, w, h) in eyes:
                    eye_roi = gray[y:y+h, x:x+w]
                    if eye_roi.size > 0:
                        # Calcula nitidez do olho
                        eye_sharpness = cv2.Laplacian(eye_roi, cv2.CV_64F).var()
                        eye_quality_scores.append(eye_sharpness)
                
                if eye_quality_scores:
                    avg_eye_quality = np.mean(eye_quality_scores)
                    return avg_eye_quality > 50, avg_eye_quality
            
            return False, 0
            
        except Exception as e:
            print(f"Erro ao detectar olhos: {e}")
            return False, 0
    
    def check_face_consistency(self, face_img):
        """
        Verifica consistência da face (textura, iluminação)
        """
        try:
            # Converte para HSV para análise de cor
            hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
            
            # Calcula a variância dos canais
            h_var = hsv[:,:,0].var()
            s_var = hsv[:,:,1].var()
            v_var = hsv[:,:,2].var()
            
            # Calcula gradientes para detectar bordas naturais
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            gradient_variance = gradient_magnitude.var()
            
            # Score combinado de consistência
            consistency_score = (h_var + s_var + v_var) / 3 + (gradient_variance / 1000)
            
            return consistency_score > 1500, consistency_score
            
        except Exception as e:
            print(f"Erro ao verificar consistência da face: {e}")
            return False, 0.0
    
    def check_reflection_detection(self, face_img):
        """
        Detecta reflexos na tela de celular ou superfícies brilhantes
        """
        try:
            # Converte para HSV
            hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
            
            # Detecta áreas muito brilhantes (reflexos)
            bright_mask = cv2.inRange(hsv, (0, 0, 200), (180, 30, 255))
            bright_pixels = cv2.countNonZero(bright_mask)
            total_pixels = face_img.shape[0] * face_img.shape[1]
            bright_ratio = bright_pixels / total_pixels
            
            # Detecta áreas muito escuras (sombras artificiais)
            dark_mask = cv2.inRange(hsv, (0, 0, 0), (180, 255, 50))
            dark_pixels = cv2.countNonZero(dark_mask)
            dark_ratio = dark_pixels / total_pixels
            
            # Score de reflexão (quanto menor, melhor)
            reflection_score = 1.0 - (bright_ratio + dark_ratio)
            
            return reflection_score > 0.8, reflection_score
            
        except Exception as e:
            print(f"Erro ao detectar reflexos: {e}")
            return False, 0.0
    
    def check_texture_analysis(self, face_img):
        """
        Analisa a textura da face para detectar padrões artificiais
        """
        try:
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            
            # Aplica filtros Gabor para análise de textura
            angles = [0, 45, 90, 135]
            frequencies = [0.1, 0.3, 0.5]
            texture_scores = []
            
            for angle in angles:
                for freq in frequencies:
                    kernel = cv2.getGaborKernel((21, 21), 8.0, np.radians(angle), 
                                               2*np.pi*freq, 0.5, 0, ktype=cv2.CV_32F)
                    filtered = cv2.filter2D(gray, cv2.CV_8UC3, kernel)
                    texture_scores.append(filtered.var())
            
            # Calcula a variância dos scores de textura
            texture_variance = np.var(texture_scores)
            
            # Faces reais têm textura mais variada
            return texture_variance > 5000, texture_variance
            
        except Exception as e:
            print(f"Erro na análise de textura: {e}")
            return False, 0.0
    
    def check_face_landmarks_quality(self, face_img):
        """
        Verifica a qualidade dos landmarks faciais
        """
        try:
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            
            # Detecta múltiplas características faciais
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5)
            eyes = self.eye_cascade.detectMultiScale(gray, 1.1, 5)
            noses = self.nose_cascade.detectMultiScale(gray, 1.1, 5)
            
            # Calcula score baseado na detecção de características
            feature_score = 0
            if len(faces) > 0:
                feature_score += 0.4
            if len(eyes) >= 2:
                feature_score += 0.3
            if len(noses) > 0:
                feature_score += 0.3
            
            return feature_score > 0.7, feature_score
            
        except Exception as e:
            print(f"Erro ao verificar landmarks faciais: {e}")
            return False, 0.0
    
    def check_lighting_consistency(self, face_img):
        """
        Verifica consistência da iluminação (fotos têm iluminação mais uniforme)
        """
        try:
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            
            # Calcula histograma de iluminação
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = hist.flatten() / hist.sum()
            
            # Calcula entropia do histograma (iluminação natural é mais variada)
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            
            # Calcula a assimetria do histograma
            mean_intensity = np.sum(np.arange(256) * hist)
            variance = np.sum(((np.arange(256) - mean_intensity) ** 2) * hist)
            skewness = np.sum(((np.arange(256) - mean_intensity) ** 3) * hist) / (variance ** 1.5)
            
            # Score combinado de iluminação
            lighting_score = (entropy / 7.0) * (abs(skewness) / 2.0)
            
            return lighting_score > 0.2, lighting_score
            
        except Exception as e:
            print(f"Erro ao verificar consistência de iluminação: {e}")
            return False, 0.0
    
    def detect_spoofing(self, face_img):
        """
        Função principal de detecção de spoofing melhorada com foco em telas
        Retorna: (is_real, confidence_score, details)
        """
        if not self.enabled:
            return True, 1.0, {"status": "anti_spoofing_disabled"}
        
        try:
            results = {}
            total_score = 0
            max_score = 9  # Aumentado para incluir detecção de tela
            
            # 0. DETECÇÃO ESPECÍFICA DE TELA (NOVO - PRIORIDADE ALTA)
            screen_detected, screen_score, screen_indicators = self.detect_screen_patterns(face_img)
            results["screen_detection"] = {"passed": not screen_detected, "score": 1.0 - screen_score, "indicators": screen_indicators}
            
            if screen_detected:
                print(f"🚨 TELA DETECTADA! Score: {screen_score:.3f}")
                print(f"   Indicadores: {screen_indicators}")
                # Se detectou tela, rejeita imediatamente
                return False, 0.0, {
                    "spoofing_detected": True,
                    "screen_detected": True,
                    "confidence": 0.0,
                    "details": results
                }
            else:
                total_score += 1  # Passou na verificação de tela
            
            # 1. Verificação de qualidade
            quality_ok, quality_score = self.check_face_quality(face_img)
            results["quality"] = {"passed": quality_ok, "score": quality_score}
            total_score += 1 if quality_ok else 0
            
            # 2. Verificação de profundidade
            depth_ok, depth_score = self.check_face_depth(face_img)
            results["depth"] = {"passed": depth_ok, "score": depth_score}
            total_score += 1 if depth_ok else 0
            
            # 3. Verificação de olhos
            eye_ok, eye_score = self.check_eye_blink_detection(face_img)
            results["eyes"] = {"passed": eye_ok, "score": eye_score}
            total_score += 1 if eye_ok else 0
            
            # 4. Verificação de consistência
            consistency_ok, consistency_score = self.check_face_consistency(face_img)
            results["consistency"] = {"passed": consistency_ok, "score": consistency_score}
            total_score += 1 if consistency_ok else 0
            
            # 5. Detecção de reflexos
            reflection_ok, reflection_score = self.check_reflection_detection(face_img)
            results["reflection"] = {"passed": reflection_ok, "score": reflection_score}
            total_score += 1 if reflection_ok else 0
            
            # 6. Análise de textura
            texture_ok, texture_score = self.check_texture_analysis(face_img)
            results["texture"] = {"passed": texture_ok, "score": texture_score}
            total_score += 1 if texture_ok else 0
            
            # 7. Qualidade dos landmarks
            landmarks_ok, landmarks_score = self.check_face_landmarks_quality(face_img)
            results["landmarks"] = {"passed": landmarks_ok, "score": landmarks_score}
            total_score += 1 if landmarks_ok else 0
            
            # 8. Consistência de iluminação
            lighting_ok, lighting_score = self.check_lighting_consistency(face_img)
            results["lighting"] = {"passed": lighting_ok, "score": lighting_score}
            total_score += 1 if lighting_ok else 0
            
            # Calcula score final
            confidence_score = total_score / max_score
            is_real = confidence_score >= self.liveness_threshold
            
            # Adiciona informações detalhadas
            results["final"] = {
                "is_real": is_real,
                "confidence": confidence_score,
                "total_score": total_score,
                "max_score": max_score,
                "spoofing_detected": not is_real,
                "screen_detected": screen_detected
            }
            
            # Log detalhado para debug
            if not is_real:
                print(f"🚨 SPOOFING DETECTADO!")
                print(f"   Score: {confidence_score:.3f} (threshold: {self.liveness_threshold})")
                print(f"   Passed tests: {total_score}/{max_score}")
                for test_name, test_result in results.items():
                    if test_name not in ["final", "screen_detection"]:
                        print(f"   {test_name}: {'✅' if test_result['passed'] else '❌'} (score: {test_result['score']:.3f})")
            
            return is_real, confidence_score, results
            
        except Exception as e:
            print(f"Erro na detecção de spoofing: {e}")
            return False, 0.0, {"error": str(e)}

# Instância global do detector
anti_spoofing_detector = AntiSpoofingDetector()