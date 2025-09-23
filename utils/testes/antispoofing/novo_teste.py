#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Anti-spoofing em tempo real:
- BLOQUEIA se: (1) houver celular na cena; (2) rosto muito próximo da câmera;
               (3) mão levantada segurando algo (book pelo YOLO ou 'papel' por quadrilátero grande).
- Só então faz reconhecimento com DeepFace (ArcFace por padrão).
- Interface simples com OpenCV.

Requisitos:
    pip install deepface ultralytics mediapipe opencv-python numpy

Atalhos:
    q -> sair
"""

import os
import cv2
import time
import glob
import numpy as np
from deepface import DeepFace
from ultralytics import YOLO
import mediapipe as mp

# ===============================
# Configurações
# ===============================
DETECTOR_BACKEND = "retinaface"
MODEL_NAME = "ArcFace"
DATABASE_DIR = "known"
RECOGNITION_ENABLED = True

COSINE_DISTANCE_THRESHOLD = 0.68

# Proximidade do rosto
MAX_FACE_WIDTH_RATIO = 0.55     # >55% da largura do frame
MAX_FACE_AREA_RATIO  = 0.35     # >35% da área do frame

# YOLO
YOLO_WEIGHTS = "yolov8n.pt"
PHONE_CONFIDENCE = 0.35
OBJECT_CONFIDENCE = 0.35
PHONE_CLASS_NAMES = {"cell phone", "phone", "mobile"}
BOOK_LIKE_CLASS_NAMES = {"book"}  # revista/foto impressa tendem a aparecer como 'book' no COCO

# Heurística "papel" (quadriláteros grandes e planos)
PAPER_MIN_AREA_RATIO = 0.03   # 3% do frame
PAPER_MAX_AREA_RATIO = 0.35   # 35% do frame
PAPER_MIN_RECTANGULARITY = 0.75
PAPER_ASPECT_MIN = 0.5        # aceita ~A5..A3 (horizontal/vertical)
PAPER_ASPECT_MAX = 2.0

FRAME_DOWNSCALE = 1.0
RUN_DET_EVERY_N_FRAMES = 3
RECOGNITION_COOLDOWN = 2.5

# ===============================
# Utilidades
# ===============================
def put_text(img, text, org, scale=0.7, color=(255, 255, 255), thickness=2, bg=True):
    if bg:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        x, y = org
        cv2.rectangle(img, (x-4, y-h-6), (x+w+4, y+4), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return 1.0
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
    return 1.0 - float(np.dot(a, b) / denom)

def rect_area_ratio(bbox, frame_w, frame_h):
    x, y, w, h = bbox
    area_face = w * h
    area_frame = frame_w * frame_h
    return (area_face / area_frame) if area_frame > 0 else 0.0

def iou(boxA, boxB):
    # caixas no formato (x1,y1,x2,y2)
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter <= 0:
        return 0.0
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / float(areaA + areaB - inter + 1e-9)

def xywh_to_xyxy(x, y, w, h):
    return (x, y, x+w, y+h)

# ===============================
# Banco de faces (DeepFace)
# ===============================
def load_face_database():
    db = []
    if not os.path.isdir(DATABASE_DIR):
        return db
    for path in glob.glob(os.path.join(DATABASE_DIR, "*")):
        if not path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        label = os.path.splitext(os.path.basename(path))[0]
        try:
            reps = DeepFace.represent(
                img_path=path,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=True
            )
            emb = np.array(reps[0]["embedding"], dtype=np.float32) if isinstance(reps, list) else np.array(reps["embedding"], dtype=np.float32)
            db.append((label, emb))
            print(f"[DB] Embedding carregado: {label}")
        except Exception as e:
            print(f"[DB] Falha com {path}: {e}")
    return db

# ===============================
# Face detection (MediaPipe)
# ===============================
mp_face_detection = mp.solutions.face_detection

def get_largest_face_bbox(detections, w, h):
    best = None
    best_area = 0
    for det in detections:
        rel = det.location_data.relative_bounding_box
        x = max(int(rel.xmin * w), 0)
        y = max(int(rel.ymin * h), 0)
        ww = min(int(rel.width * w), w - x)
        hh = min(int(rel.height * h), h - y)
        area = ww * hh
        if area > best_area:
            best_area = area
            best = (x, y, ww, hh)
    return best

# ===============================
# Mãos (MediaPipe Hands)
# ===============================
mp_hands = mp.solutions.hands

def hands_bboxes(frame_rgb):
    # retorna lista de bboxes [(x1,y1,x2,y2), ...]
    h, w = frame_rgb.shape[:2]
    bboxes = []
    with mp_hands.Hands(
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:
        res = hands.process(frame_rgb)
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                xs = [int(pt.x * w) for pt in lm.landmark]
                ys = [int(pt.y * h) for pt in lm.landmark]
                x1, y1 = max(min(xs), 0), max(min(ys), 0)
                x2, y2 = min(max(xs), w-1), min(max(ys), h-1)
                if x2 > x1 and y2 > y1:
                    bboxes.append((x1, y1, x2, y2))
    return bboxes

# ===============================
# YOLOv8 (celular + 'book')
# ===============================
def build_yolo(weights=YOLO_WEIGHTS):
    return YOLO(weights)

def detect_objects(model, frame):
    # retorna listas: phones[], books[], boxes = [(xyxy, conf, name), ...]
    results = model.predict(source=frame, verbose=False, conf=min(PHONE_CONFIDENCE, OBJECT_CONFIDENCE))
    phones, books, boxes_all = [], [], []
    for r in results:
        for b in r.boxes:
            cls_id = int(b.cls[0])
            name = r.names.get(cls_id, "").lower()
            conf = float(b.conf[0])
            xyxy = b.xyxy[0].cpu().numpy().astype(int)
            boxes_all.append((tuple(xyxy), conf, name))
            if name in PHONE_CLASS_NAMES and conf >= PHONE_CONFIDENCE:
                phones.append((tuple(xyxy), conf))
            if name in BOOK_LIKE_CLASS_NAMES and conf >= OBJECT_CONFIDENCE:
                books.append((tuple(xyxy), conf))
    return phones, books, boxes_all

# ===============================
# Heurística: retângulos "tipo papel"
# ===============================
def detect_paper_like_rectangles(frame):
    """Detecta quadriláteros grandes que pareçam folha/revista/foto."""
    h, w = frame.shape[:2]
    area_frame = w * h
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 160)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < PAPER_MIN_AREA_RATIO * area_frame or area > PAPER_MAX_AREA_RATIO * area_frame:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)

        if len(approx) < 4 or len(approx) > 8:
            continue

        x, y, ww, hh = cv2.boundingRect(approx)
        if ww <= 0 or hh <= 0:
            continue

        rectangularity = float(area) / float(ww * hh + 1e-6)
        aspect = max(ww, hh) / float(min(ww, hh) + 1e-6)

        if rectangularity >= PAPER_MIN_RECTANGULARITY and PAPER_ASPECT_MIN <= aspect <= PAPER_ASPECT_MAX:
            rects.append((x, y, x+ww, y+hh))
    return rects

# ===============================
# Reconhecimento (DeepFace)
# ===============================
def represent_face(frame_bgr):
    try:
        reps = DeepFace.represent(
            img_path = frame_bgr[:, :, ::-1],  # BGR->RGB
            model_name = MODEL_NAME,
            detector_backend = DETECTOR_BACKEND,
            enforce_detection = True
        )
        emb = np.array(reps[0]["embedding"], dtype=np.float32) if isinstance(reps, list) else np.array(reps["embedding"], dtype=np.float32)
        return emb
    except Exception:
        return None

def recognize(emb, database):
    if emb is None or not database:
        return "Desconhecido", 1.0
    best_label = "Desconhecido"
    best_dist = 1.0
    for label, ref in database:
        d = cosine_distance(emb, ref)
        if d < best_dist:
            best_dist, best_label = d, label
    if best_dist <= COSINE_DISTANCE_THRESHOLD:
        return best_label, best_dist
    return "Desconhecido", best_dist

# ===============================
# Loop principal
# ===============================
def main():
    # DB DeepFace
    database = load_face_database()

    # YOLO
    yolo = build_yolo(YOLO_WEIGHTS)

    # Face detection
    face_detector = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Não foi possível abrir a câmera.")
        return

    last_recognition_time = 0.0
    last_identity = "—"
    last_distance = None

    frame_id = 0
    phones, books, yolo_boxes = [], [], []
    paper_rects = []
    hands = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if FRAME_DOWNSCALE > 1.0:
                frame = cv2.resize(frame, (int(frame.shape[1] // FRAME_DOWNSCALE), int(frame.shape[0] // FRAME_DOWNSCALE)))

            h, w = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 1) Face bbox principal
            det_res = face_detector.process(frame_rgb)
            face_bbox = None
            if det_res.detections:
                fb = get_largest_face_bbox(det_res.detections, w, h)
                if fb:
                    x, y, ww, hh = fb
                    face_bbox = (x, y, ww, hh)
                    cv2.rectangle(frame, (x, y), (x+ww, y+hh), (0, 200, 255), 2)

            # 2) A cada N frames: YOLO (celular + book), mãos e "papel"
            if frame_id % RUN_DET_EVERY_N_FRAMES == 0:
                phones, books, yolo_boxes = detect_objects(yolo, frame)
                paper_rects = detect_paper_like_rectangles(frame)
                hands = hands_bboxes(frame_rgb)

            # Desenho de detecções YOLO
            for (x1,y1,x2,y2), conf, name in yolo_boxes:
                color = (40, 40, 255) if name in PHONE_CLASS_NAMES else (90, 200, 90)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                put_text(frame, f"{name} {conf:.2f}", (x1, max(20, y1-8)), scale=0.5, color=(255,255,255))

            # Mãos
            for (x1,y1,x2,y2) in hands:
                cv2.rectangle(frame, (x1,y1), (x2,y2), (255, 180, 40), 2)
                put_text(frame, "hand", (x1, max(20, y1-8)), scale=0.5, color=(255,255,255))

            # Retângulos "papel"
            for (x1,y1,x2,y2) in paper_rects:
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0, 220, 220), 2)
                put_text(frame, "paper-like", (x1, max(20, y1-8)), scale=0.5, color=(0,0,0))

            # 3) Proximidade do rosto
            too_close = False
            if face_bbox:
                x, y, ww, hh = face_bbox
                area_ratio = rect_area_ratio(face_bbox, w, h)
                width_ratio = ww / float(w)
                if (width_ratio >= MAX_FACE_WIDTH_RATIO) or (area_ratio >= MAX_FACE_AREA_RATIO):
                    too_close = True
                put_text(frame, f"Face w%: {width_ratio*100:.1f}  area%: {area_ratio*100:.1f}", (10, 30), scale=0.6)

            # 4) Lógicas de bloqueio
            blocked = False
            reasons = []

            # 4.1 celular na cena
            if len(phones) > 0:
                blocked = True
                reasons.append("Celular detectado")

            # 4.2 mão segurando algo (livro/revista/foto -> 'book')
            holding_book = False
            if hands and books:
                for hb in hands:
                    for bb, conf in books:
                        if iou(hb, bb) > 0.10:
                            holding_book = True
                            break
                    if holding_book:
                        break
            if holding_book:
                blocked = True
                reasons.append("Mão segurando objeto (book)")

            # 4.3 mão + retângulo 'papel'
            holding_paper = False
            if hands and paper_rects:
                for hb in hands:
                    for pr in paper_rects:
                        if iou(hb, pr) > 0.10:
                            holding_paper = True
                            break
                    if holding_paper:
                        break
            if holding_paper:
                blocked = True
                reasons.append("Mão segurando possível folha/revista/foto")

            # 4.4 mão muito próxima do rosto + retângulo perto do rosto (mais conservador)
            if face_bbox and hands:
                fx1, fy1, fww, fhh = face_bbox
                fxyxy = (fx1, fy1, fx1+fww, fy1+fhh)
                hand_near_face = any(iou(fxyxy, hb) > 0.15 for hb in hands)
                if hand_near_face and paper_rects:
                    # se houver um 'papel' cujo centro esteja a <= 1.5 larguras de rosto do centro do rosto
                    fcx, fcy = fx1 + fww/2.0, fy1 + fhh/2.0
                    face_w = float(fww)
                    for pr in paper_rects:
                        pcx = (pr[0] + pr[2]) / 2.0
                        pcy = (pr[1] + pr[3]) / 2.0
                        if np.hypot(pcx - fcx, pcy - fcy) <= 1.5 * face_w:
                            blocked = True
                            reasons.append("Mão + objeto plano perto do rosto")
                            break

            # 4.5 rosto muito próximo
            if too_close:
                blocked = True
                reasons.append("Rosto muito próximo")

            # 5) Reconhecimento (somente se não bloqueado + cooldown)
            now = time.time()
            if RECOGNITION_ENABLED and (not blocked) and ((now - last_recognition_time) > RECOGNITION_COOLDOWN):
                face_frame = frame.copy()
                if face_bbox:
                    x, y, ww, hh = face_bbox
                    pad = int(0.1 * max(ww, hh))
                    xs = max(0, x - pad); ys = max(0, y - pad)
                    xe = min(w, x + ww + pad); ye = min(h, y + hh + pad)
                    face_frame = frame[ys:ye, xs:xe].copy()
                emb = represent_face(face_frame)
                identity, dist = recognize(emb, database)
                last_identity = identity
                last_distance = dist
                last_recognition_time = now

            # 6) Overlay
            status_color = (0, 180, 0) if not blocked else (0, 0, 255)
            status_text = "PRONTO / OK" if not blocked else "BLOQUEADO"
            put_text(frame, f"STATUS: {status_text}", (10, h - 20), scale=0.8, color=status_color, thickness=2)

            if blocked:
                put_text(frame, f"Motivo: {' | '.join(reasons)}", (10, h - 50), scale=0.6)
                put_text(frame, f"Reconhecimento: INATIVO (bloqueado)", (10, h - 80), scale=0.6)
            else:
                dist_txt = f"dist={last_distance:.3f}" if (last_distance is not None) else ""
                put_text(frame, f"Reconhecimento: {last_identity} {dist_txt}", (10, h - 80), scale=0.6)

            put_text(frame, "q: sair", (w - 100, 30), scale=0.5, bg=False)

            cv2.imshow("Anti-Spoofing + DeepFace (Real-time)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            frame_id += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
