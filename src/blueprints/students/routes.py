#attendance, submit_info, remove_student, edit_student, get_attendance_history, reupload_photo_form_corrected, recapture

from . import students_bp  # importa o objeto criado no __init__.py
from flask import request, redirect, url_for, flash, current_app
from . import students_bp
from src.services.cache import reload_database_cache
import os
import cv2
# ajuste de imports das suas libs de face (mantenha como você usa no projeto)
from detection.face_matching import detect_faces, align_face, extract_features
# se o anti-spoofing for obrigatório, importe e use como no seu projeto:
# from detection.anti_spoofing import some_fn

print("Acessou as rotas de 'studentes'")

@students_bp.route("/")
def home():
    return "OK - studentes"

@students_bp.route("/submit_info", methods=["POST"])
def submit_info():
    try:
        app = current_app
        state = app.extensions["state"]
        db = app.extensions.get("firebase_db")

        # Form
        name = request.form.get("name")
        email = request.form.get("email")
        userType = request.form.get("userType")
        classes = request.form.getlist("classes")
        password = request.form.get("password")

        # Última imagem capturada (vem do estado, não mais de app.last_captured_image)
        last_img = getattr(state, "last_captured_image", None)
        if not last_img:
            flash("Erro: Nenhuma imagem foi capturada recentemente.", "error")
            return redirect(url_for("main.add_info"))

        studentId, _ = os.path.splitext(last_img)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], last_img)

        if not os.path.exists(file_path):
            flash(f"Erro: Arquivo de imagem não encontrado: {file_path}", "error")
            return redirect(url_for("main.add_info"))

        data = cv2.imread(file_path)
        if data is None:
            flash(f"Erro ao ler imagem: {file_path}", "error")
            return redirect(url_for("main.add_info"))

        # Detecta rostos
        faces = detect_faces(data)
        if not faces:
            flash("Nenhum rosto detectado na imagem capturada.", "warning")
            return redirect(url_for("main.add_info"))

        embedding = None
        for face in faces:
            try:
                aligned_face = align_face(data, face)
                if aligned_face is None:
                    app.logger.warning("Falha ao alinhar rosto")
                    continue

                embedding_result, spoofing_info = extract_features(aligned_face, check_spoofing=False)

                # Se tiver anti-spoofing na sua função, mantenha esta verificação
                if isinstance(spoofing_info, dict) and spoofing_info.get("spoofing_detected", False):
                    app.logger.warning("SPOOFING detectado para %s (conf=%.2f)",
                                       name, spoofing_info.get("confidence", 0.0))
                    continue

                if embedding_result is not None:
                    embedding = embedding_result
                    app.logger.info("Embedding extraído com sucesso para %s", name)
                    break
            except Exception as face_proc_err:
                app.logger.exception("Erro ao processar face para %s: %s", name, face_proc_err)

        if embedding is None:
            flash("Não foi possível extrair as características faciais. Tente novamente.", "error")
            return redirect(url_for("main.add_info"))

        student_data = {
            "name": name,
            "email": email,
            "userType": userType,
            "classes": {c: 0 for c in classes},
            "password": password,
            "embeddings": embedding,
        }

        # Persiste no RTDB (suporta firebase_admin.db.reference ou Pyrebase .child().set())
        if not db:
            app.logger.error("DB não inicializado; não foi possível salvar aluno.")
            flash("Erro interno: DB não inicializado.", "error")
            return redirect(url_for("main.add_info"))

        try:
            if hasattr(db, "reference"):  # firebase_admin
                db.reference(f"Students/{studentId}").set(student_data)
            else:                          # Pyrebase-like
                db.child(f"Students/{studentId}").set(student_data)
        except Exception:
            app.logger.exception("Falha ao salvar aluno no DB")
            flash("Erro ao salvar no banco de dados.", "error")
            return redirect(url_for("main.add_info"))

        # Recarrega cache de embeddings para reconhecer imediatamente
        reload_database_cache()

        flash(f"Cadastro de {name} realizado com sucesso!", "success")
        return redirect(url_for("main.home"))  # endpoint do blueprint 'main'
    except Exception as e:
        current_app.logger.exception("Erro ao submeter informações")
        flash(f"Erro ao submeter informações: {e}", "error")
        return redirect(url_for("main.add_info"))
