from flask import Flask, render_template
from flask import request, redirect, url_for, Response, flash, jsonify
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename
import os
import cv2
from datetime import datetime
import firebase_admin
from firebase_admin import credentials
from firebase_admin import db
from firebase_admin import storage
from detection.face_matching import detect_faces, align_face
from detection.face_matching import extract_features, match_face
from utils.configuration import load_yaml

config_file_path = load_yaml("configs/database.yaml")

TEACHER_PASSWORD_HASH = config_file_path["teacher"]["password_hash"]
# print(TEACHER_PASSWORD_HASH)

# Initialize Firebase
try:
    cred = credentials.Certificate(config_file_path["firebase"]["pathToServiceAccount"])
    firebase_admin.initialize_app(
        cred,
        {
            "databaseURL": config_file_path["firebase"]["databaseURL"],
            "storageBucket": config_file_path["firebase"]["storageBucket"],
        },
    )
except Exception as e:
    print(f"Erro ao inicializar o Firebase: {e}")

def upload_database(filename):
    """
    Checks if a file with the given filename already exists in the
    database storage, and if not, uploads the file to the database.
    """
    valid = False
    error = None
    try:
        # If the fileName exists in the database storage, then continue
        if storage.bucket().get_blob(filename):
            valid = True
            error = f"<h1>{filename} already exists in the database</h1>"

        # First check if the name of the file is a number
        if not filename[:-4].isdigit():
            valid = True
            error = f"<h1>Please make sure that the name of the {filename} is a number</h1>"

        if not valid:
            # Image to database
            filename = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            bucket = storage.bucket()
            blob = bucket.blob(filename)
            blob.upload_from_filename(filename)
            error = None
    except Exception as e:
        error = f"Erro ao fazer upload para o banco de dados: {e}"
        valid = True
    return valid, error


def match_with_database(img, database):
    '''The function "match_with_database" takes an image and a database as input, detects faces in the
    image, aligns and extracts features from each face, and matches the face to a face in the database.
    '''
    global match
    match = None
    try:
        # Detect faces in the frame
        faces = detect_faces(img)

        # Draw the rectangle around each face
        for x, y, w, h in faces:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 4)

        # save the image
        cv2.imwrite("static/recognized/recognized.png", img)

        for face in faces:
            try:
                # Align the face
                aligned_face = align_face(img, face)

                # Extract features from the face
                embedding = extract_features(aligned_face)

                embedding = embedding[0]["embedding"]

                # Match the face to a face in the database
                match = match_face(embedding, database)

                if match is not None:
                    return f"Match found: {match}"
                else:
                    return "No match found"
            except Exception as e:
                #print(f"Erro ao processar rosto: {e}")
                return "No face detected"
            # break # TODO: remove this line to detect all faces in the frame
    except Exception as e:
        print(f"Erro ao processar imagem: {e}")
        return "Erro ao processar imagem"


app = Flask(__name__, template_folder="template")
app.secret_key = "123456"  # Add this line

# Specify the directory to save uploaded images
UPLOAD_FOLDER = "static/images"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    try:
        return render_template("home.html")
    except Exception as e:
        print(f"Erro ao renderizar home: {e}")
        return "Erro ao renderizar home"


@app.route("/add_info")
def add_info():
    try:
        return render_template("add_info.html")
    except Exception as e:
        print(f"Erro ao renderizar add_info: {e}")
        return "Erro ao renderizar add_info"


@app.route("/teacher_login", methods=["GET", "POST"])
def teacher_login():
    try:
        if request.method == "POST":
            password = request.form.get("password")
            if check_password_hash(TEACHER_PASSWORD_HASH, password):
                return redirect(url_for("attendance"))
            else:
                flash("Incorrect password")
        return render_template("teacher_login.html")
    except Exception as e:
        print(f"Erro ao processar login do professor: {e}")
        return "Erro ao processar login do professor"


@app.route("/attendance")
def attendance():
    try:
        ref = db.reference("Students")
        students_data = ref.get()
        
        # Se não houver nenhum dado, renderiza com um dicionário vazio
        if not students_data:
            return render_template("attendance.html", students={})
        
        students = {}
        # Se os dados forem uma lista, itera usando enumerate
        if isinstance(students_data, list):
            # Caso a lista contenha um elemento vazio (ex: índice 0 sem dados), você pode pular
            for i, studentInfo in enumerate(students_data):
                if studentInfo is None:
                    continue  # Pula entradas inválidas
                students[i] = [
                    studentInfo.get("name", "Sem nome"),
                    studentInfo.get("email", "Sem email"),
                    studentInfo.get("userType", "Desconhecido"),
                    studentInfo.get("classes", {})
                ]
        # Se os dados forem um dicionário, itera normalmente
        elif isinstance(students_data, dict):
            for key, studentInfo in students_data.items():
                if studentInfo is None:
                    continue
                students[key] = [
                    studentInfo.get("name", "Sem nome"),
                    studentInfo.get("email", "Sem email"),
                    studentInfo.get("userType", "Desconhecido"),
                    studentInfo.get("classes", {})
                ]
        else:
            # Caso não seja lista nem dicionário
            return render_template("attendance.html", students={})
        
        return render_template("attendance.html", students=students)
    except Exception as e:
        print(f"Erro ao renderizar attendance: {e}")
        return "Erro ao renderizar attendance"




@app.route("/upload", methods=["POST"])
def upload():
    global filename
    try:
        # Check if a file was uploaded
        if "file" not in request.files:
            return "No file uploaded", 400

        file = request.files["file"]

        # Check if the file is one of the allowed types/extensions
        if file.filename == "":
            return "No selected file", 400

        if file and allowed_file(file.filename):
            # Make the filename safe, remove unsupported chars
            filename = secure_filename(file.filename)
            # change the name of the file to the studentId
            # Information to database
            ref = db.reference("Students")
            try:
                # Obtain the last studentId number from the database
                studentId = len(ref.get())
            except TypeError:
                studentId = 1

            filename = f"{studentId}.png"

            # Move the file from the temporal folder to
            # the upload folder we setup
            file.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))

            # Upload the file to the database
            val, err = upload_database(filename)

            if val:
                return err

            # Redirect the user to the uploaded_file route, which
            # will basically show on the browser the uploaded file
            return redirect(url_for("add_info"))

        return "File upload failed", 400
    except Exception as e:
        print(f"Erro ao fazer upload: {e}")
        return f"Erro ao fazer upload: {e}", 500

def allowed_file(filename):
    # Put your allowed file types here
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    try:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")  # for browser cache
        # Generate the URL of the image
        url = url_for("static", filename="images/" + filename, v=timestamp)
        # Return an HTML string that includes an <img> tag
        return f'<h1>File uploaded successfully</h1><img src="{url}" alt="Uploaded image">'
    except Exception as e:
        print(f"Erro ao exibir arquivo enviado: {e}")
        return f"Erro ao exibir arquivo enviado: {e}", 500


@app.route("/video_feed")
def video_feed():
    try:
        return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    except Exception as e:
        print(f"Erro no video_feed: {e}")
        return f"Erro no video_feed: {e}", 500


@app.route("/capture", methods=["POST"])
def capture():
    global filename
    try:
        ret, frame = video.read()
        if ret:
            # Information to database
            ref = db.reference("Students")

            try:
                # Obtain the last studentId number from the database
                studentId = len(ref.get())

            except TypeError:
                studentId = 1

            # Save the image
            filename = f"{studentId}.png"
            # Save the frame as an image
            cv2.imwrite(os.path.join(app.config["UPLOAD_FOLDER"], filename), frame)

            # Upload the file to the database
            val, err = upload_database(filename)

            if val:
                return err
        # Redirect to the success page
        return redirect(url_for("add_info"))
    except Exception as e:
        print(f"Erro ao capturar imagem: {e}")
        return f"Erro ao capturar imagem: {e}", 500


@app.route("/success/<filename>")
def success(filename):
    try:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")  # for browser cache
        # Generate the URL of the image
        url = url_for("static", filename="images/" + filename, v=timestamp)
        # Return an HTML string that includes an <img> tag
        return f'<h1>{filename} image uploaded successfully to the database</h1><img src="{url}" alt="Uploaded image">'
    except Exception as e:
        print(f"Erro ao exibir sucesso: {e}")
        return f"Erro ao exibir sucesso: {e}", 500


@app.route("/submit_info", methods=["POST"])
def submit_info():
    try:
        # Get the form data
        name = request.form.get("name")
        email = request.form.get("email")
        userType = request.form.get("userType")
        classes = request.form.getlist("classes")  # Get all selected classes
        password = request.form.get("password")

        # Get the last uploaded image
        studentId, _ = os.path.splitext(filename)
        fileName = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        data = cv2.imread(fileName)

        # Detect faces in the image
        faces = detect_faces(data)

        for face in faces:
            # Align the face
            aligned_face = align_face(data, face)

            # Extract features from the face
            embedding = extract_features(aligned_face)
            break

        # Add the information to the database
        ref = db.reference("Students")
        data = {
            str(studentId): {
                "name": name,
                "email": email,
                "userType": userType,
                "classes": {class_: int("0") for class_ in classes},
                "password": password,
                "embeddings": embedding[0]["embedding"],
            }
        }

        for key, value in data.items():
            ref.child(key).set(value)

        return redirect(url_for("success", filename=filename))
    except Exception as e:
        print(f"Erro ao submeter informações: {e}")
        return f"Erro ao submeter informações: {e}", 500


@app.route("/recognize", methods=["GET", "POST"])
def recognize():
    global detection
    try:
        ret, frame = video.read()
        if ret:
            ref = db.reference("Students")
            students_data = ref.get()
            database = {}
            if students_data:
                # Se os dados forem uma lista
                if isinstance(students_data, list):
                    for i, studentInfo in enumerate(students_data):
                        if studentInfo is None:
                            continue  # Pula registros nulos
                        studentName = studentInfo.get("name")
                        studentEmbedding = studentInfo.get("embeddings")
                        if studentName is not None and studentEmbedding is not None:
                            database[studentName] = studentEmbedding
                # Se os dados forem um dicionário
                elif isinstance(students_data, dict):
                    for key, studentInfo in students_data.items():
                        if studentInfo is None:
                            continue  # Pula registros nulos
                        studentName = studentInfo.get("name")
                        studentEmbedding = studentInfo.get("embeddings")
                        if studentName is not None and studentEmbedding is not None:
                            database[studentName] = studentEmbedding

            detection = match_with_database(frame, database)
        return redirect(url_for("select_class"))
    except Exception as e:
        print(f"Erro ao reconhecer: {e}")
        return f"Erro ao reconhecer: {e}", 500



@app.route("/select_class", methods=["GET", "POST"])
def select_class():
    try:
        if request.method == "POST":
            # Obtém a classe selecionada
            selected_class = request.form.get("classes")

            # Gera a URL da imagem (para evitar cache, acrescenta timestamp)
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            url = url_for("static", filename="recognized/recognized.png", v=timestamp)

            ref = db.reference("Students")
            students_data = ref.get()

            # Verifica se há dados; se não houver, renderiza a tela de seleção sem alunos
            if not students_data:
                return render_template("select_class.html")

            # Se os dados forem uma lista
            if isinstance(students_data, list):
                for i, studentInfo in enumerate(students_data):
                    if studentInfo is None:
                        continue  # Pula registros nulos
                    # Usa .get() para acessar os dados de forma segura
                    if match == studentInfo.get("name"):
                        classes_info = studentInfo.get("classes", {})
                        if selected_class in classes_info:
                            current_count = classes_info.get(selected_class, 0)
                            # Atualiza a presença para a classe selecionada
                            ref.child(f"{i}/classes/{selected_class}").set(current_count + 1)
                            return f'<h2>Selected Class: {selected_class} - {detection}</h2><img src="{url}" alt="Recognized face">'
                        else:
                            return f'<h2>Student not in class - {detection}</h2><img src="{url}" alt="Recognized face">'
            # Se os dados forem um dicionário
            elif isinstance(students_data, dict):
                for student_id, studentInfo in students_data.items():
                    if studentInfo is None:
                        continue  # Pula registros nulos
                    if match == studentInfo.get("name"):
                        classes_info = studentInfo.get("classes", {})
                        if selected_class in classes_info:
                            current_count = classes_info.get(selected_class, 0)
                            ref.child(f"{student_id}/classes/{selected_class}").set(current_count + 1)
                            return f'<h2>Selected Class: {selected_class} - {detection}</h2><img src="{url}" alt="Recognized face">'
                        else:
                            return f'<h2>Student not in class - {detection}</h2><img src="{url}" alt="Recognized face">'
            # Se nenhum aluno corresponder, renderiza a página de seleção novamente
            return render_template("select_class.html")
        else:
            # Método GET: renderiza a tela de seleção
            return render_template("select_class.html")
    except Exception as e:
        print(f"Erro ao selecionar classe: {e}")
        return f"Erro ao selecionar classe: {e}", 500


def gen_frames():
    global video
    try:
        video = cv2.VideoCapture(0)
        while True:
            success, frame = video.read()
            if not success:
                break
            else:
                ret, buffer = cv2.imencode(".jpg", frame)
                frame = buffer.tobytes()
            yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
    except Exception as e:
        print(f"Erro ao gerar frames: {e}")
        # Consider yielding an error frame or handling the error differently
        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + b"" + b"\r\n") # Yield empty frame on error

@app.route("/real_time")
def real_time():
    try:
        return render_template("real_time.html")
    except Exception as e:
        print(f"Erro ao carregar a página de presença em tempo real: {e}")
        return "Erro ao carregar a página de presença em tempo real", 500
    
@app.route('/video_feed_real_time')
def video_feed_real_time():
    return Response(gen_frames_real_time(), mimetype='multipart/x-mixed-replace; boundary=frame')

import time
import cv2
# Variáveis globais para controle dos eventos de reconhecimento
recognized_events = []  # Lista que armazenará os eventos a serem enviados para o front-end

# Essa função gera os frames da câmera em tempo real
def gen_frames_real_time():
    global recognized_events
    video = cv2.VideoCapture(0)  # Inicializa a câmera
    ref = db.reference("Students")  # Conecta ao banco de dados

    # Dicionários para controlar o tempo de detecção e se o modal já foi disparado
    user_detection_times = {}  # Ex: {"João": tempo_inicial}
    user_modal_triggered = {}  # Ex: {"João": True/False}

    while True:
        success, frame = video.read()
        if not success:
            break

        faces = detect_faces(frame)
        if faces is None or len(faces) == 0:
            faces = []
            # Se nenhum rosto for detectado, limpamos os tempos
            user_detection_times.clear()
            user_modal_triggered.clear()
            cv2.putText(frame, "Aguardando rosto...", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        else:
            # Obtém dados do banco de dados
            database = {}
            students = ref.get()
            if isinstance(students, list):
                for studentInfo in students:
                    if isinstance(studentInfo, dict) and "name" in studentInfo and "embeddings" in studentInfo:
                        database[studentInfo["name"]] = studentInfo["embeddings"]

            for face in faces:
                x, y, w, h = face
                try:
                    aligned_face = align_face(frame, face)
                    embedding_data = extract_features(aligned_face)
                    if embedding_data:
                        embedding = embedding_data[0]["embedding"]
                        match_name = match_face(embedding, database)
                        label = match_name if match_name else "Desconhecido"
                        color = (0, 255, 0) if match_name else (0, 0, 255)

                        # Lógica de detecção contínua por 2 segundos
                        if match_name:
                            current_time = time.time()
                            if label not in user_detection_times:
                                # Registra o horário da primeira detecção
                                user_detection_times[label] = current_time
                                user_modal_triggered[label] = False
                            else:
                                # Se já estiver detectado e ainda não foi disparado o modal
                                if (current_time - user_detection_times[label] >= 2) and not user_modal_triggered[label]:
                                    # Adiciona o evento para o front-end
                                    recognized_events.append({"user": label, "timestamp": current_time})
                                    user_modal_triggered[label] = True
                        else:
                            # Se não for reconhecido, opcionalmente podemos remover ou resetar o tempo
                            if label in user_detection_times:
                                del user_detection_times[label]
                                del user_modal_triggered[label]

                        # Desenha o retângulo e exibe o nome
                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(frame, label, (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                except Exception as e:
                    continue

        ret, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")


# Endpoint para fornecer os eventos de reconhecimento
@app.route('/get_recognitions')
def get_recognitions():
    global recognized_events
    # Retorna os eventos e, em seguida, limpa a lista para que não sejam reenviados
    events = recognized_events.copy()
    recognized_events.clear()
    return jsonify(events)



@app.route("/remove_student/<student_id>", methods=["DELETE"])
def remove_student(student_id):
    try:
        ref = db.reference(f"Students/{student_id}")  # Caminho do aluno no banco
        student = ref.get()

        if student is None:
            return jsonify({"success": False, "message": "Usuário não encontrado"}), 404

        # Remove o aluno do Firebase
        ref.delete()

        return jsonify({"success": True, "message": "Usuário removido com sucesso!"})

    except Exception as e:
        print(f"Erro ao remover aluno: {e}")
        return jsonify({"success": False, "message": f"Erro ao remover aluno: {e}"}), 500


if __name__ == "__main__":
    app.run(debug=True)