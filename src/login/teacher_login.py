from flask import Blueprint, render_template, request, redirect, url_for, flash
from werkzeug.security import check_password_hash
import os
from utils.configuration import load_yaml

# Criar o Blueprint fora da classe
teacher_bp = Blueprint('teacher', __name__,
                      template_folder='template')

# Obtém o diretório do arquivo atual
current_dir = os.path.dirname(os.path.abspath(__file__))
# Sobe dois níveis para chegar na raiz do projeto
project_root = os.path.dirname(os.path.dirname(current_dir))
# Constrói o caminho para o arquivo de configuração
config_file_path = os.path.join(project_root, "configs", "database.yaml")

config = load_yaml(config_file_path)
TEACHER_PASSWORD_HASH = config["teacher"]["password_hash"]

# Decorador da rota diretamente no Blueprint
@teacher_bp.route("/teacher_login", methods=["GET", "POST"])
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