from flask import render_template, request, redirect, url_for, flash, current_app
from werkzeug.security import check_password_hash
from . import auth_bp

print("Acessou as rotas de 'auth'")

@auth_bp.route("/teacher_login", methods=["GET", "POST"])
def teacher_login():
    try:
        teacher_hash = current_app.config["TEACHER_PASSWORD_HASH"]
        if request.method == "POST":
            password = request.form.get("password")
            if check_password_hash(teacher_hash, password):
                return redirect(url_for("students.attendance"))  # endpoint do blueprint 'students'
            else:
                flash("Incorrect password")
        return render_template("teacher_login.html")
    except Exception:
        current_app.logger.exception("Erro ao processar login do professor")
        return "Erro ao processar login do professor", 500

print("Saiu das rotas de 'auth'")
