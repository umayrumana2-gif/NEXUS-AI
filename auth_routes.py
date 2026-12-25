from flask import (
    Blueprint, render_template, request,
    redirect, url_for, session, flash
)

from auth_db import create_user, verify_user

auth = Blueprint("auth", __name__)


@auth.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not full_name or not email or not password:
            flash("Please fill in all fields.")
            return redirect(url_for("auth.signup"))

        if len(password) < 8:
            flash("Password must contain at least 8 characters.")
            return redirect(url_for("auth.signup"))

        if password != confirm_password:
            flash("Passwords do not match.")
            return redirect(url_for("auth.signup"))

        success, message = create_user(
            full_name, email, password
        )

        if success:
            flash("Account created! Please log in.")
            return redirect(url_for("auth.login"))

        flash(message)

    return render_template("signup.html")


@auth.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = verify_user(email, password)

        if user:
            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]

            return redirect(url_for("home"))

        flash("Invalid email or password.")

    return render_template("login.html")


@auth.route("/logout")
def logout():

    session.clear()
    flash("You have logged out successfully.")

    return redirect(url_for("auth.login"))