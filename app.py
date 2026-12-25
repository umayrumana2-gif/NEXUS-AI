import os
import sys
import subprocess
import threading

from flask import (
    Flask, render_template, jsonify,
    session, redirect, url_for
)

from auth_routes import auth
from auth_db import init_db

app = Flask(__name__)

app.secret_key = os.environ.get(
    "NEXUS_SECRET_KEY",
    "local-development-key-change-before-deployment"
)

init_db()
app.register_blueprint(auth)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GESTURE_FILE = os.path.join(
    BASE_DIR, "nexus_gesture_control_selective_pause.py"
)

gesture_process = None
process_lock = threading.Lock()


@app.route("/")
def home():
    if "user_id" not in session:
        return redirect(url_for("auth.login"))

    return render_template(
        "index.html",
        user_name=session.get("user_name")
    )


@app.route("/start", methods=["POST"])
def start_gesture():
    global gesture_process

    if "user_id" not in session:
        return jsonify({"status": "unauthorized"}), 401

    with process_lock:
        if gesture_process is not None and gesture_process.poll() is None:
            return jsonify({
                "status": "already_running",
                "message": "Gesture control is already running."
            })

        if not os.path.isfile(GESTURE_FILE):
            return jsonify({
                "status": "error",
                "message": "Gesture control Python file not found."
            }), 404

        try:
            gesture_process = subprocess.Popen(
                [sys.executable, GESTURE_FILE],
                cwd=BASE_DIR
            )

            return jsonify({
                "status": "success",
                "message": "NEXUS AI gesture control started!"
            })

        except Exception as error:
            return jsonify({
                "status": "error",
                "message": str(error)
            }), 500


@app.route("/stop", methods=["POST"])
def stop_gesture():
    global gesture_process

    if "user_id" not in session:
        return jsonify({"status": "unauthorized"}), 401

    with process_lock:
        if gesture_process is not None and gesture_process.poll() is None:
            gesture_process.terminate()
            gesture_process.wait(timeout=5)
            gesture_process = None

            return jsonify({
                "status": "success",
                "message": "Gesture control stopped."
            })

        return jsonify({
            "status": "stopped",
            "message": "Gesture control is not running."
        })


@app.route("/status")
def status():
    if "user_id" not in session:
        return jsonify({"status": "unauthorized"}), 401

    running = (
        gesture_process is not None
        and gesture_process.poll() is None
    )

    return jsonify({"running": running})


if __name__ == "__main__":
    print("NEXUS AI Website is starting...")
    app.run(host="127.0.0.1", port=5000, debug=False)