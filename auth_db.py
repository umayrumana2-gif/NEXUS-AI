import sqlite3
import os

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "nexus_users.db")


def get_connection():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def create_user(full_name, email, password):
    password_hash = generate_password_hash(password)

    try:
        with get_connection() as conn:
            conn.execute("""
                INSERT INTO users
                (full_name, email, password_hash)
                VALUES (?, ?, ?)
            """, (full_name, email.lower(), password_hash))

        return True, "Account created successfully!"

    except sqlite3.IntegrityError:
        return False, "This email is already registered."


def verify_user(email, password):
    with get_connection() as conn:
        user = conn.execute("""
            SELECT * FROM users WHERE email = ?
        """, (email.lower(),)).fetchone()

    if user and check_password_hash(
        user["password_hash"], password
    ):
        return user

    return None