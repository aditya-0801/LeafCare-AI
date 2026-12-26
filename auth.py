
import sqlite3
import hashlib
import secrets

DB_NAME = "users.db"

def create_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        100000
    ).hex()


def register_user(email, password):
    create_database()
    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO users (email, password_hash, salt) VALUES (?, ?, ?)",
            (email.lower().strip(), password_hash, salt)
        )

        conn.commit()
        conn.close()
        return True

    except sqlite3.IntegrityError:
        return False


def login_user(email, password):
    create_database()
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT password_hash, salt FROM users WHERE email = ?",
        (email.lower().strip(),)
    )

    user = cursor.fetchone()
    conn.close()

    if user:
        stored_hash, salt = user
        return secrets.compare_digest(
            hash_password(password, salt),
            stored_hash
        )

    return False
