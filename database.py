
import sqlite3
import hashlib
import secrets
import os

DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "spamguard.db"
)


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                message TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL,
                source TEXT DEFAULT 'Single',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)


def hash_password(password, salt=None):

    if salt is None:
        salt = secrets.token_hex(16)

    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        bytes.fromhex(salt),
        310000
    ).hex()

    return salt, hashed


def register_user(username, password):

    username = username.strip()

    if len(username) < 3:
        return False, "Username must have at least 3 characters."

    if len(password) < 8:
        return False, "Password must have at least 8 characters."

    salt, hashed = hash_password(password)

    try:

        with get_connection() as conn:

            conn.execute(
                """
                INSERT INTO users
                (username, salt, password_hash)
                VALUES (?, ?, ?)
                """,
                (username, salt, hashed)
            )

        return True, "Account created successfully!"

    except sqlite3.IntegrityError:
        return False, "Username already exists."


def login_user(username, password):

    with get_connection() as conn:

        user = conn.execute(
            """
            SELECT id, salt, password_hash
            FROM users
            WHERE username = ?
            """,
            (username.strip(),)
        ).fetchone()

    if not user:
        return None

    user_id, salt, stored_hash = user

    _, calculated_hash = hash_password(password, salt)

    if secrets.compare_digest(calculated_hash, stored_hash):
        return user_id

    return None


def save_prediction(
    user_id,
    message,
    prediction,
    confidence,
    source="Single"
):

    with get_connection() as conn:

        conn.execute(
            """
            INSERT INTO predictions
            (user_id, message, prediction, confidence, source)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user_id,
                message,
                prediction,
                confidence,
                source
            )
        )


def get_history(user_id):

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT id, message, prediction,
                   confidence, source, created_at
            FROM predictions
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,)
        ).fetchall()

    return rows


def delete_history(user_id):

    with get_connection() as conn:

        conn.execute(
            "DELETE FROM predictions WHERE user_id = ?",
            (user_id,)
        )


def get_user_stats(user_id):

    with get_connection() as conn:

        total = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id = ?",
            (user_id,)
        ).fetchone()[0]

        spam = conn.execute(
            """
            SELECT COUNT(*) FROM predictions
            WHERE user_id = ? AND prediction = 'SPAM'
            """,
            (user_id,)
        ).fetchone()[0]

        ham = total - spam

    return total, spam, ham
