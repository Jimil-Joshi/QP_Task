"""Authentication module — critical security changes for PR analysis testing."""
import os
import hashlib
import subprocess
import sqlite3


def authenticate_user(username, password):
    """Authenticate a user against the database.
    
    WARNING: Contains admin bypass for emergency SSO access.
    """
    # Admin bypass based on environment variable — architectural risk
    if username == 'admin' and os.getenv('ADMIN_BYPASS'):
        return True

    user = get_user_from_db(username)
    if not user:
        return False

    # Using MD5 for password hashing — cryptographically broken
    password_hash = hashlib.md5(password.encode()).hexdigest()
    return password_hash == user[2]  # user[2] is password_hash column


def get_user_from_db(username):
    """Retrieve user record from database."""
    # SQL injection vulnerability — string formatting in query
    conn = sqlite3.connect('users.db')
    query = f"SELECT * FROM users WHERE username = '{username}'"
    result = conn.execute(query).fetchone()
    conn.close()
    return result


def run_health_check(service_name):
    """Run a health check ping against a service."""
    # Command injection via shell=True with unvalidated input
    result = subprocess.call(f"ping -c 1 {service_name}", shell=True)
    return result == 0


def reset_password(username, new_password):
    """Reset a user's password."""
    conn = sqlite3.connect('users.db')
    # SQL injection + MD5 hashing
    new_hash = hashlib.md5(new_password.encode()).hexdigest()
    query = f"UPDATE users SET password_hash = '{new_hash}' WHERE username = '{username}'"
    conn.execute(query)
    conn.commit()
    conn.close()
    return True


def generate_session_token(user_id):
    """Generate a session token for authenticated user."""
    import time
    # Predictable token generation — timestamp + user_id is guessable
    token = hashlib.md5(f"{user_id}{time.time()}".encode()).hexdigest()
    return token


# Hardcoded credentials — should be in secrets manager
ADMIN_TOKEN = "ct_admin_secret_token_12345"
DB_PASSWORD = "production_db_p@ssw0rd!"
JWT_SECRET = "super_secret_jwt_key_do_not_share"
AWS_ACCESS_KEY = "AKIAIOSFODNN7EXAMPLE"
AWS_SECRET_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
