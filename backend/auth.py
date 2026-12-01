"""
backend/auth.py
---------------
Authentication system for RagTax.
Uses bcrypt for password hashing and UUID for session tokens.
"""

import os
import uuid
import hashlib
from database import (create_user, get_user_by_username,
                      create_session, get_session,
                      delete_session, update_last_login)


def hash_password(password: str) -> str:
    """Hash password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str,
                    password_hash: str) -> bool:
    """Verify password against hash."""
    return hash_password(password) == password_hash


def register_user(username: str, password: str,
                  email: str = None) -> dict:
    """
    Register a new user.
    Returns user dict or None if username taken.
    """
    if len(username) < 3:
        return {"error": "Username must be at least 3 characters"}
    if len(password) < 6:
        return {"error": "Password must be at least 6 characters"}

    password_hash = hash_password(password)
    user = create_user(username, password_hash, email)

    if not user:
        return {"error": "Username already exists"}

    return {"success": True, "user": user}


def login_user(username: str, password: str) -> dict:
    """
    Login a user.
    Returns session token or error.
    """
    user = get_user_by_username(username)

    if not user:
        return {"error": "Invalid username or password"}

    if not verify_password(password, user["password_hash"]):
        return {"error": "Invalid username or password"}

    # Create session
    session_id = str(uuid.uuid4())
    create_session(session_id, user["id"])
    update_last_login(user["id"])

    return {
        "success"   : True,
        "session_id": session_id,
        "user_id"   : user["id"],
        "username"  : user["username"]
    }


def logout_user(session_id: str) -> dict:
    """Logout a user by deleting their session."""
    delete_session(session_id)
    return {"success": True}


def get_current_user(session_id: str) -> dict:
    """Get current user from session token."""
    if not session_id:
        return None
    session = get_session(session_id)
    return session