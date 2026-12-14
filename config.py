"""Cấu hình trung tâm: tự đọc từ .env (local) hoặc st.secrets (Streamlit Cloud)."""

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def get_secret(key: str, default: str = "") -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


DB_PATH = ROOT_DIR / "reading_agent.db"
PROFILE_PATH = ROOT_DIR / "user_profile.json"

MIN_CHUNK_WORDS = 150
MAX_CHUNK_WORDS = 350
PASS_SCORE = 80
CONDITIONAL_SCORE = 60
DEFAULT_SESSION_MINUTES = 45
