import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    PROJECT_NAME = "DatascienceAI"
    VERSION = "1.0.0"
    API_PREFIX = "/api"

    # =========================================
    # STORAGE CONFIGURATION
    # =========================================

    STORAGE_DIR = Path(
        os.getenv(
            "STORAGE_DIR",
            str(PROJECT_ROOT / "storage")
        )
    ).expanduser().resolve()

    STORAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # =========================================
    # DATABASE CONFIGURATION
    # =========================================

    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{STORAGE_DIR / 'datascienceai.db'}"
    )

    # =========================================
    # AI CONFIGURATION
    # =========================================

    OLLAMA_URL = os.getenv(
        "OLLAMA_URL",
        "http://127.0.0.1:11434"
    )

    # =========================================
    # FRONTEND CONFIGURATION
    # =========================================

    FRONTEND_URL = os.getenv(
        "FRONTEND_URL",
        "http://127.0.0.1:5173"
    )


settings = Settings()