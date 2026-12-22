import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    PROJECT_NAME = "DatascienceAI"
    VERSION = "1.0.0"
    API_PREFIX = "/api"

    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{PROJECT_ROOT / 'storage' / 'datascienceai.db'}"
    )

    OLLAMA_URL = os.getenv(
        "OLLAMA_URL",
        "http://127.0.0.1:11434"
    )

    FRONTEND_URL = os.getenv(
        "FRONTEND_URL",
        "http://127.0.0.1:5173"
    )


settings = Settings()