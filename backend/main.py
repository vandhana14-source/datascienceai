from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core.config import settings

from core.database import initialize_database
from api.routes import router

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Autonomous AI-powered Data Science and Machine Learning Platform"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        settings.FRONTEND_URL,
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(
    router,
    prefix=settings.API_PREFIX
)


@app.on_event("startup")
def startup_event():
    initialize_database()

@app.get("/")
def root():
    return {
        "message": "DatascienceAI Backend is running!",
        "docs": "/docs"
    }