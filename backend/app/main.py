
from fastapi import FastAPI
from sqlalchemy import text

from backend.app.database.connection import engine

app = FastAPI(
    title="SignalThread API",
    description="AI-powered personalized news intelligence platform",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Welcome to SignalThread API"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.get("/health/db")
def database_health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "connected"
        }

    except Exception:
        return {
            "status": "unhealthy",
            "database": "disconnected"
        }
