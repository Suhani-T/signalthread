from functools import lru_cache

from google import genai

from backend.app.config import Settings


@lru_cache
def get_settings():
    return Settings()


@lru_cache
def get_gemini_client():

    settings = get_settings()

    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    return genai.Client(
        api_key=settings.GEMINI_API_KEY
    )


def get_gemini_model():

    return get_settings().GEMINI_MODEL