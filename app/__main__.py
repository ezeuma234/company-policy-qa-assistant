"""Start the service:  python -m app   (port from the PORT environment variable, default 8000)."""
import uvicorn

from .config import load_settings

if __name__ == "__main__":
    settings = load_settings()
    uvicorn.run("app.main:app", host=settings.host, port=settings.port)
