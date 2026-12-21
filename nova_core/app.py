from fastapi import FastAPI
from .config import APP_NAME, VERSION
from .routes import router

app = FastAPI(
    title=APP_NAME,
    version=VERSION
)

app.include_router(router)


@app.get("/")
def home():
    return {
        "app": APP_NAME,
        "version": VERSION,
        "status": "online",
        "message": "Welcome to NOVA"
    }