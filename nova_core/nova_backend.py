from fastapi import FastAPI
from datetime import datetime

app = FastAPI(
    title="NOVA Backend",
    description="NOVA's independent API",
    version="0.2.0"
)


@app.get("/")
def home():
    return {
        "app": "NOVA",
        "status": "online",
        "message": "Welcome to NOVA Backend"
    }


@app.get("/status")
def status():
    return {
        "backend": "ready",
        "version": "0.2.0",
        "time": datetime.now().isoformat()
    }


@app.get("/hello")
def hello():
    return {
        "message": "Hello Master!",
        "assistant": "NOVA"
    }