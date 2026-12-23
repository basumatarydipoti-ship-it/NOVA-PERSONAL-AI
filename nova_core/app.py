from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import router
from .health import get_health

app = FastAPI(title="NOVA", version="0.5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://nova-master-ai-web.onrender.com",
        "https://nova-personal-ai-1.onrender.com"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(router)


@app.get("/health")
def health():
    return get_health()
