from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import routes
from .conversation_intelligence import apply_conversation_intelligence
from .system_intelligence import apply_system_intelligence
from .health import get_health

# Additive guidance; the established NOVA personality remains intact.
apply_conversation_intelligence(routes)
apply_system_intelligence(routes)
router = routes.router

app = FastAPI(title="NOVA", version="0.6.0")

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
