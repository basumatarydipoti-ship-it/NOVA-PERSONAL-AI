
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel

from .health import get_health
from .config import NOVA_API_KEY

def verify_api_key(x_api_key: str = Header(default="")):
    if not NOVA_API_KEY:
        raise HTTPException(status_code=503, detail="Authentication not configured")

    if not secrets.compare_digest(x_api_key, NOVA_API_KEY):
        raise HTTPException(status_code=401, detail="Unauthorized")

router = APIRouter()

class ChatRequest(BaseModel):
    message: str

@router.get("/health")
def health():
    return get_health()

@router.get("/hello", dependencies=[Depends(verify_api_key)])
def hello():
    return {
        "assistant": "NOVA",
        "message": "Hello Master!",
        "status": "ready"
    }

@router.post("/chat", dependencies=[Depends(verify_api_key)])
def chat(request: ChatRequest):
    message = request.message.strip()

    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    return {
        "assistant": "NOVA",
        "owner": "Master",
        "message_received": message,
        "reply": "Hello Master! My AI brain is not connected yet."
    }
