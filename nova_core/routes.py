
import base64
import hashlib
import hmac
import json
import os
import secrets
import time

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types

from .health import get_health
from .config import NOVA_LOGIN_PASSWORD, NOVA_SESSION_SECRET

router = APIRouter()

SESSION_DURATION = 86400
GEMINI_MODEL = "gemini-2.5-flash"


class LoginRequest(BaseModel):
    password: str


class ChatRequest(BaseModel):
    message: str


def encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def create_token():
    payload = {
        "sub": "Master",
        "exp": int(time.time()) + SESSION_DURATION
    }

    body = encode(json.dumps(payload).encode())

    signature = hmac.new(
        NOVA_SESSION_SECRET.encode(),
        body.encode(),
        hashlib.sha256
    ).digest()

    return body + "." + encode(signature)


def verify_session(authorization: str = Header(default="")):
    if not NOVA_SESSION_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Session security not configured"
        )

    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Login required"
        )

    token = authorization[7:]

    try:
        body, supplied_signature = token.split(".")

        expected_signature = hmac.new(
            NOVA_SESSION_SECRET.encode(),
            body.encode(),
            hashlib.sha256
        ).digest()

        if not secrets.compare_digest(
            supplied_signature,
            encode(expected_signature)
        ):
            raise ValueError("Invalid signature")

        payload = json.loads(
            base64.urlsafe_b64decode(
                body + "=" * (-len(body) % 4)
            )
        )

        if payload.get("sub") != "Master":
            raise ValueError("Invalid user")

        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Expired session")

    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session"
        )


@router.get("/health")
def health():
    return get_health()


@router.post("/login")
def login(request: LoginRequest):
    if not NOVA_LOGIN_PASSWORD or not NOVA_SESSION_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Login is not configured"
        )

    if not secrets.compare_digest(
        request.password,
        NOVA_LOGIN_PASSWORD
    ):
        raise HTTPException(
            status_code=401,
            detail="Incorrect password"
        )

    return {
        "assistant": "NOVA",
        "status": "authenticated",
        "access_token": create_token(),
        "token_type": "bearer",
        "expires_in": SESSION_DURATION
    }


@router.get("/hello", dependencies=[Depends(verify_session)])
def hello():
    return {
        "assistant": "NOVA",
        "message": "Hello Master!",
        "status": "ready"
    }


@router.post("/chat", dependencies=[Depends(verify_session)])
def chat(request: ChatRequest):
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is missing in Render."
        )

    try:
        with genai.Client(api_key=api_key) as client:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=message,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are NOVA, a feminine personal AI assistant. "
                        "Your creator and owner is Master. "
                        "Address him as Master. "
                        "Use she/her pronouns for yourself. "
                        "Be friendly, intelligent, practical and honest. "
                        "Give clear and useful answers."
                    ),
                    temperature=0.7,
                    max_output_tokens=2048
                )
            )

        reply = response.text

        if not reply:
            raise ValueError("Gemini returned an empty response.")

        return {
            "assistant": "NOVA",
            "owner": "Master",
            "reply": reply
        }

    except Exception as exc:
        print("GEMINI ERROR:", repr(exc))

        raise HTTPException(
            status_code=502,
            detail="Gemini connection failed. Check Render logs."
        )
