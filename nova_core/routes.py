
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
GEMINI_MODEL = "gemini-3.5-flash-lite"

MAX_GEMINI_ATTEMPTS = 3
RETRY_DELAYS = [1, 2]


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


def is_retryable_error(exc):
    status = str(
        getattr(exc, "status_code", "")
        or getattr(exc, "code", "")
    )

    error_text = repr(exc).upper()

    retryable_statuses = ("429", "500", "502", "503", "504")

    if any(code in status for code in retryable_statuses):
        return True

    retryable_messages = (
        "UNAVAILABLE",
        "RESOURCE_EXHAUSTED",
        "TOO MANY REQUESTS",
        "INTERNAL SERVER ERROR",
        "BAD GATEWAY",
        "GATEWAY TIMEOUT",
        "503",
        "429",
        "500",
        "502",
        "504",
    )

    return any(term in error_text for term in retryable_messages)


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
            detail="Gemini API key is missing."
        )

    last_error = None

    for attempt in range(MAX_GEMINI_ATTEMPTS):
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
                        max_output_tokens=2048
                    )
                )

            reply = response.text

            if not reply:
                raise ValueError(
                    "Gemini returned an empty response."
                )

            return {
                "assistant": "NOVA",
                "owner": "Master",
                "reply": reply
            }

        except Exception as exc:
            last_error = exc

            print(
                f"GEMINI ERROR attempt {attempt + 1}/"
                f"{MAX_GEMINI_ATTEMPTS}:",
                repr(exc)
            )

            if not is_retryable_error(exc):
                break

            if attempt < MAX_GEMINI_ATTEMPTS - 1:
                delay = RETRY_DELAYS[attempt]
                print(f"Retrying Gemini in {delay} seconds...")
                time.sleep(delay)

    print("GEMINI FINAL ERROR:", repr(last_error))

    if last_error and is_retryable_error(last_error):
        raise HTTPException(
            status_code=503,
            detail="Gemini is temporarily busy. Please try again shortly."
        )

    raise HTTPException(
        status_code=502,
        detail="Gemini request failed. Check Render logs."
    )
