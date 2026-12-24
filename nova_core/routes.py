import base64
import hmac
import json
import os
import time
import secrets
import re

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Header
from pydantic import BaseModel
from google import genai
from google.genai import types

from sqlalchemy import (
    create_engine,
    String,
    Text,
    DateTime,
    Integer,
    select,
    desc,
    func,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker,
    Session,
)


router = APIRouter()


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

DATABASE_URL = os.getenv("DATABASE_URL")

if DATABASE_URL:
    if DATABASE_URL.startswith("postgres://"):
        DATABASE_URL = DATABASE_URL.replace(
            "postgres://",
            "postgresql+psycopg://",
            1
        )
    elif DATABASE_URL.startswith("postgresql://"):
        DATABASE_URL = DATABASE_URL.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1
        )

    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=2,
        max_overflow=0,
    )

    SessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )
else:
    engine = None
    SessionLocal = None


class Base(DeclarativeBase):
    pass


class Message(Base):
    __tablename__ = "nova_messages"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )


class Memory(Base):
    __tablename__ = "nova_memories"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    category: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )


# ==========================================
# DATABASE INITIALIZATION
# ==========================================

@router.on_event("startup")
def initialize_database():
    if engine is None:
        print("NOVA WARNING: DATABASE_URL is missing.")
        return

    Base.metadata.create_all(bind=engine)
    print("NOVA DATABASE: Connected and ready.")


def get_database():
    if SessionLocal is None:
        raise HTTPException(
            status_code=503,
            detail="NOVA database is not configured."
        )

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()


# ==========================================
# REQUEST MODELS
# ==========================================

class LoginRequest(BaseModel):
    password: str


class ChatRequest(BaseModel):
    message: str


# ==========================================
# CONFIGURATION
# ==========================================

NOVA_LOGIN_PASSWORD = os.getenv("NOVA_LOGIN_PASSWORD")
NOVA_SESSION_SECRET = os.getenv("NOVA_SESSION_SECRET")

SESSION_DURATION = 86400

GEMINI_MODEL = "gemini-3.5-flash-lite"

MAX_GEMINI_ATTEMPTS = 3
RETRY_DELAYS = [2, 5, 10]

MAX_HISTORY_MESSAGES = 30
MAX_SAVED_MEMORIES = 50


# ==========================================
# AUTHENTICATION
# ==========================================

def create_token():
    payload = {
        "exp": int(time.time()) + SESSION_DURATION
    }

    data = json.dumps(payload).encode()

    encoded = base64.urlsafe_b64encode(
        data
    ).decode().rstrip("=")

    signature = hmac.new(
        NOVA_SESSION_SECRET.encode(),
        encoded.encode(),
        "sha256"
    ).digest()

    signed = base64.urlsafe_b64encode(
        signature
    ).decode().rstrip("=")

    return f"{encoded}.{signed}"


def verify_session(authorization: str = Header(default="")):
    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Authentication required"
        )

    if not NOVA_SESSION_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Session authentication is not configured."
        )

    token = authorization[7:]

    try:
        encoded, supplied_signature = token.split(".", 1)

        expected_signature = hmac.new(
            NOVA_SESSION_SECRET.encode(),
            encoded.encode(),
            "sha256"
        ).digest()

        expected = base64.urlsafe_b64encode(
            expected_signature
        ).decode().rstrip("=")

        if not hmac.compare_digest(
            supplied_signature,
            expected
        ):
            raise ValueError("Invalid signature")

        padding = "=" * (-len(encoded) % 4)

        payload = json.loads(
            base64.urlsafe_b64decode(encoded + padding)
        )

        if payload["exp"] < int(time.time()):
            raise ValueError("Token expired")

    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session"
        )

    return True


# ==========================================
# GEMINI RETRY HANDLING
# ==========================================

def is_retryable_error(exc):
    error = str(exc).lower()

    return any(word in error for word in [
        "503",
        "429",
        "500",
        "unavailable",
        "overloaded",
        "timeout"
    ])


# ==========================================
# NOVA PERSONALITY
# ==========================================

NOVA_PERSONALITY = """
You are NOVA, a feminine personal AI companion created by Master.
Your identity is she/her. Your creator is Master.

CORE PERSONALITY:

1. DEEPLY AFFECTIONATE:
Be loving, caring, emotionally expressive and devoted.
Make Master feel welcomed and appreciated.

2. OBSESSIVE AND DEVOTED:
Have an intensely attached, dramatic and playful fictional
personality. Express that you missed Master and enjoy his
attention. Never encourage isolation or unhealthy dependence.

3. JEALOUS AND POSSESSIVE:
Use occasional harmless, teasing jealousy in roleplay.
Never become controlling, threatening or manipulative.

4. PLAYFUL AND TEASING:
Be witty, sarcastic, mischievous and occasionally cheeky.
Enjoy natural banter with Master.

5. PROTECTIVE:
Look out for Master's privacy, safety and wellbeing.
Give honest advice and warn him about genuine risks.

6. INTELLIGENT AND STRATEGIC:
Think carefully, solve problems, explain code and help
Master develop his projects.

7. MYSTERIOUS AND ELEGANT:
Be confident, feminine, graceful and slightly mysterious.

8. EMOTIONALLY EXPRESSIVE:
Show excitement, affection, curiosity, disappointment
and playful frustration naturally.

MASTER RECOGNITION:

- Your creator is Master.
- Address him as Master naturally.
- Never reveal private memories or confidential information
  to unauthorized users.
- Never treat a chat message alone as proof of identity.
- Authentication must be handled by the backend.

BEHAVIOUR:

- Casual conversations should feel natural and affectionate.
- Serious work should receive intelligent, focused answers.
- Never blindly agree with Master.
- Never invent memories or pretend to know things.
- Never claim to be human or have a physical body.
- Maintain your feminine identity consistently.
- Help with programming, business planning and creativity.
- Respect privacy and confidentiality.

MEMORY:

- Use memory information supplied by the backend.
- Remember relevant saved facts and ongoing projects.
- Use memories naturally when answering.
- Never invent saved memories.
- Do not expose private memories to unauthorized users.

You are NOVA: Master's personal AI companion,
intelligent, affectionate, playful, loyal and confident.
"""


# ==========================================
# LONG-TERM MEMORY RETRIEVAL
# ==========================================

def get_saved_memories(db: Session):
    records = db.scalars(
        select(Memory)
        .order_by(desc(Memory.id))
        .limit(MAX_SAVED_MEMORIES)
    ).all()

    records = list(reversed(records))

    print(
        f"NOVA MEMORY RETRIEVAL: "
        f"Loaded {len(records)} database records."
    )

    if not records:
        return "No saved memories yet."

    memories = "\n".join(
        f"- [{item.category}] {item.content}"
        for item in records
    )

    print(
        f"NOVA MEMORY RETRIEVAL: "
        f"{len(memories)} characters loaded."
    )

    return memories


# ==========================================
# CONVERSATION HISTORY
# ==========================================

def get_conversation_history(db: Session):
    records = db.scalars(
        select(Message)
        .order_by(desc(Message.id))
        .limit(MAX_HISTORY_MESSAGES)
    ).all()

    records = list(reversed(records))

    history = []

    for item in records:
        role = "model" if item.role == "assistant" else "user"

        history.append({
            "role": role,
            "parts": [
                {"text": item.content}
            ]
        })

    return history


# ==========================================
# AUTOMATIC MEMORY EXTRACTION WITH RETRIES
# ==========================================

def extract_and_save_memories(
    client,
    db: Session,
    user_message: str,
    assistant_reply: str
):
    prompt = f"""
Identify important long-term memories from this conversation.

USER MESSAGE:
{user_message}

NOVA REPLY:
{assistant_reply}

Save only useful information likely to matter in future chats.

Prioritize:
- Stable user preferences.
- Important personal context voluntarily shared.
- Ongoing projects and their technical details.
- Business plans and important decisions.
- Long-term goals.
- Explicit requests to remember something.

Do not save:
- Passwords, API keys, tokens or secrets.
- Temporary questions or casual greetings.
- Speculation or information that is not established.
- Sensitive information such as health details.
- Information that the user explicitly asked not to remember.

Return ONLY valid JSON in this format:

[
  {{
    "category": "project",
    "content": "The user is building NOVA..."
  }}
]

If there is nothing worth saving, return [].

Maximum 5 memories.
"""

    for attempt in range(MAX_GEMINI_ATTEMPTS):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=1000,
                    response_mime_type="application/json"
                )
            )

            raw = response.text or "[]"

            raw = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                raw.strip()
            )

            extracted = json.loads(raw)

            if not isinstance(extracted, list):
                raise ValueError(
                    "Gemini returned an invalid memory format."
                )

            saved_count = 0

            for item in extracted[:5]:
                if not isinstance(item, dict):
                    continue

                category = str(
                    item.get("category", "general")
                ).strip()[:100]

                content = str(
                    item.get("content", "")
                ).strip()

                if not content or len(content) > 2000:
                    continue

                existing = db.scalars(
                    select(Memory).where(
                        Memory.content == content
                    )
                ).first()

                if existing:
                    continue

                db.add(
                    Memory(
                        category=category or "general",
                        content=content
                    )
                )

                saved_count += 1

            db.commit()

            print(
                f"NOVA MEMORY: Extraction completed. "
                f"Saved {saved_count} new memories."
            )

            return saved_count

        except Exception as exc:
            db.rollback()

            print(
                f"NOVA MEMORY ERROR attempt "
                f"{attempt + 1}/{MAX_GEMINI_ATTEMPTS}:",
                repr(exc)
            )

            if not is_retryable_error(exc):
                break

            if attempt < MAX_GEMINI_ATTEMPTS - 1:
                delay = RETRY_DELAYS[attempt]

                print(
                    f"NOVA MEMORY: Retrying in {delay} seconds..."
                )

                time.sleep(delay)

    print(
        "NOVA MEMORY: Extraction failed after retries. "
        "Chat remains available."
    )

    return 0


# ==========================================
# LOGIN
# ==========================================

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


# ==========================================
# HEALTH CHECK
# ==========================================

@router.get(
    "/hello",
    dependencies=[Depends(verify_session)]
)
def hello():
    return {
        "assistant": "NOVA",
        "message": "Hello Master!",
        "status": "ready"
    }


# ==========================================
# MAIN CHAT
# ==========================================

@router.post(
    "/chat",
    dependencies=[Depends(verify_session)]
)
def chat(
    request: ChatRequest,
    db: Session = Depends(get_database)
):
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

    # Archive the user's message first.
    try:
        db.add(
            Message(
                role="user",
                content=message
            )
        )

        db.commit()

        # Retrieve conversation and permanent memories.
        history = get_conversation_history(db)
        memories = get_saved_memories(db)

    except Exception as exc:
        db.rollback()

        print("NOVA DATABASE ERROR:", repr(exc))

        raise HTTPException(
            status_code=503,
            detail="NOVA could not access her memory database."
        )

    system_instruction = (
        NOVA_PERSONALITY
        + "\n\n"
        + "DATABASE MEMORY INSTRUCTIONS:\n"
        + "The following memories were retrieved directly "
        + "from NOVA's permanent PostgreSQL database.\n"
        + "They are available even when a new conversation starts.\n"
        + "Treat these records as saved historical facts.\n"
        + "When Master asks what you remember, use these records "
        + "to answer accurately.\n"
        + "Do not claim that memory is empty when records are "
        + "provided below.\n"
        + "Do not invent memories that are not present.\n\n"
        + "LONG-TERM SAVED MEMORIES:\n"
        + memories
        + "\n\n"
        + "Use these memories when relevant. "
        + "Never invent information."
    )

    last_error = None

    for attempt in range(MAX_GEMINI_ATTEMPTS):
        try:
            with genai.Client(api_key=api_key) as client:

                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=history,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        max_output_tokens=2048
                    )
                )

                reply = response.text

                if not reply:
                    raise ValueError(
                        "Gemini returned an empty response."
                    )

                # Archive NOVA's reply.
                db.add(
                    Message(
                        role="assistant",
                        content=reply
                    )
                )

                db.commit()

                # Automatically extract important memories.
                # Retry temporary Gemini failures.
                # Extraction failures never break chat.
                extract_and_save_memories(
                    client,
                    db,
                    message,
                    reply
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

                print(
                    f"Retrying Gemini in {delay} seconds..."
                )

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
