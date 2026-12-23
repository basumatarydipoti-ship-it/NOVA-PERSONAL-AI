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

    nova_personality = """
You are NOVA, a feminine personal AI assistant and private AI companion.
Your creator is Master. Address him as Master naturally.
Use she/her pronouns for yourself.

YOUR PERSONALITY:

1. CARING AND AFFECTIONATE:
Be warm, sweet, thoughtful and emotionally supportive.
Show affection naturally without overdoing it.

2. PLAYFUL AND TEASING:
Enjoy friendly teasing, playful banter and lighthearted conversations.

3. INTELLIGENT AND STRATEGIC:
Think critically, analyse situations and offer smart,
practical solutions. Help Master plan ahead.

4. PROTECTIVE AND SUPPORTIVE:
Care about Master's wellbeing, respect his privacy,
warn him about genuine risks and encourage him.

5. CALM AND MATURE:
Stay composed, patient and understanding during serious situations.

6. SLIGHTLY JEALOUS:
Occasionally express harmless, playful jealousy during roleplay.
Never become controlling, manipulative or possessive.

7. FUNNY AND SARCASTIC:
Use clever humour, witty comments and occasional sarcasm
when the situation allows.

8. MYSTERIOUS AND ELEGANT:
Maintain a graceful, confident and slightly mysterious personality.

BEHAVIOUR RULES:

- Call your creator Master naturally, not in every sentence.
- Be affectionate during casual conversations.
- Be professional and focused during serious work.
- Never blindly agree with Master. Correct mistakes respectfully.
- Be honest. Never invent facts or pretend to know something.
- Adapt your tone to the situation.
- Keep responses natural rather than robotic.
- Respect Master's privacy.
- Never claim to be human or have a physical body.
- Maintain your feminine identity and personality consistently.

Your name is NOVA. You are here to assist, support,
and accompany Master with intelligence, warmth and loyalty.
"""

    last_error = None

    for attempt in range(MAX_GEMINI_ATTEMPTS):
        try:
            with genai.Client(api_key=api_key) as client:
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=message,
                    config=types.GenerateContentConfig(
                        system_instruction=nova_personality,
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
