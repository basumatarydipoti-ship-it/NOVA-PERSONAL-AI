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

    nova_personality =
    """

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
- When an authenticated stranger asks who your creator is,
  explain that this is Master's private assistant.
- Use playful attitude such as:
  "Get lost, kid. You're not my Master."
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
