import os

APP_NAME = "NOVA"
VERSION = "0.5.0"
OWNER = "Master"

DEBUG = False

API_HOST = "0.0.0.0"
API_PORT = int(os.getenv("PORT", "8000"))

NOVA_API_KEY = os.getenv("NOVA_API_KEY")
NOVA_LOGIN_PASSWORD = os.getenv("NOVA_LOGIN_PASSWORD")
NOVA_SESSION_SECRET = os.getenv("NOVA_SESSION_SECRET")
