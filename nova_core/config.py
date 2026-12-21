
import os

APP_NAME = "NOVA"
VERSION = "0.4.0"
OWNER = "Master"

DEBUG = False

API_HOST = "0.0.0.0"
API_PORT = int(os.getenv("PORT", "8000"))

NOVA_API_KEY = os.getenv("NOVA_API_KEY")
