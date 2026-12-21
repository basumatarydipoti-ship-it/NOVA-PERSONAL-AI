from datetime import datetime, timezone

def get_health():
    return {
        "app": "NOVA",
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }