import requests

# Base URL of your running FastAPI app
BASE_URL = "http://127.0.0.1:8000"

# Simple test payload
payload = {"x": 9, "y": 3, "user_id": "myk" }

resp = requests.post(f"{BASE_URL}/add", json=payload)

if resp.ok:
    print("✅ Result:", resp.json())
else:
    print("❌ Error", resp.status_code, resp.text)
